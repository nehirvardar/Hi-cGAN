import csv
import gzip
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy import sparse

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from hicgan import benchmark as hic_benchmark
from hicgan import predict as hic_predict
from hicgan import training as hic_training
from hicgan.lib import evaluation, featurePack, utils


def _make_synthetic_gt_dir(out_dir: str, chroms, n_bins: int = 80, bin_size: int = 250000, seed: int = 100):
    os.makedirs(out_dir, exist_ok=True)
    idx_rows = []
    offset = 0
    for c_i, chrom in enumerate(chroms):
        rng = np.random.default_rng(seed + c_i)
        mat = np.zeros((n_bins, n_bins), dtype=np.float32)
        for i in range(n_bins):
            for j in range(i, min(n_bins, i + 20)):
                d = j - i
                rate = max(0.05, 8.0 * np.exp(-0.22 * d))
                if rng.random() < (0.75 if d <= 6 else 0.25):
                    val = float(rng.poisson(rate))
                    mat[i, j] = val
                    mat[j, i] = val
        sp = sparse.csr_matrix(mat)
        sparse.save_npz(os.path.join(out_dir, f"chr{chrom}.npz"), sp)
        idx_rows.append(f"{chrom},{n_bins},{offset},{int(np.count_nonzero(mat))}\n")
        offset += n_bins
    with open(os.path.join(out_dir, "chrom_index.csv"), "w", encoding="utf-8") as fh:
        fh.write("chrom,n_bins,offset,nnz\n")
        fh.writelines(idx_rows)
    return out_dir


def _write_tsv_gz_feature_pack(out_dir: str, chroms, species: str, n_bins: int = 80, seed: int = 200):
    """
    Build a realistic .tsv.gz + feature_tiers.csv + pair_features.tsv.gz feature pack
    for either 'human' (with HeLa, m6A, total_rna_seq, Tier 1-4) or 'mouse' (without HeLa/m6A).
    """
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)

    # Core shared columns present in both species
    col_specs = [
        ("rmsk_lcr_pc_exonic_fraction", "direct", "1", "yes", "none"),
        ("lcr_rna_GA_rich_pc_exonic_fraction", "direct", "1", "yes", "none"),
        ("alu_3utr_sense_count", "direct", "3", "yes", "none"),
        ("gencode_protein_coding_count", "indirect_tier1_control", "1", "yes", "none"),
        ("refseq_mean_gene_transcript_length_nt", "indirect_tier1_control", "1", "yes", "none"),
        ("mirna_mature_count", "indirect_tier1_control", "1", "yes", "none"),
        ("rna_seq_sum_log1p_tpm_rep1", "indirect_tier2_context", "2", "yes", "GM12878" if species == "human" else "mESC"),
    ]
    if species == "human":
        col_specs.extend([
            ("mirna_expr_sum_log1p_cpm", "indirect_tier2_context", "2", "yes", "GM12878"),
            ("total_rna_seq_sum_log1p_tpm_rep1", "indirect_tier2_context", "2", "no", "GM12878"),
            ("hela_mean_cytoplasm_TPM", "indirect_tier2_context", "2", "yes", "HeLa"),
            ("gse65380_mean_gene_fraction_windows_gt0", "indirect_tier3_partial", "3", "yes", "GM12878"),
            ("refseq_mean_gene_transcript_gc_fraction", "indirect_tier4_explore", "4", "yes", "none"),
        ])
    else:
        col_specs.extend([
            ("mesc_mirna_expr_sum_log1p_cpm", "indirect_tier2_context", "2", "yes", "mESC"),
            ("refseq_mean_gene_transcript_gc_fraction", "indirect_tier4_explore", "4", "yes", "none"),
        ])

    # Write feature_tiers.csv (with UTF-8 BOM to exercise real human format)
    tiers_path = os.path.join(out_dir, "feature_tiers.csv")
    with open(tiers_path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["location", "feature", "description", "type", "level", "cell_line", "tier", "representative"])
        for col, sh, tr, rp, cl in col_specs:
            tp = "direct" if sh == "direct" else "indirect"
            writer.writerow([f"bin_features.tsv.gz/{sh}", col, col, tp, "rna (bin)", cl, tr, rp])

    # Write bin_features.tsv.gz
    bin_tsv = os.path.join(out_dir, "bin_features.tsv.gz")
    feat_names = [c[0] for c in col_specs]
    with gzip.open(bin_tsv, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["chrom", "start", "end", "bin", "matrix_bin_index"] + feat_names)
        g_bin = 0
        for ch in chroms:
            for b in range(n_bins):
                vals = []
                for nm in feat_names:
                    if nm == "gencode_protein_coding_count":
                        # Deliberately zero out ~30% bins so ind_has_pc_gene has both 0 and 1
                        vals.append("0" if (b % 3 == 0) else str(int(rng.integers(1, 8))))
                    elif nm in ("mirna_expr_sum_log1p_cpm", "mesc_mirna_expr_sum_log1p_cpm"):
                        vals.append("" if (b % 4 != 0) else f"{rng.uniform(0.5, 4.0):.4f}")
                    elif nm == "hela_mean_cytoplasm_TPM":
                        vals.append("" if (b % 2 == 0) else f"{rng.uniform(0.1, 10.0):.4f}")
                    else:
                        vals.append(f"{rng.uniform(0.0, 1.0):.6f}")
                w.writerow([f"chr{ch}", b * 250000, (b + 1) * 250000, g_bin, b] + vals)
                g_bin += 1

    # Write pair_features.tsv.gz
    pair_tsv = os.path.join(out_dir, "pair_features.tsv.gz")
    with gzip.open(pair_tsv, "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["chrom", "bin_i", "bin_j", "value"])
        for ch in chroms:
            for i in range(n_bins):
                for j in range(i, min(n_bins, i + 10)):
                    w.writerow([f"chr{ch}", i, j, f"{np.exp(-0.15 * (j - i)):.6f}"])

    return out_dir


class TestFourScenarioBenchmark(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_root = tempfile.mkdtemp(prefix="bench_4way_test_")
        cls.human_chroms = ["1", "20", "21"]
        cls.mouse_chroms = ["1", "14", "19"]
        cls.n_bins = 80
        cls.bin_size = 250000

        cls.human_gt = _make_synthetic_gt_dir(
            os.path.join(cls.tmp_root, "human_gt"), cls.human_chroms, n_bins=cls.n_bins, seed=101
        )
        cls.mouse_gt = _make_synthetic_gt_dir(
            os.path.join(cls.tmp_root, "mouse_gt"), cls.mouse_chroms, n_bins=cls.n_bins, seed=202
        )

        cls.human_fp = _write_tsv_gz_feature_pack(
            os.path.join(cls.tmp_root, "human_fp"), cls.human_chroms, species="human", n_bins=cls.n_bins, seed=301
        )
        cls.mouse_fp = _write_tsv_gz_feature_pack(
            os.path.join(cls.tmp_root, "mouse_fp"), cls.mouse_chroms, species="mouse", n_bins=cls.n_bins, seed=402
        )

        cls.human_split = os.path.join(cls.tmp_root, "splits_human.txt")
        with open(cls.human_split, "w", encoding="utf-8") as fh:
            fh.write("chr1 train\nchr20 val\nchr21 test\n")

        cls.mouse_split = os.path.join(cls.tmp_root, "splits_mouse.txt")
        with open(cls.mouse_split, "w", encoding="utf-8") as fh:
            fh.write("chr1 train\nchr14 val\nchr19 test\n")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp_root, ignore_errors=True)

    def test_01_flexible_feature_selection_and_tsv_gz(self):
        # 1) Synthetic human & mouse .tsv.gz packs: core_shared excludes HeLa, m6A, total_rna_seq, Tier 3-4, indicators
        h_arr, h_names = featurePack.get_chrom_bin_features(
            self.human_fp, "1", pFeatureSet="core_shared", pIncludeIndicators=False
        )
        m_arr, m_names = featurePack.get_chrom_bin_features(
            self.mouse_fp, "1", pFeatureSet="core_shared", pIncludeIndicators=False
        )
        self.assertEqual(h_arr.shape[0], self.n_bins)
        self.assertEqual(m_arr.shape[0], self.n_bins)
        self.assertEqual(len(h_names), len(m_names))
        for forbidden in ("hela_mean_cytoplasm_TPM", "gse65380_mean_gene_fraction_windows_gt0", "total_rna_seq_sum_log1p_tpm_rep1", "alu_3utr_sense_count", "refseq_mean_gene_transcript_gc_fraction"):
            self.assertNotIn(forbidden, h_names)
        self.assertFalse(any(n.startswith("ind_") for n in h_names))
        self.assertFalse(any(n.startswith("ind_") for n in m_names))

        # 2) Dynamic indicators when explicitly enabled: human gets 3, mouse gets 2 (no ind_has_hela_data)
        h_cache = featurePack.load_or_build_bin_features_cache(self.human_fp)
        m_cache = featurePack.load_or_build_bin_features_cache(self.mouse_fp)
        self.assertIn("ind_has_hela_data", list(h_cache["feature_names"]))
        self.assertNotIn("ind_has_hela_data", list(m_cache["feature_names"]))

        idx_pc = list(h_cache["feature_names"]).index("ind_has_pc_gene")
        pc_vals = h_cache["features_norm"][:, idx_pc]
        self.assertGreater(float(pc_vals.mean()), 0.1)
        self.assertLess(float(pc_vals.mean()), 0.9)

        _, h_rep_ind = featurePack.get_chrom_bin_features(
            self.human_fp, "1", pFeatureSet="representative", pIncludeIndicators=True
        )
        _, m_rep_ind = featurePack.get_chrom_bin_features(
            self.mouse_fp, "1", pFeatureSet="representative", pIncludeIndicators=True
        )
        self.assertIn("ind_has_hela_data", h_rep_ind)
        self.assertNotIn("ind_has_hela_data", m_rep_ind)
        self.assertIn("ind_has_mirna_expr", m_rep_ind)

        # 3) Preset switching, custom column lists, and pExcludeFeatures
        _, direct_names = featurePack.get_chrom_bin_features(self.human_fp, "1", pFeatureSet="direct")
        self.assertEqual(set(direct_names), {"rmsk_lcr_pc_exonic_fraction", "lcr_rna_GA_rich_pc_exonic_fraction", "alu_3utr_sense_count"})

        _, direct_excl = featurePack.get_chrom_bin_features(
            self.human_fp, "1", pFeatureSet="direct", pExcludeFeatures="alu_3utr_sense_count"
        )
        self.assertEqual(direct_excl, ["rmsk_lcr_pc_exonic_fraction", "lcr_rna_GA_rich_pc_exonic_fraction"])

        _, custom_names = featurePack.get_chrom_bin_features(
            self.human_fp, "1", pFeatureSet="gencode_protein_coding_count,mirna_mature_count"
        )
        self.assertEqual(custom_names, ["gencode_protein_coding_count", "mirna_mature_count"])

        # 4) 2D pair_features.tsv.gz loads symmetric CSR matrix
        pair_m = featurePack.get_chrom_pair_matrix(self.mouse_fp, "1", pNumBins=self.n_bins)
        self.assertEqual(pair_m.shape, (self.n_bins, self.n_bins))
        dense_p = pair_m.toarray()
        np.testing.assert_allclose(dense_p, dense_p.T, atol=1e-6)
        self.assertAlmostEqual(float(dense_p[0, 5]), float(np.exp(-0.15 * 5)), places=5)

        # 5) Real repo data/human/250kb/feature_pack & data/mouse/250kb/feature_pack with core_shared -> exact 12 expected features
        real_fp = os.path.join(REPO_ROOT, "data", "human", "250kb", "feature_pack")
        _, real_core = featurePack.get_chrom_bin_features(real_fp, "21", pFeatureSet="core_shared", pIncludeIndicators=False)
        expected_12 = [
            "rmsk_lcr_pc_exonic_fraction",
            "lcr_rna_G_rich_pc_exonic_fraction",
            "lcr_rna_C_rich_pc_exonic_fraction",
            "lcr_rna_GA_rich_pc_exonic_fraction",
            "lcr_rna_UC_rich_pc_exonic_fraction",
            "gencode_protein_coding_count",
            "refseq_mean_gene_transcript_length_nt",
            "rmsk_pc_exonic_bp",
            "mirna_mature_count",
            "rna_seq_sum_log1p_tpm_rep1",
            "rna_seq_sum_log1p_tpm_rep2",
            "mirna_expr_sum_log1p_cpm",
        ]
        self.assertEqual(real_core, expected_12)
        real_mouse_fp = os.path.join(REPO_ROOT, "data", "mouse", "250kb", "feature_pack")
        _, mouse_core = featurePack.get_chrom_bin_features(real_mouse_fp, "19", pFeatureSet="core_shared", pIncludeIndicators=False)
        self.assertEqual(len(mouse_core), 12)

    def test_02_splits_cross_species_guard_and_dry_run(self):
        # 1) Human and Mouse split files integrity
        h_splits = utils.parseSplitFile(os.path.join(REPO_ROOT, "data", "human", "splits.txt"))
        m_splits = utils.parseSplitFile(os.path.join(REPO_ROOT, "data", "mouse", "splits.txt"))
        self.assertEqual(sum(len(v) for v in h_splits.values()), 23)
        self.assertEqual(sum(len(v) for v in m_splits.values()), 20)
        m_all = m_splits["train"] + m_splits["val"] + m_splits["test"]
        self.assertEqual(set(m_all), {str(i) for i in range(1, 20)} | {"X"})
        self.assertTrue(set(m_splits["train"]).isdisjoint(set(m_splits["val"])))
        self.assertTrue(set(m_splits["train"]).isdisjoint(set(m_splits["test"])))
        self.assertTrue(set(m_splits["val"]).isdisjoint(set(m_splits["test"])))

        # 2) Multi-resolution parsing, folder tree, and cross-species / cross-resolution leak guards
        for tok, bp_exp, tag_exp in (
            (50000, 50000, "50kb"),
            ("50k", 50000, "50kb"),
            ("50kb", 50000, "50kb"),
            ("100k", 100000, "100kb"),
            ("100kb", 100000, "100kb"),
            ("250k", 250000, "250kb"),
            ("250kb", 250000, "250kb"),
        ):
            self.assertEqual(utils.parseBinSize(tok), bp_exp)
            self.assertEqual(utils.formatBinSizeTag(tok), tag_exp)

        for sp in ("human", "mouse"):
            for res_tag in ("50kb", "100kb", "250kb"):
                self.assertTrue(os.path.isdir(os.path.join(REPO_ROOT, "data", sp, res_tag, "rna_gt")))
                self.assertTrue(os.path.isdir(os.path.join(REPO_ROOT, "data", sp, res_tag, "feature_pack")))

        fake_mouse_fp = "data/mouse_nonexistent/250kb/feature_pack"
        resolved_mouse = featurePack._resolve_candidate_pack_path(fake_mouse_fp)
        self.assertEqual(resolved_mouse, fake_mouse_fp)
        self.assertFalse(featurePack.is_feature_pack_source(fake_mouse_fp))

        fake_50k_alias = "data/human/50kb/feature_paketi_50kb"
        self.assertEqual(featurePack._resolve_candidate_pack_path(fake_50k_alias), fake_50k_alias)
        self.assertFalse(featurePack.is_feature_pack_source(fake_50k_alias))

        # 3) predict.py must fail fast when explicit --dataDir is missing (no silent human fallback)
        with self.assertRaises(FileNotFoundError):
            hic_predict.main([
                "--trainedModel", os.path.join(self.tmp_root, "nonexistent_model"),
                "--dataDir", os.path.join(self.tmp_root, "nonexistent_mouse_gt"),
                "--outputFolder", os.path.join(self.tmp_root, "bad_pred_out"),
            ])

        # 4) --dryRun --skipMissingData CLI checks across feature & multi-resolution overrides
        for extra_args, expect_str in (
            ([], "12 features"),
            (["--binSize", "250kb", "--featureSet", "direct"], "13 features"),
            (["--binSize", "250k", "--featureSet", "representative", "--noPairFeatures"], "effective_use_pair=False"),
            (["--binSizes", "50kb", "100kb", "250kb"], "[50kb / 50000 bp]"),
        ):
            proc = subprocess.run(
                [sys.executable, "-m", "hicgan.benchmark", "--dryRun", "--skipMissingData"] + extra_args,
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            self.assertIn(expect_str, proc.stdout)
            self.assertIn("[SPECIES: HUMAN]", proc.stdout)
            self.assertIn("[SPECIES: MOUSE]", proc.stdout)

    def test_03_unified_cgan_and_diffusion_fairness_audit(self):
        cgan_root = os.path.join(self.tmp_root, "u_cgan")
        diff_root = os.path.join(self.tmp_root, "u_diff")
        common_train = [
            "--dataDir", self.human_gt,
            "--trainingChromatinFolders", self.human_fp,
            "--validationChromatinFolders", self.human_fp,
            "--splitFile", self.human_split,
            "--binSize", str(self.bin_size),
            "--windowSize", "64",
            "--windowMode", "grid",
            "--gridStride", "16",
            "--inputMode", "feature_pack",
            "--featureSet", "core_shared",
            "--noIndicators",
            "--usePairFeatures",
            "--targetNorm", "p99_log10",
            "--epochs", "1",
            "--batchSize", "4",
            "--dropout", "0.0",
            "--plotFrequency", "0",
            "--seed", "42",
        ]
        hic_training.main(common_train + ["--modelType", "cgan", "--species", "human", "--outputFolder", os.path.join(cgan_root, "train_run")])
        hic_training.main(common_train + ["--modelType", "diffusion", "--species", "human", "--timesteps", "10", "--sampleSteps", "2", "--outputFolder", os.path.join(diff_root, "train_run")])

        self.assertTrue(os.path.exists(os.path.join(cgan_root, "train_run", "generator_best.keras")))
        self.assertTrue(os.path.exists(os.path.join(diff_root, "train_run", "denoiser_best.keras")))

        with open(os.path.join(cgan_root, "train_run", "hicgan_metadata.pkl"), "rb") as fh:
            c_meta = pickle.load(fh)
        self.assertEqual(c_meta["modelType"], "cgan")
        self.assertEqual(c_meta["featureSet"], "core_shared")
        self.assertFalse(c_meta["includeIndicators"])

        # Auto-detect modelType and feature settings during predict
        for rdir in (cgan_root, diff_root):
            hic_predict.main([
                "--trainedModel", os.path.join(rdir, "train_run"),
                "--dataDir", self.human_gt,
                "--gtDir", self.human_gt,
                "--predictionChromosomesFolders", self.human_fp,
                "--splitFile", self.human_split,
                "--split", "test",
                "--outputFolder", os.path.join(rdir, "predict_run"),
                "--binSize", str(self.bin_size),
                "--windowSize", "64",
                "--windowMode", "grid",
                "--gridStride", "16",
                "--batchSize", "4",
                "--mode", "all",
                "--runEval",
            ])
            self.assertTrue(os.path.exists(os.path.join(rdir, "predict_run", "npz_matrices", "chr21.npz")))

        # Fair audit should pass cleanly
        cmp_ok = evaluation.compare_two_models(
            cgan_dir=cgan_root,
            diffusion_dir=diff_root,
            npz_data_dir=self.human_gt,
            eval_out_dir=os.path.join(self.tmp_root, "u_cmp_ok"),
            bin_size=self.bin_size,
            chroms=["21"],
            chromatin_dir=self.human_fp,
            feature_set="core_shared",
            include_indicators=False,
        )
        self.assertTrue(cmp_ok["fairness_audit"]["fair_comparison"], msg=str(cmp_ok["fairness_audit"]))

        # Audit must detect mismatches on includeIndicators, excludeFeatures, selectedFeatureCount
        bad_cgan = os.path.join(self.tmp_root, "u_cgan_bad")
        shutil.copytree(cgan_root, bad_cgan)
        with open(os.path.join(bad_cgan, "train_run", "hicgan_metadata.pkl"), "rb") as fh:
            bm = pickle.load(fh)
        bm["includeIndicators"] = True
        bm["excludeFeatures"] = ["rmsk_lcr_pc_exonic_fraction"]
        bm["selectedFeatureCount"] = 99
        with open(os.path.join(bad_cgan, "train_run", "hicgan_metadata.pkl"), "wb") as fh:
            pickle.dump(bm, fh)

        cmp_bad = evaluation.compare_two_models(
            cgan_dir=bad_cgan,
            diffusion_dir=diff_root,
            npz_data_dir=self.human_gt,
            eval_out_dir=os.path.join(self.tmp_root, "u_cmp_bad"),
            bin_size=self.bin_size,
            chroms=["21"],
        )
        fa = cmp_bad["fairness_audit"]
        self.assertFalse(fa["fair_comparison"])
        self.assertEqual(fa["field_checks"]["includeIndicators"]["status"], "mismatch")
        self.assertEqual(fa["field_checks"]["excludeFeatures"]["status"], "mismatch")
        self.assertEqual(fa["field_checks"]["selectedFeatureCount"]["status"], "mismatch")

    def test_04_four_scenario_e2e_and_partial_skip_and_colab(self):
        # 1) Full 4-scenario benchmark E2E on synthetic Human + synthetic Mouse
        out_root = os.path.join(self.tmp_root, "e2e_4way")
        res = hic_benchmark.main([
            "--outputRoot", out_root,
            "--speciesDataDir", f"human={self.human_gt}", f"mouse={self.mouse_gt}",
            "--speciesChromatinDir", f"human={self.human_fp}", f"mouse={self.mouse_fp}",
            "--speciesSplitFile", f"human={self.human_split}", f"mouse={self.mouse_split}",
            "--featureSet", "core_shared",
            "--noIndicators",
            "--usePairFeatures",
            "--epochs", "1",
            "--batchSize", "4",
            "--timesteps", "10",
            "--sampleSteps", "2",
            "--dropout", "0.0",
            "--seed", "42",
            "--stages", "all",
        ])
        self.assertFalse(res["dry_run"])
        self.assertTrue(os.path.exists(res["manifest_path"]))

        for sid, ckpt in (
            ("human_cgan", "generator_best.keras"),
            ("human_diffusion", "denoiser_best.keras"),
            ("mouse_cgan", "generator_best.keras"),
            ("mouse_diffusion", "denoiser_best.keras"),
        ):
            self.assertTrue(os.path.exists(os.path.join(out_root, sid, "train_run", ckpt)))
            test_ch = "21" if sid.startswith("human") else "19"
            self.assertTrue(os.path.exists(os.path.join(out_root, sid, "predict_run", "npz_matrices", f"chr{test_ch}.npz")))

        for sp in ("human", "mouse"):
            fa_path = os.path.join(out_root, f"comparison_{sp}", "fairness_audit.json")
            self.assertTrue(os.path.exists(fa_path))
            with open(fa_path, "r", encoding="utf-8") as fh:
                fa = json.load(fh)
            self.assertTrue(fa["fair_comparison"], msg=f"{sp} fairness failed: {fa}")

        c4 = os.path.join(out_root, "comparison_4way")
        for fname in (
            "benchmark_4way_summary.csv",
            "benchmark_4way_summary.json",
            "comparison_4way_metrics.png",
            "comparison_4way_distance_curves.png",
            "comparison_4way_loss_curves.png",
            "benchmark_4way_report.md",
        ):
            fpath = os.path.join(c4, fname)
            self.assertTrue(os.path.exists(fpath), f"Missing 4-way artifact: {fpath}")

        df_sum = pd.read_csv(os.path.join(c4, "benchmark_4way_summary.csv"))
        self.assertEqual(len(df_sum), 4)
        self.assertEqual(list(df_sum["Status"]), ["completed"] * 4)
        self.assertTrue(df_sum["Fair_Within_Species"].all())
        for tad_col in ("TAD_Pearson_mean", "TAD_MSE_mean", "Delta_Diff_minus_cGAN_TAD_Pearson", "Delta_Diff_minus_cGAN_TAD_MSE"):
            self.assertIn(tad_col, df_sum.columns)
            self.assertFalse(df_sum[tad_col].isna().any(), f"Unexpected NaN in {tad_col}")

        # 2) Partial benchmark with --skipMissingData when mouse directory does not exist
        partial_root = os.path.join(self.tmp_root, "partial_4way")
        res_part = hic_benchmark.main([
            "--outputRoot", partial_root,
            "--speciesDataDir", f"human={self.human_gt}", f"mouse={os.path.join(self.tmp_root, 'missing_mouse_gt')}",
            "--speciesChromatinDir", f"human={self.human_fp}", f"mouse={os.path.join(self.tmp_root, 'missing_mouse_fp')}",
            "--speciesSplitFile", f"human={self.human_split}", f"mouse={self.mouse_split}",
            "--epochs", "1",
            "--batchSize", "4",
            "--timesteps", "10",
            "--sampleSteps", "2",
            "--dropout", "0.0",
            "--skipMissingData",
            "--stages", "all",
        ])
        self.assertEqual(res_part["manifest"]["scenario_statuses"]["human_cgan"], "completed")
        self.assertEqual(res_part["manifest"]["scenario_statuses"]["human_diffusion"], "completed")
        self.assertEqual(res_part["manifest"]["scenario_statuses"]["mouse_cgan"], "skipped_missing_data")
        self.assertEqual(res_part["manifest"]["scenario_statuses"]["mouse_diffusion"], "skipped_missing_data")

        df_part = pd.read_csv(os.path.join(partial_root, "comparison_4way", "benchmark_4way_summary.csv"))
        self.assertEqual(len(df_part), 4)
        self.assertEqual(list(df_part["Status"]), ["completed", "completed", "skipped_missing_data", "skipped_missing_data"])

        # 3) Colab notebook validation
        nb_path = os.path.join(REPO_ROOT, "colab_4scenario_benchmark.ipynb")
        self.assertTrue(os.path.exists(nb_path))
        with open(nb_path, "r", encoding="utf-8") as fh:
            nb = json.load(fh)
        self.assertEqual(nb["nbformat"], 4)
        nb_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        for token in (
            "hicgan.benchmark",
            "FEATURE_SET",
            "core_shared",
            "EXCLUDE_FEATURES",
            "USE_PAIR_FEATURES",
            "INCLUDE_INDICATORS",
            "BIN_SIZE",
            "INPUT_MODE",
            "WINDOW_MODE",
            "WINDOW_SIZE",
            "GRID_STRIDE",
            "FLANK_PAD_CHROMS",
            "FLANK_PAD_MAX_BINS",
            "FLANK_PAD_MIN_RATIO",
            "PAD_SHORT_CHROMS",
            "FILTER_EMPTY_WINDOWS",
            "TARGET_NORM",
            "BLEND_MODE",
        ):
            self.assertIn(token, nb_src)

    def test_05_extended_config_window_padding_and_modes(self):
        # 1) utils.normalizeFlankPadChromosomes edge cases
        self.assertIsNone(utils.normalizeFlankPadChromosomes(None))
        self.assertEqual(utils.normalizeFlankPadChromosomes("all"), ["all"])
        self.assertEqual(utils.normalizeFlankPadChromosomes("none"), [])
        self.assertEqual(utils.normalizeFlankPadChromosomes("off"), [])
        self.assertEqual(utils.normalizeFlankPadChromosomes(["none"]), [])
        self.assertEqual(utils.normalizeFlankPadChromosomes("21,22"), ["21", "22"])
        self.assertEqual(utils.normalizeFlankPadChromosomes(["21", "22"]), ["21", "22"])

        # 2) Dry-run with extended rna-pred windowing, padding, filter, blend & loss overrides
        dry_rich = hic_benchmark.main([
            "--dryRun",
            "--skipMissingData",
            "--windowMode", "diagonal",
            "--windowSize", "128",
            "--gridStride", "32",
            "--flankPadChromosomes", "none",
            "--flankPadMinRatio", "0.5",
            "--noPadShortChromosomes",
            "--noFilterEmptyWindows",
            "--blendMode", "uniform",
            "--lossMode", "balanced",
            "--foregroundLossWeight", "4.0",
            "--mixedPrecision",
        ])
        self.assertTrue(dry_rich["dry_run"])
        ps = dry_rich["pipeline_settings"]
        self.assertEqual(ps["windowMode"], "diagonal")
        self.assertEqual(ps["windowSize"], 128)
        self.assertEqual(ps["gridStride"], 32)
        self.assertEqual(ps["flankPadChromosomes"], [])
        self.assertAlmostEqual(float(ps["flankPadMinRatio"]), 0.5)
        self.assertFalse(ps["padShortChromosomes"])
        self.assertFalse(ps["filterEmptyWindows"])
        self.assertEqual(ps["blendMode"], "uniform")
        self.assertEqual(ps["lossMode"], "balanced")
        self.assertAlmostEqual(float(ps["foregroundLossWeight"]), 4.0)
        self.assertTrue(ps["mixedPrecision"])

        # 3) random2d dry-run requires NO chromatinDir and disables pair features automatically
        dry_rand = hic_benchmark.main([
            "--dryRun",
            "--scenarios", "human",
            "--inputMode", "random2d",
            "--windowSize", "64",
            "--gridStride", "32",
            "--speciesDataDir", f"human={self.human_gt}",
            "--speciesSplitFile", f"human={self.human_split}",
            "--speciesChromatinDir", "human=/nonexistent_unused_in_random2d",
        ])
        self.assertTrue(dry_rand["dry_run"])
        h_res = dry_rand["species_resources"]["human"]
        self.assertTrue(h_res["ready"])
        self.assertEqual(h_res["input_mode"], "random2d")
        self.assertFalse(h_res["effective_use_pair_features"])

        # 4) E2E mini-run using random2d + diagonal + explicit chroms + flankPadMaxBins + noPadShortChromosomes
        ext_root = os.path.join(self.tmp_root, "ext_rand_diag")
        res_ext = hic_benchmark.main([
            "--outputRoot", ext_root,
            "--scenarios", "human",
            "--speciesDataDir", f"human={self.human_gt}",
            "--speciesSplitFile", f"human={self.human_split}",
            "--inputMode", "random2d",
            "--windowMode", "diagonal",
            "--windowSize", "64",
            "--gridStride", "32",
            "--flankPadChromosomes", "none",
            "--flankPadMaxBins", "250",
            "--noPadShortChromosomes",
            "--noFilterEmptyWindows",
            "--blendMode", "uniform",
            "--lossMode", "balanced",
            "--foregroundLossWeight", "4.0",
            "--bgL1Weight", "0.75",
            "--trainChroms", "1",
            "--valChroms", "20",
            "--testChroms", "21",
            "--epochs", "1",
            "--batchSize", "4",
            "--timesteps", "4",
            "--sampleSteps", "2",
            "--dropout", "0.0",
            "--stages", "all",
        ])
        self.assertFalse(res_ext["dry_run"])
        for sid in ("human_cgan", "human_diffusion"):
            self.assertEqual(res_ext["manifest"]["scenario_statuses"][sid], "completed")
            meta_p = os.path.join(ext_root, sid, "train_run", "hicgan_metadata.pkl")
            pred_p = os.path.join(ext_root, sid, "predict_run", "predictions.pkl")
            with open(meta_p, "rb") as fh:
                meta = pickle.load(fh)
            with open(pred_p, "rb") as fh:
                pred_vars = pickle.load(fh)
            self.assertEqual(meta["inputMode"], "random2d")
            self.assertEqual(meta["windowMode"], "diagonal")
            self.assertEqual(meta["flankPadChromosomes"], [])
            self.assertEqual(meta["flankPadMaxBins"], 250)
            self.assertFalse(meta["padShortChromosomes"])
            self.assertFalse(meta["filterEmptyWindows"])
            self.assertEqual(pred_vars["inputMode"], "random2d")
            self.assertEqual(pred_vars["windowMode"], "diagonal")
            self.assertFalse(pred_vars["padShortChromosomes"])

        fa_path = os.path.join(ext_root, "comparison_human", "fairness_audit.json")
        with open(fa_path, "r", encoding="utf-8") as fh:
            fa = json.load(fh)
        self.assertTrue(fa["fair_comparison"], msg=f"random2d diagonal fairness failed: {fa}")
        self.assertEqual(fa["field_checks"]["padShortChromosomes"]["status"], "match")

        df_ext = pd.read_csv(os.path.join(ext_root, "comparison_4way", "benchmark_4way_summary.csv"))
        for col in ("InputMode", "WindowMode", "WindowSize", "GridStride", "LossMode"):
            self.assertIn(col, df_ext.columns)
        h_rows = df_ext[df_ext["Scenario"].isin(["human_cgan", "human_diffusion"])]
        self.assertTrue((h_rows["InputMode"] == "random2d").all())
        self.assertTrue((h_rows["WindowMode"] == "diagonal").all())
        self.assertTrue((h_rows["WindowSize"] == 64).all())
        self.assertTrue((h_rows["LossMode"] == "balanced").all())


if __name__ == "__main__":
    unittest.main()
