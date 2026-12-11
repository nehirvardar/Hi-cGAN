import ast
import csv
import gzip
import json
import os
import sys
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

try:
    import numpy as np
    from scipy import sparse

    HAS_SCIPY = True
except ImportError:
    np = None
    sparse = None
    HAS_SCIPY = False

try:
    import torch

    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

if HAS_SCIPY:
    from hicgan import torch_pair_runner as tpr
    from hicgan.lib import evaluation, featurePack, utils
else:
    tpr = None


EXPECTED_15_METRICS = (
    "Pearson_AUC",
    "Spearman_AUC",
    "DistStrat_Pearson_r",
    "DistStrat_Spearman_rho",
    "Band_Pearson_r",
    "Band_Spearman_rho",
    "TAD_Pearson_r",
    "TAD_Spearman_rho",
    "TAD_MSE",
    "MSE_raw",
    "RMSE_raw",
    "MAE_raw",
    "MSE_log1p",
    "RMSE_log1p",
    "MAE_log1p",
)


def _strip_ipython_magics(src: str) -> str:
    cleaned = []
    for line in src.splitlines():
        s = line.lstrip()
        if s.startswith("!") or s.startswith("%"):
            indent = line[: len(line) - len(s)]
            cleaned.append(f"{indent}pass" if indent else "")
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


def _make_synthetic_gt_dir(out_dir: str, chroms, n_bins: int = 72, seed: int = 101):
    os.makedirs(out_dir, exist_ok=True)
    idx_rows = []
    offset = 0
    for c_i, chrom in enumerate(chroms):
        rng = np.random.default_rng(seed + c_i)
        mat = np.zeros((n_bins, n_bins), dtype=np.float32)
        for i in range(n_bins):
            for j in range(i, min(n_bins, i + 18)):
                d = j - i
                rate = max(0.05, 8.0 * np.exp(-0.2 * d))
                if rng.random() < (0.7 if d <= 6 else 0.2):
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


def _make_synthetic_feature_pack(out_dir: str, chroms, n_bins: int = 72, seed: int = 202):
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    # 12 core_shared columns matching real human feature_pack
    col_specs = [
        ("rmsk_lcr_pc_exonic_fraction", "direct", "1", "yes", "none"),
        ("lcr_rna_G_rich_pc_exonic_fraction", "direct", "1", "yes", "none"),
        ("lcr_rna_C_rich_pc_exonic_fraction", "direct", "1", "yes", "none"),
        ("lcr_rna_GA_rich_pc_exonic_fraction", "direct", "1", "yes", "none"),
        ("lcr_rna_UC_rich_pc_exonic_fraction", "direct", "1", "yes", "none"),
        ("gencode_protein_coding_count", "indirect_tier1_control", "1", "yes", "none"),
        ("refseq_mean_gene_transcript_length_nt", "indirect_tier1_control", "1", "yes", "none"),
        ("rmsk_pc_exonic_bp", "indirect_tier1_control", "1", "yes", "none"),
        ("mirna_mature_count", "indirect_tier1_control", "1", "yes", "none"),
        ("rna_seq_sum_log1p_tpm_rep1", "indirect_tier2_context", "2", "yes", "GM12878"),
        ("rna_seq_sum_log1p_tpm_rep2", "indirect_tier2_context", "2", "yes", "GM12878"),
        ("mirna_expr_sum_log1p_cpm", "indirect_tier2_context", "2", "yes", "GM12878"),
    ]
    tiers_path = os.path.join(out_dir, "feature_tiers.csv")
    with open(tiers_path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["location", "feature", "description", "type", "level", "cell_line", "tier", "representative"])
        for col, sh, tr, rp, cl in col_specs:
            tp = "direct" if sh == "direct" else "indirect"
            w.writerow([f"bin_features.tsv.gz/{sh}", col, col, tp, "rna (bin)", cl, tr, rp])

    feat_names = [c[0] for c in col_specs]
    with gzip.open(os.path.join(out_dir, "bin_features.tsv.gz"), "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["chrom", "start", "end", "bin", "matrix_bin_index"] + feat_names)
        for ch in chroms:
            for b in range(n_bins):
                vals = [f"{float(rng.uniform(0.0, 5.0)):.4f}" for _ in feat_names]
                w.writerow([f"chr{ch}", b * 250000, (b + 1) * 250000, b, b] + vals)

    with gzip.open(os.path.join(out_dir, "pair_features.tsv.gz"), "wt", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["chrom", "bin_i", "bin_j", "kmer7_revcomp_cosine"])
        for ch in chroms:
            for i in range(0, n_bins, 2):
                for j in range(i, min(n_bins, i + 12)):
                    w.writerow([f"chr{ch}", i, j, f"{float(rng.uniform(0.05, 0.9)):.4f}"])
    return out_dir


class TestNotebookAndStaticContracts(unittest.TestCase):
    def test_notebook_valid_json_ast_and_15_metrics(self):
        nb_path = os.path.join(REPO_ROOT, "colab_afm_vs_transformer.ipynb")
        self.assertTrue(os.path.isfile(nb_path))
        with open(nb_path, "r", encoding="utf-8") as fh:
            nb = json.load(fh)
        self.assertGreaterEqual(len(nb["cells"]), 8)

        all_code = []
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                all_code.append(src)
                ast.parse(_strip_ipython_magics(src), filename=f"cell_{idx}")

        joined = "\n".join(all_code)
        self.assertIn("rna-benchmark-afm-transformer", joined)
        self.assertIn("hicgan.torch_pair_runner", joined)
        self.assertIn('FEATURE_SET = "core_shared"', joined)
        self.assertIn("eval_matrix_pair_no_ssim", joined)
        for m in EXPECTED_15_METRICS:
            self.assertIn(m, joined)
        # Ensure legacy Drive cGAN/Diffusion loading is NOT present
        self.assertNotIn("CORE12_DRIVE_ROOT", joined)
        self.assertNotIn("AUPRC_GTpos", joined)


@unittest.skipUnless(HAS_SCIPY, "numpy/scipy not installed")
class TestRunnerWithoutTorch(unittest.TestCase):
    def test_no_tensorflow_imported(self):
        self.assertNotIn("tensorflow", sys.modules)
        self.assertNotIn("keras", sys.modules)

    def test_cli_parse_arguments_and_feature_presets(self):
        args = tpr.parse_arguments(["--modelType", "transformer"])
        self.assertEqual(args.modelType, "transformer")
        self.assertEqual(args.featureSet, "core_shared")
        self.assertEqual(args.targetNorm, "p99_log10")
        self.assertEqual(args.binSize, 250000)

        args_afm = tpr.parse_arguments(["--modelType", "afm", "--afmGenerator", "transformer", "--featureSet", "pruned_core_6"])
        self.assertEqual(args_afm.afmGenerator, "transformer")
        fset, excl = tpr.resolve_feature_selection(args_afm.featureSet, args_afm.excludeFeatures)
        self.assertEqual(fset, "core_shared")
        self.assertEqual(len(excl), 6)

    def test_dry_run_real_human_250kb(self):
        data_dir = os.path.join(REPO_ROOT, "data", "human", "250kb", "rna_gt")
        fp_dir = os.path.join(REPO_ROOT, "data", "human", "250kb", "feature_pack")
        split_file = os.path.join(REPO_ROOT, "data", "human", "splits.txt")
        if not (os.path.isdir(data_dir) and os.path.isdir(fp_dir) and os.path.isfile(split_file)):
            self.skipTest("Real human 250kb dataset not available in workspace")

        for mtype in ("transformer", "afm"):
            res = tpr.main([
                "--modelType", mtype,
                "--dryRun",
                "--dataDir", data_dir,
                "--featurePackDir", fp_dir,
                "--splitFile", split_file,
                "--featureSet", "core_shared",
            ])
            self.assertTrue(res["dry_run"])
            self.assertEqual(res["selectedFeatureCount"], 12)
            self.assertTrue(res["hasPairFeatures"])
            self.assertGreater(res["splits"]["train"], 0)
            self.assertGreater(res["splits"]["val"], 0)
            self.assertGreater(res["splits"]["test"], 0)

    def test_p99_denorm_roundtrip(self):
        rng = np.random.default_rng(7)
        raw = rng.poisson(2.5, size=(32, 32)).astype(np.float32)
        raw = 0.5 * (raw + raw.T)
        hi = float(np.percentile(np.log1p(raw[raw > 0] * 10.0), 99.0))
        norm = utils.toP99LogUnitRange(raw, hi, scale_factor=10.0)
        rec = tpr.denormalize_prediction(norm, "p99_log10", hi)
        self.assertEqual(rec.shape, raw.shape)
        self.assertTrue(np.allclose(rec, rec.T))
        self.assertTrue(np.all(rec >= 0.0))


@unittest.skipUnless(HAS_SCIPY and HAS_TORCH, "PyTorch + numpy/scipy required")
class TestPyTorchEndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="hicgan_torch_test_")
        self.data_dir = os.path.join(self.tmp, "rna_gt")
        self.fp_dir = os.path.join(self.tmp, "feature_pack")
        self.split_file = os.path.join(self.tmp, "splits.txt")
        chroms = ["1", "2", "8", "3"]
        _make_synthetic_gt_dir(self.data_dir, chroms, n_bins=72)
        _make_synthetic_feature_pack(self.fp_dir, chroms, n_bins=72)
        with open(self.split_file, "w", encoding="utf-8") as fh:
            fh.write("chr2 train\nchr1 train\nchr8 val\nchr3 test\n")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_transformer_and_afm_end_to_end_cpu(self):
        tf_out = os.path.join(self.tmp, "out_transformer")
        tpr.main([
            "--modelType", "transformer",
            "--mode", "all",
            "--dataDir", self.data_dir,
            "--featurePackDir", self.fp_dir,
            "--splitFile", self.split_file,
            "--outputFolder", tf_out,
            "--device", "cpu",
            "--epochs", "2",
            "--valEvery", "1",
            "--minEpochs", "2",
            "--warmupEpochs", "1",
            "--nLayers", "2",
            "--nHeads", "4",
            "--dModel", "32",
            "--pairDim", "16",
            "--pairHidden", "32",
            "--rowChunk", "32",
        ])
        tf_ckpt = os.path.join(tf_out, "train_run", "best_model.pt")
        tf_npz = os.path.join(tf_out, "predict_run", "npz_matrices", "chr3.npz")
        self.assertTrue(os.path.isfile(tf_ckpt))
        self.assertTrue(os.path.isfile(os.path.join(tf_out, "train_run", "target_value_range.json")))
        self.assertTrue(os.path.isfile(os.path.join(tf_out, "train_run", "hicgan_metadata.pkl")))
        self.assertTrue(os.path.isfile(tf_npz))

        # Test AFM with pair_mlp generator (auto-pretrain + AFM)
        afm_mlp_out = os.path.join(self.tmp, "out_afm_mlp")
        tpr.main([
            "--modelType", "afm",
            "--afmGenerator", "pair_mlp",
            "--mode", "all",
            "--dataDir", self.data_dir,
            "--featurePackDir", self.fp_dir,
            "--splitFile", self.split_file,
            "--outputFolder", afm_mlp_out,
            "--device", "cpu",
            "--pretrainEpochs", "2",
            "--afmEpochs", "2",
            "--valEvery", "1",
            "--minEpochs", "2",
            "--warmupEpochs", "1",
            "--dModel", "32",
            "--pairDim", "16",
            "--pairHidden", "32",
            "--dWindows", "4",
            "--rowChunk", "32",
        ])
        self.assertTrue(os.path.isfile(os.path.join(afm_mlp_out, "train_run", "best_G.pt")))
        afm_npz = os.path.join(afm_mlp_out, "predict_run", "npz_matrices", "chr3.npz")
        self.assertTrue(os.path.isfile(afm_npz))

        # Test AFM initialized from trained transformer weights
        afm_tf_out = os.path.join(self.tmp, "out_afm_tf")
        tpr.main([
            "--modelType", "afm",
            "--afmGenerator", "transformer",
            "--initRun", tf_ckpt,
            "--mode", "all",
            "--dataDir", self.data_dir,
            "--featurePackDir", self.fp_dir,
            "--splitFile", self.split_file,
            "--outputFolder", afm_tf_out,
            "--device", "cpu",
            "--afmEpochs", "2",
            "--valEvery", "1",
            "--minEpochs", "2",
            "--nLayers", "2",
            "--nHeads", "4",
            "--dModel", "32",
            "--pairDim", "16",
            "--pairHidden", "32",
            "--dWindows", "4",
            "--rowChunk", "32",
        ])
        self.assertTrue(os.path.isfile(os.path.join(afm_tf_out, "predict_run", "npz_matrices", "chr3.npz")))

        # Verify evaluation compatibility with SSIM-free metrics
        gt_sp, _ = utils.getMatrixFromNpz(self.data_dir, "3", pBinSizeInt=250000)
        pr_sp, _ = utils.getMatrixFromNpz(os.path.join(afm_mlp_out, "predict_run", "npz_matrices"), "3", pBinSizeInt=250000)
        gt_raw = gt_sp.toarray().astype(np.float64)
        pr_raw = pr_sp.toarray().astype(np.float64)
        d_info = evaluation.compute_distance_curves(gt_raw, pr_raw, max_distance_bins=64)
        tad_info = evaluation.compute_tad_metrics(gt_raw, pr_raw, diamond_size=6)
        self.assertTrue(np.isfinite(d_info["pearson_auc"]))
        self.assertTrue(np.isfinite(tad_info["tad_pearson"]))


if __name__ == "__main__":
    unittest.main()
