# ===================== Arkadaşların sadeleştirilmiş feature profilleri (aç/kapa) =====================
# Hem rna_original_r3gan.ipynb hem rna_spade_v1.ipynb için aynı hücre.
# YER:  R3GAN -> "Çift feature kanalları" hücresinden HEMEN SONRA (yardımcı BCE hücresinden önce)
#       SPADE -> "SPADE v1 ekleri" hücresinden HEMEN SONRA ("## Eğitim" başlığından önce)
# Çift kanal için önceki hücrede PAIR_FEATURES = ["kmer7_revcomp_cosine"] yapılmalı (arkadaşlarda USE_PAIR_FEATURES = True).
# FEATURE_PROFILE = ""  -> hiçbir şey değişmez.
#
# Profiller, Hi-cGAN reposundaki colab_pruned_balanced_benchmark.ipynb'deki PROFILE_DEFS ile aynı:
# "core_shared" = feature_tiers.csv'de representative = yes, tier 1–2, HeLa / m6A / total RNA-seq hariç (insanda 12 sütun),
# ardından profilin "exclude" listesi düşülür.
# Yalnız feature SEÇİMİ onlarınki gibi. Ölçekleme, hedef normalizasyonu, pencere (64/8) ve kayıp bizim notebook'taki gibi kalır.

FEATURE_PROFILE = "pruned_core_6"   # "" | "pruned_core_6" | "pruned_core_7_with_lcr_total" | "pruned_no_mirna_4" | "core_shared_12"

CORE_SHARED_HUMAN = [
    "rmsk_lcr_pc_exonic_fraction",
    "lcr_rna_G_rich_pc_exonic_fraction", "lcr_rna_C_rich_pc_exonic_fraction",
    "lcr_rna_GA_rich_pc_exonic_fraction", "lcr_rna_UC_rich_pc_exonic_fraction",
    "gencode_protein_coding_count",
    "rna_seq_sum_log1p_tpm_rep1", "rna_seq_sum_log1p_tpm_rep2",
    "refseq_mean_gene_transcript_length_nt",
    "rmsk_pc_exonic_bp",
    "mirna_mature_count",
    "mirna_expr_sum_log1p_cpm",
]
_LCR_SUBTYPES = ["lcr_rna_G_rich_pc_exonic_fraction", "lcr_rna_C_rich_pc_exonic_fraction",
                 "lcr_rna_GA_rich_pc_exonic_fraction", "lcr_rna_UC_rich_pc_exonic_fraction"]
PROFILE_EXCLUDE = {
    "pruned_core_6": ["rna_seq_sum_log1p_tpm_rep2", "rmsk_lcr_pc_exonic_fraction"] + _LCR_SUBTYPES,
    "pruned_core_7_with_lcr_total": ["rna_seq_sum_log1p_tpm_rep2"] + _LCR_SUBTYPES,
    "pruned_no_mirna_4": ["rna_seq_sum_log1p_tpm_rep2", "rmsk_lcr_pc_exonic_fraction"] + _LCR_SUBTYPES
                         + ["mirna_mature_count", "mirna_expr_sum_log1p_cpm"],
    "core_shared_12": [],
}
PROFILE_TAGS = {"pruned_core_6": "pruned6", "pruned_core_7_with_lcr_total": "pruned7",
                "pruned_no_mirna_4": "pruned4", "core_shared_12": "core12"}
_PAIR_SUFFIX = {"kmer7_revcomp_cosine": "kmer7", "mirna_seed_sites_3utr": "seed"}

if FEATURE_PROFILE:
    if FEATURE_PROFILE not in PROFILE_EXCLUDE:
        raise ValueError(f"Bilinmeyen profil: {FEATURE_PROFILE}. Seçenekler: {list(PROFILE_EXCLUDE)}")
    _feats = [f for f in CORE_SHARED_HUMAN if f not in PROFILE_EXCLUDE[FEATURE_PROFILE]]
    CFG["FEATURES"] = _feats
    _pairs = list(CFG.get("PAIR_FEATURES", []))
    _tag = PROFILE_TAGS[FEATURE_PROFILE] + "".join("_" + _PAIR_SUFFIX[n] for n in _pairs)

    prepare_data(CFG)
    _header = pd.read_csv(Path(CFG["DATA_DIR"]) / "bin_features.tsv.gz", sep="\t", nrows=0).columns
    _absent = [f for f in _feats if f not in _header]
    if _absent:
        raise ValueError(f"Pakette olmayan feature: {_absent}")
    _n = sparse.load_npz(Path(CFG["DATA_DIR"]) / "targets" / "chr21.npz").shape[0]

    if "SPADE_RUN_TAG" in globals():                       # SPADE v1
        # SPADE_RUN_TAG doluysa (ör. "p5") sona eklenir: pruned6_kmer7_p5
        CFG["RUN_TAG"] = _tag + (f"_{SPADE_RUN_TAG}" if SPADE_RUN_TAG else "")
        OUT_ROOT = WORK_DIR / f"rna_spade_v1_{CFG['RUN_TAG']}_out"
        _k = len(_feats) + len(_pairs)
        assert pair_channels("chr21", _n, CFG).shape == (_n, _n, _k)
        assert make_generator(CFG).inputs[0].shape[-1] == _k and make_discriminator(CFG).inputs[0].shape[-1] == _k
    else:                                                  # R3GAN
        # CFG'deki RUN_TAG korunur, yalnız "feat27" kısmı profil adıyla değişir:
        # orig_feat27_kmer7 -> orig_pruned6_kmer7 | orig_feat27_p5_kmer7 -> orig_pruned6_p5_kmer7
        _base = CFG["RUN_TAG"]
        _ptag = PROFILE_TAGS[FEATURE_PROFILE]
        CFG["RUN_TAG"] = _base.replace("feat27", _ptag, 1) if "feat27" in _base else f"{_base}_{_ptag}"
        OUT_ROOT = WORK_DIR / f"rna_orig_r3gan_{DATASET}_{CFG['RUN_TAG']}_out"
        _k = cond_channels(CFG) if "cond_channels" in globals() else len(_feats)
        _f, _a = padded_features("chr21", _n, _n + 3, CFG)
        assert make_pair_window(_f, _a, 0, 0, 64, CFG["FEATURES"]).shape == (64, 64, _k)

    print(f"Feature profili AÇIK | {FEATURE_PROFILE}: {len(_feats)} feature + çift {_pairs} = {_k} koşul kanalı")
    print("  ", _feats)
    print(f"   RUN_TAG {CFG['RUN_TAG']} | çıktı: {OUT_ROOT}")
else:
    print("Feature profili KAPALI.")
