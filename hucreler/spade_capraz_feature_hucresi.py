# ===================== Çapraz feature koşul kanalları (aç/kapa) — pair_mlp'den çıkan ders =====================
# YER: rna_spade_v1_ortak.ipynb'de feature profili hücresinden HEMEN SONRA ("## Eğitim" başlığından önce).
# Neden: Pencere modellerine giden koşul kanalları her feature için yalnız sqrt(x_i·x_j) (i'deki miRNA × j'deki miRNA).
# Farklı feature'ların eşleşmesi (i'de miRNA, j'de ifade edilen 3'UTR'li gen gibi) girdide yok; pair_mlp bunu
# öğrenilen bin temsilleriyle buluyor ve aynı 6 feature ile iki kat iyi sonuç veriyor.
# Bu hücre her feature ÇİFTİ (a, b) için simetrik bir kanal ekler: sqrt(0.5·(a_i·b_j + b_i·a_j)), a = b iken eski kanalla aynı.
# 6 feature -> 21 kanal (+ kmer7). Ölçek, aktif bin maskesi ve genomik sütun kuralı orijinal pair_channels ile aynı.
# Model, kayıp ve eğitim değişmez; yalnız koşul girdisi zenginleşir. Klasör adına _cross eklenir.
from itertools import combinations_with_replacement

CROSS_FEATURES = True

if CROSS_FEATURES:
    def _pair_channels_cross(chrom, n_bins, cfg=None):
        cfg = cfg or CFG
        names = list(cfg["FEATURES"])
        feat, act = load_bin_features(cfg)[chrom]
        if feat.shape[0] < n_bins:
            feat = np.pad(feat, ((0, n_bins - feat.shape[0]), (0, 0)))
            act = np.pad(act, (0, n_bins - act.shape[0]))
        feat, act = feat[:n_bins], act[:n_bins]
        gate = np.outer(act, act).astype(np.float32)
        v = [feat[:, k] * act if names[k] in GENOMIC_COLS else feat[:, k] for k in range(len(names))]
        chans = [np.clip(np.sqrt(0.5 * (np.outer(v[a], v[b]) + np.outer(v[b], v[a]))) * gate, 0.0, 1.0).astype(np.float32)
                 for a, b in combinations_with_replacement(range(len(names)), 2)]
        return np.stack(chans, axis=-1)

    def _with_pair_channels(cfg):
        # model giriş genişliği için kanal adları: feature çiftleri + çift feature'lar
        names = list(cfg["FEATURES"])
        cross = [f"{names[a]}*{names[b]}" for a, b in combinations_with_replacement(range(len(names)), 2)]
        return {**cfg, "FEATURES": cross + pair_names(cfg)}

    _pair_channels_base = _pair_channels_cross          # pair_channels() bunu çağırır (çift kanallar yine eklenir)
    CFG["CROSS_FEATURES"] = True
    if not CFG["RUN_TAG"].endswith("_cross"):
        CFG["RUN_TAG"] = CFG["RUN_TAG"] + "_cross"
    OUT_ROOT = WORK_DIR / f"rna_spade_v1_{CFG['RUN_TAG']}_out"

    prepare_data(CFG)
    _n = sparse.load_npz(Path(CFG["DATA_DIR"]) / "targets" / "chr21.npz").shape[0]
    _k = len(_with_pair_channels(CFG)["FEATURES"])
    _c = pair_channels("chr21", _n, CFG)
    assert _c.shape == (_n, _n, _k), (_c.shape, _k)
    assert make_generator(CFG).inputs[0].shape[-1] == _k and make_discriminator(CFG).inputs[0].shape[-1] == _k
    print(f"Çapraz feature AÇIK | {len(CFG['FEATURES'])} feature -> {_k - len(pair_names(CFG))} çift kanalı "
          f"+ {pair_names(CFG)} = {_k} koşul kanalı | RUN_TAG {CFG['RUN_TAG']} | çıktı: {OUT_ROOT}")
else:
    CFG.pop("CROSS_FEATURES", None)
    print("Çapraz feature KAPALI.")
