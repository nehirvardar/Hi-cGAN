# ===================== SPADE + çapraz: VAL kromozomları için tahmin (ensemble ağırlığı val'de seçilsin diye) =====================
# YER: rna_spade_v1_ortak.ipynb'de "def masked_pearson" ile başlayan hücreden HEMEN SONRA,
#      "RUN_TRAIN = True" hücresinden ÖNCE.
# ÇALIŞTIRMA: bu hücreye tıkla -> Çalışma zamanı > "Öncekileri çalıştır" (Ctrl+F8) -> sonra bu hücreyi çalıştır.
#   Eğitim ve test hücreleri bunun ALTINDA kaldığı için çalışmaz. Eğitim yok, kayıtlı best_generator.npz kullanılır.
# Ayar hücreleri ortak çapraz koşudaki gibi olmalı (şu anki hali): FEATURE_PROFILE = "pruned_core_6",
#   PAIR_FEATURES = ["kmer7_revcomp_cosine"], CROSS_FEATURES = True. Klasör farklı çıkarsa hücre durur.
# Çıktı: rna_spade_v1_pruned6_kmer7_cross_out/spade_gan/valpred_{chr8,chr10,chr14}.npy
#   (test tahminlerine dokunulmaz; metrik hücresi "pred_*_full.npy" aradığı için bunları görmez)

def predict_full_chrom(predict, cfg, chrom):
    batch = cfg["INFER_BATCH"]
    window, stride = cfg["WINDOW"], cfg["GRID_STRIDE"]
    gt = load_target(chrom, cfg)
    n = gt.shape[0]
    cond3d = pair_channels(chrom, n, cfg)
    # büyük kromozomlarda pencere sayısı çok artmasın diye kaydırma yarım pencereye çıkar
    n_steps = max(1, int(np.ceil(max(1, n - window) / float(stride))) + 1)
    recon_stride = stride if (n_steps * (n_steps + 1)) // 2 <= 500 else max(stride, window // 2)
    gt_pad, coords = pad_to_grid(gt, window, recon_stride)
    c_pad, _ = pad_to_grid(cond3d, window, recon_stride)
    N = gt_pad.shape[0]
    up = np.array([(r, c) for r, c in coords if r <= c], dtype=np.int32)
    psum = np.zeros((N, N), np.float32)
    pcnt = np.zeros((N, N), np.float32)
    for b in range(0, len(up), batch):
        bc = up[b:b + batch]
        cw = np.stack([c_pad[r:r + window, c:c + window] for r, c in bc])
        pw = predict(cw, offset_features(bc, window)).numpy()[..., 0]
        for (r, c), p in zip(bc, pw):
            if r == c:
                psum[r:r + window, c:c + window] += 0.5 * (p + p.T); pcnt[r:r + window, c:c + window] += 1
            else:
                psum[r:r + window, c:c + window] += p; pcnt[r:r + window, c:c + window] += 1
                psum[c:c + window, r:r + window] += p.T; pcnt[c:c + window, r:r + window] += 1
    pred = psum / np.maximum(pcnt, 1.0)
    pred = 0.5 * (pred + pred.T)
    return gt, pred[:n, :n]


_SPADE_DIR = run_dir(CFG)
_EXPECTED = WORK_DIR / "rna_spade_v1_pruned6_kmer7_cross_out" / "spade_gan"
if _SPADE_DIR != _EXPECTED:
    raise ValueError(f"Klasör {_SPADE_DIR}, beklenen {_EXPECTED}. Profil / PAIR_FEATURES / CROSS_FEATURES ayarlarına bak.")
_saved = _SPADE_DIR / "best_generator.npz"
if not _saved.is_file():
    raise FileNotFoundError(f"En iyi checkpoint yok: {_saved}")
prepare_data(CFG)
_gen = make_generator(CFG)
restore_state(_saved, _gen.weights)


@tf.function(reduce_retracing=True)
def _predict_val(x, offset):
    return _gen([x, offset], training=False)


for _c in CFG["VAL_CHROMS"]:
    _gt, _pred = predict_full_chrom(_predict_val, CFG, _c)
    np.save(_SPADE_DIR / f"valpred_{_c}.npy", _pred.astype(np.float32))
    _iu = np.triu_indices(len(_gt))
    print(f"{_c} | val AUPRC (üst üçgen) {average_precision_score((_gt[_iu] > 0).astype(int), _pred[_iu]):.4f} | kaydedildi")
print("SPADE val tahminleri hazır:", _SPADE_DIR)
