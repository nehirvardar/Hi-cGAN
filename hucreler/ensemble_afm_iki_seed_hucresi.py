# ===================== Yalnız AFM: iki seed ortalaması (SPADE yok, w_AFM = 1.0) =====================
# YER: rna_afm_pair.ipynb'de ensemble_val_secim_hucresi'nin ALTINA, metrik hücresinin ÜSTÜNE.
# ensemble_val_secim_hucresi bu oturumda çalışmış olmalı (AFM_RUNS, TEST, _member, WORK_DIR, FEATURES oradan gelir).
# Amaç: testteki ensemble kazancının ne kadarının seed ortalamasından, ne kadarının SPADE'den geldiğini ayırmak.
# Önceden belirlenmiş bir kontrol, seçim yapılmıyor. Sonra metrik hücresini çalıştır: "ENSEMBLE ... yalnız AFM" satırı.

AFM2_DIR = WORK_DIR / "rna_ensemble_pruned6_kmer7_afm2seed_out"
AFM2_DIR.mkdir(parents=True, exist_ok=True)
(AFM2_DIR / "experiment.json").write_text(json.dumps(dict(
    MODEL="ensemble", FEATURES=FEATURES, PAIR_FEATURES=PAIR_FEATURES, SEED="42+7, yalnız AFM",
    MEMBERS=dict(AFM=AFM_RUNS), WEIGHTS=dict(AFM=1.0)), indent=2))
for c in TEST:
    p = _member(AFM_RUNS, c, "pred_{c}_full.npy")
    np.save(AFM2_DIR / f"pred_{c}_full.npy", (0.5 * (p + p.T)).astype(np.float32))
print("Kaydedildi:", AFM2_DIR, "| şimdi metrik hücresini çalıştır.")
