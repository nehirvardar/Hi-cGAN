# Drive'dan alınacak dosyalar

Ortak kök klasör:

`MyDrive/cs_bitirme/afm_core12_s42_oof4_v1/`

Yolları koruyarak kopyalayın. Paylaşılan Drive klasörüne erişim tek başına notebook'taki kişisel MyDrive yolunu değiştirmez. ROOT ve RUN ayarlarını kendi konumunuza göre düzenleyin.

## Hazır ağırlıklarla 03–05 çalıştırmak

Kök altından aşağıdakiler gerekir.

- [ ] `stage2/manifest.json`
- [ ] `stage2/chr*.npz` dosyalarının tamamı, 23 kromozom
- [ ] `dual_head/20261217_160855/config.json`
- [ ] `dual_head/20261217_160855/winner.json`
- [ ] `dual_head/20261217_160855/rank_0.1/Pearson_AUC.weights.h5`
- [ ] `dual_head/20261217_160855/npz_matrices/` klasörü, 8 test tahmini

stage2 paketi gerçek hedefleri, girdileri ve AFM tahminlerini içerir. manifest dosyası bütünlük kontrolü için gereklidir. Mevcut 05 için ilk aşamanın model checkpoint'lerini ayrıca almak gerekmez.

## Son sonuçları raporlamak ve görselleştirmek

05 koşusunun yolu:

`dual_head/20261217_160855/05_gating_final/20261217_171705_942846/`

- [ ] `selection.json`
- [ ] `selected_validation.csv`
- [ ] `validation.csv` ve `validation_by_chrom.csv`
- [ ] `test_by_chrom.csv`
- [ ] `test_8.csv` ve `test_7.csv`
- [ ] `delta_vs_04_balanced_8.csv` ve `delta_vs_04_balanced_7.csv`
- [ ] `balanced_npz/` klasörünün tamamı
- [ ] `gate_curves.png` ve `validation_curves.png`
- [ ] `gorseller/` klasörü, son görselleştirme hücresi çalıştırıldıysa

Sadece rapor için CSV ve PNG dosyaları yeterlidir. Dört haritayı yeniden çizmek için stage2 içindeki ilgili kromozom, 02'nin ilgili test tahmini ve 05'in balanced_npz tahmini gerekir. Eğitilmiş U-Net ağırlığı yalnızca kayıtlı matrisleri çizmek için gerekli değildir.

## Deney arşivi

İmkân varsa tüm `afm_core12_s42_oof4_v1/` klasörünü Drive'da koruyun. Buna dört OOF katı, full AFM modeli, 02'nin iki eğitim geçmişi ve alternatif checkpoint'leri de dahildir. Bunlar eğitim tarifi ve yeniden üretilebilirlik için değerlidir.

Önceki işlem çıktıları:

- `dual_head/20261217_160855/postprocess/20261217_163913_757638/` — 03
- `dual_head/20261217_160855/04_ensemble_gate/20261217_164940_995319/` — 04

## GitHub paylaşımı

GitHub branch'ine bu teslim klasöründeki notebook ve Markdown dosyaları konabilir. Ağırlıklar, stage2 paketi ve büyük NPZ arşivleri Drive'da kalabilir. Paylaşılabilir Drive bağlantısını README'ye ekleyin.

Bu liste beklenen dosya adlarına dayanır. Drive'ın güncel içeriği bu paket hazırlanırken doğrudan doğrulanmadı.
