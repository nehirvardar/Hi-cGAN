# AFM → GAN’sız Dual-Head residual U-Net

Bu paket, RNAInter etkileşim matrisi için cascading ensemble deneylerinin notebook'larını içerir. Birinci aşama AFM adversarial eğitim kullanır. İkinci aşama U-Net GAN kullanmaz.

## Dosyalar

| Dosya | Kullanım |
|---|---|
| [01](01_afm_seed42_oof4.ipynb) | Seed 42 ile dört OOF AFM modeli ve bir tam AFM eğitimi |
| [02](02_afm_dual_head_resunet.ipynb) | İki kayıp ayarıyla ikinci aşama eğitimi |
| [02b](02b_afm_dual_head_gorseller.ipynb) | AFM ve Dual-Head görsel karşılaştırması |
| [03](03_afm_threshold_gating_ensemble.ipynb) | Eğitimsiz ayrı eşik, gating ve ensemble deneyleri |
| [04](04_afm_ensemble_classification_gating.ipynb) | 80 ensemble + gating kombinasyonu |
| [05](05_afm_hard_soft_hybrid_gating.ipynb) | 70 hard/soft/hibrit ayar ve final görselleştirme |
| [Deney günlüğü](DENEY_GUNLUGU.md) | Önceki başarısız deneyler, tablolar, yöntem ve sınırlamalar |
| [Drive dosya listesi](DRIVE_DOSYALARI.md) | Eğitim yapmadan kullanım ve sonuç paylaşımı için dosyalar |

## Kullanım

Sıfırdan üretmek için Colab GPU oturumunda önce 01, sonra 02 çalıştırılır. 01 kaynak kodu belirli bir Git sürümünden indirir. Veri de bu depodadır. İnternet ve depo erişimi gerekir.

Hazır ağırlıklarla kullanmak için Drive listesindeki gerekli dosyalar yerleştirilir, ardından 05 açılır. 05 eğitim yapmaz fakat doğrulama taramasını ve tahmini çalıştırır. 03 ve 04'ü tekrar çalıştırmak gerekmez. 05'in son hücresi Ground Truth, AFM, Dual-Head ve final Balanced haritalarını karşılaştırır.

Notebook'lardaki ROOT ve RUN yolları paylaşılan Drive klasörüne göre ayarlanmalıdır. Farklı eğitim koşusu kullanılırsa 03–05'in RUN değerleri de o koşuyu göstermelidir. Görselleştirme hücresindeki varsayılan yol mevcut raporlanan koşuya aittir.

Yeni veri üzerinde kullanım ayrıca aynı özellikleri ve veri biçimini hazırlamayı gerektirir.

## Sonuç

Final Balanced, ham sayımda %12.5 AFM + %87.5 Dual-Head ortalamasını kullanır. Varlık skoru 0.040 altındaysa tahmin sıfırlanır.

| Değerlendirme | Composite | Pearson_AUC | AUPRC | AUROC |
|---|---:|---:|---:|---:|
| 8 test kromozomu | 58.436913 | 0.618187 | 0.493592 | 0.903415 |
| Ortak 7, chr19 hariç | 56.802275 | 0.602475 | 0.463160 | 0.903753 |

Tek seed kullanıldı. Yeni AFM düzeninde chr19 testte, ilk R3GAN/SPADE deneylerinde eğitimdeydi. Aynı test sonuçları sonraki deneylerin tasarımında görüldüğü için sonuçlar keşif amaçlıdır. Ayrıntılı değerlendirme deney günlüğünde bulunur.

Notebook'lar ve belgeler GitHub'da, büyük veri ve ağırlıklar Drive'da paylaşılabilir. Bu paket ağırlıkları veya gerçek tahmin matrislerini içermez. Eski R3GAN/SPADE notebook'ları teslim kapsamı dışında, ana cascading klasöründe tutulur.
