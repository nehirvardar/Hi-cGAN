# Cascading modeller — RNAInter etkileşim matrisi tahmini

**17 Aralık 2026 · 01–05 tamamlandı.** İnsan GRCh38, 250 kb çözünürlük, kromozom içi tahminler.

AFM tahminini ikinci aşamada çift başlı residual U-Net ile düzelttik. Ardından iki tahmini birleştirip etkileşim olasılığı düşük hücreleri sıfırladık. **İkinci aşama GAN kullanmıyor.** Birinci aşamadaki AFM adversarial eğitim içeriyor.

Sekiz test kromozomunda AFM'nin Composite skoru **55.42**, Dual-Head'in **56.48**. 05'te ana seçim yine **Hard 0.040 (Balanced, 58.44)** oldu. Hard 0.075 en yüksek Composite'i verdi (**58.63**), ancak AUROC 0.8839'a düştü. Sıralamayı koruma kuralı hafif hibrit eşiklemeyi seçti. Bu ayar eşiksiz ensemble'a göre Composite'i 57.02'den 57.28'e çıkarırken AUPRC ve AUROC'de 0.001'den az kayıp verdi.

## Sonuçları nasıl okumalı?

| Düzen | Eğitim | Doğrulama | Test |
|---|---|---|---|
| İlk R3GAN / SPADE deneyleri | 13 kromozom, chr19 dahil | chr8, 10, 14 | chr1, 3, 5, 7, 9, 11, 17 |
| AFM 01–05 | chr2, 4, 6, 12, 13, 15, 16, 18, 20, 21, 22, X | chr8, 10, 14 | chr1, 3, 5, 7, 9, 11, 17, **19** |

Ana rapor AFM referansındaki 8 test kromozomunu kullanıyor. **Ortak 7** tablosu aynı tahminlerden chr19 çıkarılarak hesaplandı. Bu işlem eski deneylerle eğitim kümesi farkını ortadan kaldırmıyor. Farklı tablolardaki 8 ve 7 kromozom ortalamaları doğrudan karşılaştırılmamalı.

Kromozomlar eşit ağırlıklı. Ortak değerlendirme kodunda (../r3gan_drive_paylasim/hicgan_evaluation_31e033b.py) Pearson ve Spearman AUC ham sayımlarda mesafeye göre, MAE ham sayımlarda aynı 64 binlik bantta (0 ≤ j − i < 64) hesaplanıyor. AUPRC ve AUROC tüm üst üçgende hedefin pozitifliğini, SSIM log1p uzayındaki yapıyı ölçüyor. Sıfır oranı tüm matrise ait. MAE'de düşük, diğer performans ölçülerinde yüksek değer daha iyi.

Composite'in %25'i AUPRC, %25'i mesafeye göre korelasyonlar, %20'si pozitif hücre korelasyonları, %15'i satır/sütun toplamı korelasyonları ve %15'i yapısal benzerlikten geliyor. AUROC ve MAE doğrudan skora girmiyor.

## AFM serisi · çalıştırma sırası

| Notebook | İşlev |
|---|---|
| [01 · AFM OOF](01_afm_seed42_oof4.ipynb) | Dört kat ve bir tam model eğitir. 23 kromozomluk paketi yazar. |
| [02 · Dual-Head](02_afm_dual_head_resunet.ipynb) | İki kayıp ayarını karşılaştırır. Ağırlıkları ve test tahminlerini kaydeder. |
| [02b · Görseller](02b_afm_dual_head_gorseller.ipynb) | Gerçek matris, AFM, Dual-Head, yerel hata ve kromozom farklarını gösterir. |
| [03 · Tekil işlemler](03_afm_threshold_gating_ensemble.ipynb) | Çıktı eşiği, sınıflandırma eşiği ve ağırlıklı ortalamayı ayrı ayrı tarar. |
| [04 · Ensemble + gating](04_afm_ensemble_classification_gating.ipynb) | AFM ağırlığını ve sınıflandırma eşiğini birlikte seçer. |
| [05 · Hard, soft, hibrit](05_afm_hard_soft_hybrid_gating.ipynb) | Sabit AFM ağırlığında 70 ayarı karşılaştırır ve Balanced tahminlerini kaydeder. |

01 ve 02 eğitim gerektiriyor. 02b tahminleri okuyor. 03–05 doğrudan 02'nin kayıtlı modelini kullanıyor. Her biri ayrı çalıştırılabilir. Başka bir 02 koşusu kullanılırsa ilgili notebook'taki `RUN` yolu değiştirilmeli.

### 01 · Neden AFM?

Referans ölçümde AFM seed 42, Pearson_AUC 0.5984 ve MAE 0.1264 verdi. Saf PairMLP için bu değerler 0.5912 ve 0.1356, global ölçeğe çevrilmiş R3GAN-pair için 0.5753 ve 0.1331 idi. Bu yüzden referans AFM notebook'undaki (../colab_afm_vs_transformer.ipynb) ayarlarla başladık. Yeniden eğittiğimiz AFM 0.598255 Pearson_AUC ve 0.126773 MAE verdi.

- Kaynak dal `rna-benchmark-afm-transformer`, sürüm `a71800bab4e9eab7bd137dbca17b46b6f24c73b9`. Seed 42, `core_shared` 12 özellik, kmer7 ve genomik mesafe. PairMLP için 200 epoch ön eğitim ve AFM için 300 epoch üst sınırı.
- 12 eğitim kromozomu üçerli dört gruba ayrıldı. Her kat kalan dokuz kromozomla eğitildi. Dışarıda tutulan üç kromozomun tahminleri ikinci aşamanın eğitim girdisi oldu. Val/test tahminleri 12 kromozomla eğitilen tam modelden geldi.
- Her katın hedef ve kmer7 ölçeği kendi eğitim kümesinden hesaplandı. İkinci aşamada ham tahminler ortak eğitim ölçeğine dönüştürüldü. Paket 23 kromozom, `GLOBAL_HI = 4.110873864173311`.

### 02 · İkinci aşama ne kazandırdı?

İki baş başlangıçta önselin karekökünü üretir. Çarpımları sayısal tolerans içinde AFM tahminidir. U-Net, etkileşim varlığı ve pozitif hücrelerdeki şiddet için ayrı düzeltmeler öğrenir. Kayıp, ikili BCE + pozitif hücrelerde Huber + λ × sıralama kaybı + 0.05 × önselden mutlak sapma. Sıralama kaybı aynı penceredeki pozitif ve negatif hücreleri karşılaştırır.

Seed 42, 64 × 64 pencere, tahmin adımı 32, öğrenme oranı 0.0001, en fazla 60 epoch. İki koşunun en iyi **doğrulama Pearson_AUC** değerleri karşılaştırıldı. AUPRC ve Composite için ayrı ağırlıklar da saklandı.

| Doğrulama | Epoch | Pearson | AUPRC | Composite | Spearman | MAE | SSIM |
|---|---:|---:|---:|---:|---:|---:|---:|
| AFM | 0 | 0.552366 | 0.428404 | 51.7952 | 0.223030 | 0.060945 | 0.649731 |
| λ = 0 | 54 | 0.587249 | 0.419492 | 53.7370 | 0.222040 | 0.042456 | 0.733633 |
| **λ = 0.1** | **57** | **0.589640** | 0.421624 | 53.9371 | 0.221868 | 0.042358 | 0.736656 |

Seçilen modelin 8 kromozomda AFM'ye göre Pearson kazanımı 0.0136, SSIM kazanımı 0.0629 ve MAE azalması yaklaşık %19.3. AUPRC 0.0047 düştü. Sıralama terimi doğrulamada küçük ek kazanç sağladı. Tek seed ve farklı seçilmiş epoch'lar bu farkın genellenebilirliğini sınırlıyor.

### 03 · Eşik ve ensemble ayrı ayrı

12 normalize çıktı eşiği, 12 varlık skoru eşiği ve 9 AFM ağırlığı denendi. Aşağıdaki satırlar her yöntemin doğrulamadaki en yüksek Composite değerini ve ayrıca seçilen ayarı gösteriyor.

| Doğrulama | Parametre | Composite | Pearson | AUPRC | Spearman | AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Dual-Head | — | 53.9370 | 0.58964 | 0.42162 | 0.22187 | 0.95516 |
| Çıktı eşiği | 0.050 | 56.0319 | 0.58822 | 0.39529 | 0.43103 | 0.87016 |
| Varlık eşiği | 0.075 | 55.9839 | 0.58855 | 0.39801 | 0.42674 | 0.87588 |
| Ensemble | α = 0.10 | 54.2719 | 0.59469 | 0.42613 | 0.22227 | 0.95617 |
| **Seçilen varlık eşiği** | **0.025** | **55.3468** | 0.58948 | 0.41408 | 0.34719 | 0.91578 |

İlk iki eşik AUPRC toleransını aştı. Seçilen 0.025 eşiği testte Dual-Head'e göre Composite'i 1.1582 puan yükseltti. Pearson değişimi −0.0001, AUROC değişimi −0.0291 oldu. Ensemble doğrulamada Pearson ve AUPRC'yi birlikte yükselttiği için 04'te iki işlemi birleştirdik.

### 04 · Ensemble ve sınıflandırma eşiğini birlikte seçme

Ham sayımda `M = α × AFM + (1 − α) × Dual-Head`. Varlık başının skoru `p < t` olan hücrelerde M sıfırlanıyor. 8 ağırlık × 10 eşik = 80 kombinasyon. Aşağıdaki toleranslar eşiksiz **Dual-Head doğrulama** değerlerinden mutlak düşüşlerdir.

| Seçim kuralı | Uygun aday | α | t | Val Composite | Val Pearson | Val AUPRC | Val AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Balanced · AUPRC ≤ 0.010 ve Pearson ≤ 0.005 düşüşle en yüksek Composite | 61 | 0.125 | 0.040 | 56.1169 | 0.59419 | 0.41343 | 0.90096 |
| Best Composite · kısıtsız | 80 | 0.125 | 0.075 | 56.3021 | 0.59301 | 0.40221 | 0.87619 |
| Best Pearson · kısıtsız | 80 | 0.125 | 0 | 54.2863 | 0.59483 | 0.42678 | 0.95628 |
| Ranking Preserved · AUPRC ve AUROC ayrı ayrı ≤ 0.005 düşüşle en yüksek Composite | 8 | 0.125 | 0 | 54.2863 | 0.59483 | 0.42678 | 0.95628 |

Dört kural da %12.5 AFM + %87.5 Dual-Head seçti. Best Pearson ve Ranking Preserved aynı tahmini verdiği için test tablolarında tek satırda gösteriliyor. Toleranslar test sonuçlarına garanti vermiyor.

## AFM serisi · test sonuçları

Pearson ve Spearman sütunları AUC, SSIM log1p, MAE ham sayım değerleridir. Sıfır oranları yüzde olarak verilmiştir.

### Ana değerlendirme · 8 kromozom

| Model | Composite | Pearson | AUPRC | Spearman | MAE | SSIM | AUROC | Sıfır % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 AFM | 55.424763 | 0.598255 | 0.506110 | 0.310461 | 0.126773 | 0.600563 | 0.947178 | 0 |
| 02 Dual-Head | 56.479898 | 0.611869 | 0.501395 | 0.308893 | 0.102369 | 0.663478 | 0.945860 | 0 |
| 03 Gating 0.025 | 57.638108 | 0.611768 | 0.494590 | 0.411050 | 0.101848 | 0.663277 | 0.916738 | 76.76 |
| **04 Balanced** | **58.437295** | 0.618188 | 0.493598 | 0.443890 | 0.102706 | 0.678571 | 0.903431 | 81.99 |
| 04 Best Composite | 58.629870 | 0.617326 | 0.483116 | 0.480346 | 0.101709 | 0.678795 | 0.883833 | 86.95 |
| 04 Eşiksiz ensemble | 57.019668 | 0.618917 | 0.506255 | 0.309830 | 0.104365 | 0.676645 | 0.946923 | 0 |

### Ortak değerlendirme · 7 kromozom

| Model | Composite | Pearson | AUPRC | Spearman | MAE | SSIM | AUROC | Sıfır % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 AFM | 53.691603 | 0.586189 | 0.476275 | 0.282639 | 0.086873 | 0.610493 | 0.952026 | 0 |
| 02 Dual-Head | 54.685754 | 0.595086 | 0.471879 | 0.281526 | 0.064468 | 0.682605 | 0.950933 | 0 |
| 03 Gating 0.025 | 55.982235 | 0.594977 | 0.464421 | 0.395315 | 0.063962 | 0.682436 | 0.918280 | 81.55 |
| **04 Balanced** | **56.802712** | 0.602476 | 0.463168 | 0.429794 | 0.065209 | 0.694571 | 0.903772 | 85.99 |
| 04 Best Composite | 57.029856 | 0.601596 | 0.453500 | 0.467124 | 0.064421 | 0.694836 | 0.884391 | 89.72 |
| 04 Eşiksiz ensemble | 55.223454 | 0.603251 | 0.476679 | 0.282149 | 0.066719 | 0.692577 | 0.951825 | 0 |
| Referans PairMLP → residual cGAN | 56.19 | 0.598 | 0.445 | 0.463 | — | 0.694 | 0.886 | — |

### Çıkarımlar ve sınırlar

- **İkinci aşama tek başına katkı sağladı.** Eşik ve ensemble öncesinde 02, AFM'ye göre Composite'i 8 kromozomda 1.0551, ortak 7'de 0.9942 puan artırdı. Kazanç chr19 çıkarıldığında da sürüyor.
- **Sıralama için eşiksiz ensemble öne çıkıyor.** AFM'ye göre Pearson 0.5983'ten 0.6189'a, SSIM 0.6006'dan 0.6766'ya çıktı. AUPRC ve AUROC farkları 0.0003'ten küçük. MAE, Dual-Head'e göre 0.0020 daha yüksek.
- **Eşiğin maliyeti var.** Aynı ensemble üzerinde t = 0 → 0.075 değişimi Spearman'ı 0.3098'den 0.4803'e çıkarırken AUROC'yi 0.9469'dan 0.8838'e indirdi. Çok sayıda hücreyi sıfıra eşitlemek sıralamadaki bağları değiştiriyor. Yüksek Composite her ölçütte daha iyi tahmin anlamına gelmiyor.
- **05 için ana referans 04 Balanced.** Best Composite'e göre yalnızca 0.1926 puan geride. AUPRC 0.0105, AUROC 0.0196 daha yüksek. Yine de Balanced seçim kuralı AUROC'yi sınırlamıyor.
- **cGAN karşılaştırması.** Ortak 7'de 04 Balanced ve Best Composite, raporlanan 56.19'u sırasıyla yaklaşık 0.61 ve 0.84 puan geçti. 8 kromozomda referans PairMLP + cGAN için Pearson / Spearman / MAE 0.6068 / 0.4781 / 0.1069, 04 Best Composite için 0.6173 / 0.4803 / 0.1017. Bu karşılaştırmalar tüm boru hattına ait. Önsel, özellikler ve kayıplar değiştiği için farkı yalnızca GAN'ın kaldırılmasına bağlayamayız.
- **Belirsizlik.** AFM serisi tek seed ile yürütüldü. Parametreleri doğrulamada seçtik ama önceki test sonuçlarını görerek sonraki deneyleri tasarladık. Bu nedenle sonuçlar keşif amaçlı. Küçük farkların tekrarlanabilirliği veya istatistiksel anlamlılığı gösterilmedi.

### 05 · Hard, soft ve hibrit gating

α = 0.125 sabit. 04'te en yüksek Composite taramanın üst eşiğinde geldiği için aralık 0.20'ye genişletildi. Amaç, eşiklemenin sıralama kaybını azaltırken Composite kazanımını ne ölçüde koruyabildiğini görmek.

| Yöntem | Uygulama | Ayar sayısı |
|---|---|---:|
| Hard | p < t ise 0, diğer hücrelerde M | 10 |
| Soft | M × sigmoid((p − t) / T) | 30 |
| Hibrit | p < t/2 ise 0, diğer hücrelerde soft sonucu | 30 |

Eşikler 0.005, 0.01, 0.025, 0.04, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20. Sıcaklıklar 0.005, 0.015 ve 0.03. Toplam 70 ayar ve 3 ek referans. Ana seçim Balanced, yardımcı kurallar 04 ile aynı.

**Doğrulamada seçilen ayarların test sonuçları.** Aynı ayarı seçen satırlar birleştirildi. Hard 0.040 hem kendi ailesinin hem genel Balanced kuralının seçimi. Soft ve Hibrit satırları kendi ailelerinin seçimlerini gösteriyor. Best Pearson eşiksiz ensemble'ı seçti. T yalnızca soft ve hibrit için geçerli.

04 ve 05'te aynı hard ayarları yeniden ölçüldüğünde Composite farkı 0.002 puanın altında kaldı. Yukarıdaki 04 tabloları özgün koşuyu, aşağıdaki tablolar 05 içindeki ölçümleri gösteriyor. Farklar aynı koşu içinde hesaplandı.

#### 8 test kromozomu

| Yöntem / seçim | t | T | Composite | Pearson | AUPRC | Spearman | MAE | SSIM | AUROC | Sıfır % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Hard · Balanced** | 0.040 | — | **58.436913** | 0.618187 | 0.493592 | 0.443870 | 0.102707 | 0.678571 | 0.903415 | 81.99 |
| Soft | 0.005 | 0.015 | 57.023176 | 0.618848 | 0.506261 | 0.309839 | 0.103869 | 0.677647 | 0.946942 | 0.00 |
| Hibrit | 0.075 | 0.015 | 58.389249 | 0.617743 | 0.494361 | 0.439206 | 0.101758 | 0.679308 | 0.905482 | 81.34 |
| Hard · Best Composite | 0.075 | — | 58.631047 | 0.617330 | 0.483129 | 0.480381 | 0.101709 | 0.678800 | 0.883854 | 86.95 |
| Eşiksiz · Best Pearson | 0 | — | 57.019668 | 0.618917 | 0.506255 | 0.309830 | 0.104365 | 0.676645 | 0.946923 | 0.00 |
| Hibrit · Ranking Preserved | 0.005 | 0.015 | 57.281062 | 0.618847 | 0.506146 | 0.330480 | 0.103858 | 0.677661 | 0.946025 | 48.28 |

#### Ortak 7 kromozom

| Yöntem / seçim | t | T | Composite | Pearson | AUPRC | Spearman | MAE | SSIM | AUROC | Sıfır % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Hard · Balanced** | 0.040 | — | **56.802275** | 0.602475 | 0.463160 | 0.429771 | 0.065209 | 0.694571 | 0.903753 | 85.99 |
| Soft | 0.005 | 0.015 | 55.228999 | 0.603187 | 0.476692 | 0.282206 | 0.066258 | 0.693617 | 0.951864 | 0.00 |
| Hibrit | 0.075 | 0.015 | 56.755349 | 0.602049 | 0.463964 | 0.425050 | 0.064444 | 0.695354 | 0.906000 | 85.47 |
| Hard · Best Composite | 0.075 | — | 57.031189 | 0.601601 | 0.453515 | 0.467163 | 0.064421 | 0.694842 | 0.884415 | 89.72 |
| Eşiksiz · Best Pearson | 0 | — | 55.223454 | 0.603251 | 0.476679 | 0.282149 | 0.066719 | 0.692577 | 0.951825 | 0.00 |
| Hibrit · Ranking Preserved | 0.005 | 0.015 | 55.519869 | 0.603186 | 0.476561 | 0.305487 | 0.066246 | 0.693632 | 0.950820 | 52.66 |

#### Sonuç ve model tercihi

- **Ana rapor için Hard 0.040.** Genişletilmiş tarama 04'ün Balanced ve Best Composite seçimlerini değiştirmedi. Sekiz kromozomda 0.075'e geçmenin getirisi 0.1941 Composite puanı, maliyeti 0.0105 AUPRC ve 0.0196 AUROC oldu.
- **Soft 0.005 eşiksiz ensemble'a çok yakın.** Sekiz kromozomda Composite farkı +0.0035, Spearman farkı +0.000009. İki çıktıda da tam sıfır oranı %0.
- **Hibrit 0.075, Hard 0.040'a yakın bir alternatif.** Sekiz kromozomda Composite 0.0477 puan daha düşük. MAE 0.102707'den 0.101758'e inerken SSIM 0.678571'den 0.679308'e çıktı. Ortak yedide de farklar aynı yönde. Tek koşu bu küçük farkların kalıcı olduğunu göstermiyor.
- **Sıralama önceliğinde Hibrit 0.005.** Eşiksiz ensemble'a göre Composite artışı sekiz kromozomda 0.2614, ortak yedide 0.2964 puan. Sekiz kromozomda hücrelerin %48.28'i sıfırlanırken AUPRC 0.000109 ve AUROC 0.000898 düştü. Bu karşılaştırmada T = 0.015, tam sıfıra geçiş sınırı p < 0.0025.

Koşu klasöründe `selection.json` seçim kurallarını ve parametreleri, `selected_validation.csv` doğrulama sonuçlarını, `test_by_chrom.csv` kromozom bazındaki ölçümleri içeriyor. `test_8.csv` ve `test_7.csv` ortalamaları, `delta_vs_04_balanced_*.csv` referansa göre farkları, `balanced_npz/` ana seçimin ham tahminlerini saklıyor.

### Kayıtlı Drive koşuları

Kök klasör `MyDrive/cs_bitirme/afm_core12_s42_oof4_v1/`. Aşağıdaki yollar bu köke göre verilmiştir.

| Koşu | Yol |
|---|---|
| 01 | `stage2/manifest.json` ve `stage2/chr*.npz` |
| 02 | `dual_head/20261217_160855/` · `rank_0.1/Pearson_AUC.weights.h5` |
| 03 | `dual_head/20261217_160855/postprocess/20261217_163913_757638/` |
| 04 | `dual_head/20261217_160855/04_ensemble_gate/20261217_164940_995319/` |
| 05 | `dual_head/20261217_160855/05_gating_final/20261217_171705_942846/` |

---

## İlk deneyler · R3GAN, SPADE ve PairMLP

Aşağıdaki bölümler AFM serisinden önceki deneylerin kaydıdır. Buradaki bulgular ilgili koşularla sınırlıdır.

## 1. Amaç

Hoca "cascading ensemble"e bakılmasını istedi. Buradaki soru, klasik ensemble'dan
(birden çok modelin tahminlerini ortalamak) farklı: **bir modelin tahminini ikinci bir
modele girdi olarak vermek.** Literatürde stacking (Wolpert 1992) ve cascade
generalization olarak geçer; şartı, birinci aşamanın tahminlerinin ikinci aşamaya
özellik olarak verilmesidir.

Bu projede test edilen somut soru şu: elimizdeki modeller farklı şeylerde iyi —
çift başlı modeller (pair_mlp, AFM-pair, R3GAN-pair) sıralamada (AUPRC ~0.45),
2B evrişimli SPADE ise yapısal dokuda (SSIM ~0.70). Birinin çıktısını diğerine
vererek ikisi birleştirilebilir mi?

Sızıntı kontrolü: birinci aşamanın eğitim kromozomları için tahminleri
**out-of-fold** üretilmek zorunda, yoksa ikinci aşama kendi eğitim verisinde
ezberlenmiş tahminler görür. Buradaki tüm cascade koşularında bu yapıldı.

Dikkat: pair_mlp ağırlıklarıyla başlatıp R3GAN kaybıyla eğitmeye devam etmek
(bizim R3GAN-pair koşusu) cascade **değildir** — orada tek model vardır, birinci
modelin tahmini ikinciye girdi olmaz. O bir ince ayar (fine-tuning).

---

## 2. Kullanılan modeller ve dosyaları

Bu bölüm ilk aşamalı deneylerde kullanılan dosyaları listeler.

### Birinci aşama (önsel üretenler)
| Dosya | Ne yapar | Çıktı klasörü (Drive) |
|---|---|---|
| `rna_cascade_stage1.ipynb` | R3GAN-pair, 13 katlı OOF (her eğitim kromozomu için ayrı eğitim) | `rna_cascade_stage1_r3gan_seed7_out/stage1_r3gan` |
| `rna_cascade_stage1_spade.ipynb` | SPADE, 4 katlı OOF | `rna_cascade_stage1_spade_out/stage1_spade` |
| `onsel_global_olcek_hucresi.py` | Önseli kromozom-başı p99'dan global p99 ölçeğine çevirir | `.../stage1_r3gan_globalp99` |

Her iki aşama-1 notebook'u da val/test kromozomlarının tahminlerini zaten eğitilmiş
tam koşudan kopyalar (o kromozomlar eğitimde hiç kullanılmadığı için sızıntı yok)
ve sonuçta `stage1_*` kanalı eklenmiş yeni bir çift-feature zip'i yazar.

### İkinci aşama
| Dosya | Ne yapar |
|---|---|
| `rna_spade_cascade.ipynb` | SPADE, önseli **ek koşul kanalı** olarak alır |
| `rna_spade_cascade_resid.ipynb` | SPADE, çıktı = `clamp(önsel + tanh(delta), 0, 1)`, delta sıfır başlangıçlı |
| `rna_cascade_stage2_r3gan.ipynb` | R3GAN-pair, SPADE önselini ek çift-feature kanalı olarak alır |
| `colab_pairmlp_cgan.ipynb` | Arkadaşların iki aşamalı boru hattı (pair_mlp OOF → residual U-Net); `REUSE_PRIOR_DIR` ile dışarıdan önsel alabiliyor |

### Ölçüm
| Dosya | Ne yapar |
|---|---|
| `esik_deneyi_ve_cgan_hucresi.py` | Val'de seçilmiş sıfır eşiği deneyi + npz klasörlerinin Composite'i |
| hicgan_metrik_onbellekli_hucresi.py (../hicgan_metrik_onbellekli_hucresi.py) | Tüm koşuların 15 metrikli önbellekli tablosu |

---

## 3. Sonuçlar

### 3.1 Kendi metriğimizle (Composite_Score_100, 7 test kromozomu)

| Koşu | Composite | AUPRC | AUROC | SSIM | Pearson_AUC | Spearman_AUC |
|---|---|---|---|---|---|---|
| Arkadaşlar: pair_mlp (4 kat) → residual cGAN | 56.19 | 0.445 | 0.886 | 0.694 | 0.598 | 0.463 |
| Ensemble, val'de seçilmiş eşik 0.15 | 55.03 | 0.447 | 0.891 | 0.672 | 0.573 | 0.463 |
| R3GAN-pair s7, val'de seçilmiş eşik 0.10 | 54.45 | 0.437 | 0.898 | 0.673 | 0.566 | 0.450 |
| Arkadaşlar: pair_mlp (4 kat), tek başına | 53.21 | 0.483 | 0.955 | 0.568 | 0.577 | 0.284 |
| Ensemble (AFM 42+7 + SPADE çapraz, w 0.8) | 53.10 | 0.468 | 0.954 | 0.649 | 0.575 | 0.283 |
| **R3GAN-pair s7 (aşama 1, kıyas noktası)** | **52.65** | 0.455 | 0.953 | 0.660 | 0.567 | 0.283 |
| SPADE önsel → R3GAN-pair | 52.11 | 0.454 | 0.953 | 0.641 | 0.562 | 0.282 |
| R3GAN önsel → SPADE, residual | 50.76 | 0.374 | 0.850 | 0.689 | 0.515 | 0.442 |
| R3GAN önsel → SPADE, ek kanal | 49.65 | 0.408 | 0.920 | 0.684 | 0.525 | 0.265 |
| SPADE çapraz, tek başına | 49.47 | 0.401 | 0.871 | 0.698 | 0.536 | 0.244 |

R3GAN önseliyle referans boru hattında çalıştırılan iki varyantın ortak Composite sonuçları bu kayıtta yok.

### 3.2 Arkadaşların metriğiyle (aynı tablo, SSIM yok)

Aynı ikinci aşama, farklı önsel:

| Koşu | Önsel Pearson_AUC | 2. aşama sonrası | kazanç |
|---|---|---|---|
| Arkadaşların önseli (pair_mlp 4 kat) | 0.5912 | 0.6068 | +0.0156 |
| Bizim önsel (R3GAN-pair, global ölçeğe çevrilmiş) + residual + GAN | 0.5753 | 0.5873 | +0.0120 |
| Bizim önsel + residual, **adv 0** | 0.5753 | 0.5884 | +0.0131 |

Spearman_AUC'de: arkadaşların 0.3127 → 0.4781; bizimki 0.3104 → 0.4251 (GAN'lı),
0.3104 → 0.4311 (GAN'sız).

### 3.3 Aşama 1 out-of-fold kalitesi (dışarıda bırakılmış AUPRC ortalaması)

| Aşama 1 | Kat sayısı | OOF AUPRC ort. | Tam modelin test AUPRC'si |
|---|---|---|---|
| R3GAN-pair s7 | 13 | 0.433 | 0.455 |
| SPADE | 4 | 0.363 | 0.401 |

OOF ve test farklı kromozomlarda ölçüldü. Bu fark tek başına sızıntı kontrolü sağlamaz.

### 3.4 R3GAN önseli ve GAN’sız residual U-Net · küçük delta sınırları

Delta deneyi (rna_r3gan_resunet_delta.ipynb) orijinal kromozom başı p99 önselini kullandı. Sıfır başlangıçlı U-Net için ağırlıklı L1, sürekli hedefe BCE ve düzeltme cezası kullandık. Tek seçim ölçütü doğrulama AUPRC idi.

| Delta sınırı | Epoch 0 | Eğitim sonrası en iyi doğrulama AUPRC | İlk görüldüğü epoch |
|---|---:|---:|---:|
| 0.05 | 0.417911 | 0.409534 | 3 |
| 0.10 | 0.417911 | 0.408464 | 9 |
| 0.20 | 0.417911 | 0.409529 | 9 |

Üç koşuda da epoch 0 seçildi. Yedi kromozomda seçilen sonuç bu yüzden önselle aynıydı (Composite 52.64372, AUPRC 0.45505). Eğitilmiş ağırlıkların Composite etkisi bu deneyden çıkarılamaz. Bu sonuç, 02'de birden fazla metriğin izlenmesine ve etkileşim varlığı ile şiddetinin ayrılmasına gerekçe oldu.

Drive koşusu `MyDrive/cs_bitirme/rna_r3gan_resunet_delta_out/20261217_152656/`.

---

## 4. Bulgular

1. **İlk SPADE/R3GAN kombinasyonları R3GAN referansını geçmedi.** En iyi
   cascade 52.11, tek başına R3GAN 52.65. Arkadaşlarınki ise geçiyor
   (53.21 → 56.19).

2. **SPADE’de residual bağlantılı koşunun Composite sonucu daha yüksekti.**
   Ek koşul kanalı olarak verilince SPADE önseli kullanmayı sıfırdan öğrenmek
   zorunda kalıyor. Bu koşuda cascade sonucu (49.65) neredeyse birebir SPADE'in
   tek başına sonucu (49.47). Residual bağlantıyla 50.76'ya çıkıyor.

3. **İkinci aşamanın kaybı sıralamayı korumuyorsa residual bağlantı yetmiyor.**
   Residual SPADE koşusunda eğitimin 0. adımında çıktı birebir önseldi (doğrulandı,
   fark 0.00e+00; önselin val AUPRC'si 0.418). Bir epoch sonra 0.304, sonra monoton
   düşüş. SPADE'in kaybı ağırlıklı L1 + adversarial; L1 düzenli düşerken val AUPRC
   düşüyor. Arkadaşların ikinci aşamasında ise hedefe BCE (ağırlık 0.2) ve delta
   cezası (0.05) var — BCE hedef uyumunu, delta cezası önselden sapmayı denetliyor. Sıralamanın korunması garanti değil.

4. **Aşamaların sırası değişince sonuç değişti.** SPADE'i ikinci aşamaya
   koyan iki deneme de 51'in altında; R3GAN-pair'i ikinci aşamaya koyan deneme 52.11.

5. **Bu kıyasta adversarial terim ek kazanç göstermedi.** `advWeight = 0` ile koşulan
   varyant, GAN'lı varyanttan bir tık daha iyi (0.5884 vs 0.5873 Pearson_AUC;
   0.4311 vs 0.4251 Spearman_AUC). Kayıp bileşenlerinin tek tek etkisi ayrıştırılmadı. Tek koşu, tek seed.

6. **Önselin kalitesi sonuca yansıyor, silinmiyor.** Daha iyi önsel → daha iyi
   çıktı, kazanç miktarı da benzer (+0.012 ile +0.016 arası). Yani ikinci aşama
   önseli ezmiyor, üstüne ekliyor.

7. **Tam sıfırların etkisi.** Bu koşularda sıfırlama Spearman_AUC ile birlikte Composite’i de yükseltti.
   Residual + clamp düşük bölgeleri sıfıra kırptığı için Spearman_AUC fırlıyor
   (0.265 → 0.442) ama AUPRC düşüyor (0.408 → 0.374). Bizim modellerimize val'de
   seçilmiş bir eşik uygulamak da aynı etkiyi veriyor (ensemble 53.10 → 55.03).
   Uyarı: eğitimsiz `seed ham` özelliği bu metrikte 55.86 alıyor, AUPRC'si 0.419.
   Composite tek başına verilirse yanıltıcı; AUPRC/AUROC ile birlikte verilmeli.

---

## 5. Metodolojik notlar ve eksikler

- **Çift normalizasyon hatası.** Çift-feature kanalları `load_pair_matrix` içinde
  `log1p(m)/p99` ile yeniden ölçekleniyor. Bu kmer7 gibi ham sayımlar için doğru,
  ama `stage1_*` kanalı zaten hedefle aynı [0,1] ölçeğinde bir tahmin.
  İlk cascade koşusu (49.65) önseli bu yüzden çarpıtılmış gördü. Sonraki
  koşularda `RAW_PAIR` ile düzeltildi. 49.65'in ne kadarının bundan kaynaklandığı
  ölçülmedi.
- **Aşama 2 (SPADE → R3GAN) koşusunda iki değişken birden değişti:** ek kanal ve
  başlangıç ağırlıkları (pair_mlp yerine sıfırdan BCE ön eğitimi, çünkü çift kanal
  sayısı değişince eski ağırlıklar uymuyor). 52.65 → 52.11 düşüşü tek başına ek
  kanala atfedilemez. Kontrol koşusu (kanal yok, yine sıfırdan ön eğitim)
  yapılmadı.
- **Kat sayısı farkı.** Bizim R3GAN önselimiz 13 katlı, arkadaşlarınki 4 katlı.
  13 kat, kat başına daha çok eğitim verisi demek.
- **Ölçek dönüşümü.** Bizim önsel kromozom-başı p99 ile, onların boru hattı global
  p99 (`GLOBAL_HI = 4.110874`) ile çalışıyor. Dönüşüm `q = clip(p · hi_kromozom / hi_global, 0, 1)`.
  Önceden kırpılmış değerler geri kazanılamaz. Kromozom ölçeği gerçek hedeften
  hesaplandığı için bu dönüşüm hedefi bilinmeyen bir örnekte doğrudan uygulanamaz.
- **Tek seed.** Cascade koşularının hiçbiri birden çok seed ile tekrarlanmadı.
  Sonuçlar arasındaki 0.5 puanlık farklar seed gürültüsü olabilir.
- Madde 2-6 arasındaki açıklamalar **hipotez**; her biri bir veya iki koşuya
  dayanıyor, kontrollü ablasyonlarla kanıtlanmış değil.
