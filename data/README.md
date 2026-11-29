# Multi-Resolution (`50kb` / `100kb` / `250kb`) Veri Klasör Yapısı

Bu dizin, **İnsan (GRCh38)** ve **Fare (mm10)** için farklı genomik çözünürlüklerdeki (`50kb`, `100kb`, `250kb`) hedef temas matrislerini (`rna_gt`) ve özellik paketlerini (`feature_pack`) barındırır.

## Klasör Düzeni

```text
data/
├── human/
│   ├── splits.txt                 # Tüm bin boyutlarında ortak kromozom ayrımı (train / val / test)
│   ├── 50kb/                      # --binSize 50000 (veya 50k / 50kb)
│   │   ├── rna_gt/                # chr1.npz .. chr22.npz, chrX.npz (+ opsiyonel chrom_index.csv)
│   │   └── feature_pack/          # bin_features.tsv.gz/.xlsx, feature_tiers.csv, pair_features.tsv.gz/.xlsx
│   ├── 100kb/                     # --binSize 100000 (veya 100k / 100kb)
│   │   ├── rna_gt/
│   │   └── feature_pack/
│   └── 250kb/                     # --binSize 250000 (veya 250k / 250kb — varsayılan)
│       ├── rna_gt/
│       └── feature_pack/
└── mouse/
    ├── splits.txt                 # Tüm bin boyutlarında ortak kromozom ayrımı (chr1..chr19, chrX)
    ├── 50kb/                      # --binSize 50000 (veya 50k / 50kb)
    │   ├── rna_gt/                # chr1.npz .. chr19.npz, chrX.npz (+ opsiyonel chrom_index.csv)
    │   └── feature_pack/          # bin_features.tsv.gz/.xlsx, feature_tiers.csv, pair_features.tsv.gz/.xlsx
    ├── 100kb/                     # --binSize 100000 (veya 100k / 100kb)
    │   ├── rna_gt/
    │   └── feature_pack/
    └── 250kb/                     # --binSize 250000 (veya 250k / 250kb — varsayılan)
        ├── rna_gt/
        └── feature_pack/
```

## Beklenen Dosyalar

Her `<species>/<binSize>/` klasörünün altında iki alt klasör yer alır:

1. **`rna_gt/`**
   - Kromozom bazlı seyrek hedef matrisler: `chr1.npz`, `chr2.npz`, ..., `chrX.npz` (`scipy.sparse` CSR/COO `.npz`).
   - *(Opsiyonel)* `chrom_index.csv`
2. **`feature_pack/`**
   - **1B bin özellikleri:** `bin_features.tsv.gz`, `bin_features.tsv` veya `bin_features.xlsx`
   - **Özellik katman/temsilci tablosu:** `feature_tiers.csv`
   - *(Opsiyonel)* **2B çift özellikleri:** `pair_features.tsv.gz`, `pair_features.tsv` veya `pair_features.xlsx`
   - *(Otomatik oluşturulur)* `_cache/` — İlk okumada hızlı `.npz` önbellekleri kendi klasörü altında otomatik üretilir (farklı bin boyutlarının önbellekleri birbirine karışmaz).

## Kullanım Örnekleri

```bash
# Yalnızca 50kb (veya 100kb / 250kb) verilerinin hazır olup olmadığını kontrol et:
python -m hicgan.benchmark --binSize 50kb --dryRun --skipMissingData
python -m hicgan.benchmark --binSize 100kb --dryRun --skipMissingData
python -m hicgan.benchmark --binSize 250kb --dryRun

# Tek bir bin boyutunda 4 senaryoyu çalıştır:
python -m hicgan.benchmark --binSize 100kb --skipMissingData

# 50kb, 100kb ve 250kb çözünürlüklerinin tamamını tek komutla test et ve karşılaştır:
python -m hicgan.benchmark --binSizes 50kb 100kb 250kb --skipMissingData
```
