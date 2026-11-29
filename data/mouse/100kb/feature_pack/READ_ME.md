# fare_paketi_mm10_100kb — kısa açıklama

Fare (*Mus musculus*) RNA–RNA etkileşim matrisi için aday feature verisi: mm10 (GRCm38), 100 kb bin, TSS çapası.
250 kb fare paketiyle (`fare_paketi_mm10_250kb`) aynı sütunlar ve aynı tanımlar; yalnızca bin boyutu farklı. Ayrıntı: aşağıda "Bu paket ve 250 kb fare paketi".
İnsan paketleriyle aynı tanımlar; fare verisi olmayan sütunlar çıkarıldı, birkaçı fare karşılığıyla değiştirildi.
Ayrıntılı açıklama ve makale kaynakları ayrı belgede: "RNA–RNA feature paketi: açıklamalar ve kaynaklar" (`cs_bitirme` kök klasöründeki docx).

## Paketteki dosyalar

| Dosya | İçerik |
|---|---|
| `READ_ME.md` | Bu açıklama |
| `bin_features.xlsx` | Bin başına özellik tablosu: 27.268 bin (mm10, 100 kb), 47 özellik sütunu, 5 sayfa (insan paketindeki sayfa adları) |
| `bin_features.tsv.gz` | `bin_features.xlsx`'in 5 sayfasının tek tabloda birleşmiş hali: 5 kimlik + 47 özellik sütunu, aynı sütun sırası; sekmeyle ayrılmış, gzip'li metin. Python: `pandas.read_csv("bin_features.tsv.gz", sep="\t")`. Boş hücre = bilgi yok |
| `pair_features.tsv.gz` | Çift özelliği `kmer7_revcomp_cosine`; her satır aynı kromozomdaki bir bin çifti; sekmeyle ayrılmış, gzip'li metin (3.109.438 satır) |
| `feature_tiers.csv` | Her sütunun tanımı, tür, hücre hattı, kademe, temsilci, tekrarlı olduğu sütun ve dayanak makale (fareye özgü kanıt notlarıyla) |
| `rnainter_rna_ciftleri_insan_fare.csv` | RNAInter'da insan ve fare için RNA çifti türü × kanıt türü (deneysel / tahmin) kayıt sayıları |

## Binler

- Kromozomlar chr1–19, X, Y (mm10 boyutları, UCSC). Her kromozom 0'dan başlayarak 100 kb'lik binlere bölündü; son bin kromozom sonunda biter.
- İlk 5 sütun kimliktir: `chrom` (chr öneki yok), `start`, `end`, `bin` (genom boyunca 0–27267, kromozom sırası 1…19, X, Y), `matrix_bin_index` (kromozom içinde 0'dan; = start / 100 000).
- Genler GENCODE vM21 gen TSS'ine göre bine atandı. Bin tanımı ve TSS kuralı insan paketiyle aynı. Fare hedef matrisi henüz yok.
- Boş hücre = o bin için bilgi yok (ör. binde ilgili türde gen yok); sıfır değildir.

## İnsan paketinden farklar

| İnsan sütunu | Farede | Neden |
|---|---|---|
| `alu_3utr_sense/antisense_count` | `b1_3utr_sense/antisense_count` | Alu primatlara özgü; farede karşılığı B1 (RepeatMasker'da "Alu" ailesi altında listelenir) |
| `refseq_mean_gene_transcript_length_nt`, `..._gc_fraction` | `gencode_mean_gene_transcript_length_nt`, `..._gc_fraction` | Kaynak GENCODE vM21 transkript dizileri |
| `mirna_mature_count` | `gencode_miRNA_count` | Farede CS401 sembol eşlemesi yok; GENCODE vM21 miRNA genleri TSS'e göre sayıldı |
| `mirna_expr_sum_log1p_cpm` (GM12878 microRNA-seq) | `mesc_mirna_expr_sum_log1p_cpm` | Aynı tanım; kaynak ENCODE F121-9 fare ES hücresi microRNA-seq (ENCSR012KGU), tek replikat (aşağıda) |
| `rna_seq_*` (GM12878) | `mesc_rna_seq_*` | Fare RNAInter kayıtlarının çoğu embriyonik kök hücreden (MARIO, PARIS); ENCODE ES-Bruce4 poly(A)+ RNA-seq (ENCSR000CGU), C57BL/6 kökenli, mm10 referansıyla aynı suş |
| `pc_genes_with_3utr`, `pc_3utr_total_nt` | aynı ad | 3′UTR, GENCODE vM21 UTR/CDS koordinatlarından; gen başına temsilci = en uzun CDS'li protein-kodlayan transkript |
| `kmer7_revcomp_cosine` | aynı ad | Aynı temsilci transkriptlerden |

**Farede olmayanlar:** total RNA-seq, poly(A) BigWig sinyali (`polyA_rep2_*`), HeLa fraksiyon sütunları, m6A (`gse65380_*`), TPM'e bağlı splicing sütunları (baskın izoform). Bunların karşılığı olan, mm10'da ve uygun hücre tipinde güvenilir bir veri seçilmedi. Splicing'in yapısal sütunları (gen uzunluğu, intron ölçüleri, izoform sayısı) var.

## Sayfalar

| Sayfa | Özellik sütunu | İçerik |
|---|---|---|
| `direct` | 13 | LCR oranları (genomik ve ekzonik), RNA yönünde G/C/GA/UC tekrar alt tipleri, 3′UTR'de B1 sayıları |
| `indirect_tier1_control` | 10 | Gen sayıları, transkript uzunluğu, miRNA gen sayısı, LCR paydası |
| `indirect_tier2_context` | 9 | mESC ifadesi (ES-Bruce4, 2 replikat) ve mESC miRNA ifadesi (F121-9) |
| `indirect_tier3_partial` | 6 | CDS/UTR uzunlukları |
| `indirect_tier4_explore` | 9 | GC oranı, gen uzunluğu, intron ölçüleri, izoform sayısı |

### miRNA ifadesi sütunu: `mesc_mirna_expr_sum_log1p_cpm` (`indirect_tier2_context`)

- **Ne ölçer:** TSS'i bu binde olan miRNA genlerinin fare ES hücresindeki toplam ifadesi: log(1 + CPM toplamı). İnsandaki `mirna_expr_sum_log1p_cpm` ile aynı tanım ve aynı kod mantığı.
- **Kaynak:** ENCODE F121-9 fare ES hücresi microRNA-seq, ENCSR012KGU (dosya ENCFF988KBQ, mm10, GENCODE M21). ENCODE'da fare ES hücresi için tek microRNA-seq deneyi bu; hedefteki PARIS1 mESC ve MARIO mESC deneyleriyle aynı hücre tipi.
- **Bine yerleştirme:** 2.202 GENCODE vM21 miRNA geninin hepsi gen TSS'ine göre yerleşti. 1.693 binde değer var (miRNA geni olan bütün binler); ifadesi > 0 olan bin sayısı 363; binde miRNA geni yoksa boş.
- **Kontrol:** En yüksek bin chr7:3,20–3,30 Mb (miR-290–295 kümesi; fare ES hücresine özgü olduğu bilinen küme). `gencode_miRNA_count` ile Spearman 0,30; mESC mRNA ifadesiyle 0,27.
- **Sınırlamalar:** Tek biyolojik replikat (insanda iki); 4,7 milyon hizalanmış okuma, ENCODE'un önerdiği 5 milyonun biraz altında. F121-9, mRNA ifadesindeki ES-Bruce4'ten farklı bir ES hattı (129 × CAST melez). ENCODE hattı birden fazla lokusa hizalanan okumaları saymaz.
- **Seed'e dayanmaz:** fare hedefindeki tahmine dayalı mRNA–miRNA kayıtlarının kuruluş kuralını tekrar etmez.

## Bu paket ve 250 kb fare paketi

- **Aynı tanımlar:** Sütunlar, sayfa düzeni, tier'lar ve `feature_tiers.csv` 250 kb fare paketiyle aynı. Bütün değerler gen düzeyindeki kaynaklardan 100 kb binlere yeniden hesaplandı; 250 kb değerleri bölünmedi.
- **Binler:** mm10 kromozom boyutlarından (UCSC), 250 kb paketiyle aynı kural: kromozom sırası 1…19, X, Y; her kromozom 0'dan başlar.
- **Tutarlılık kontrolü:** Bin boyutundan bağımsız toplamlar 250 kb paketiyle aynı: gen sayıları (55.413 gen, 21.938 protein-kodlayan), 3′UTR toplamı, B1 sayıları, LCR ekzonik ve genomik baz toplamları, mESC TPM toplamı, miRNA CPM toplamı.
- **Paketleme kodunun doğrulaması:** Aynı paketleme kodu 250 kb'de çalıştırıldığında `fare_paketi_mm10_250kb` ile aynı tablo çıktı (sütunlar, sayfalar ve çift dosyası birebir; iki hücrede 10⁻¹² düzeyinde yuvarlama farkı).
- **Çift özelliği:** `kmer7_revcomp_cosine` sıfır olmayanlarda medyan 0,26, en büyük 0,88.

## Makale dayanağı (fare)

Tanımların dayanağı insan paketiyle aynı makaleler; Setti 2026 insan ve fare verisini birlikte analiz ediyor (PARIS1 mESC, PARIS2 fare beyni, MARIO; fare verisi mm10). Fareye özgü, metinde doğrulanan bulgular:

| Bulgu | Yer (Setti 2026) | İlgili sütun |
|---|---|---|
| Lhx1os (fare lncRNA'sı) ekzon 3'te antisense SINE B1 taşıyor; etkileştiği RNA'larda sense B1 fazla | Suppl. Fig. 4g | `b1_3utr_sense/antisense_count` |
| Lhx1os hedeflerinde GA-rich LC zenginleşmiş; tamamlayıcı 7-mer'ler Lhx1os'un B1 bölgesinde | Fig. 4c, Suppl. Fig. 4h–i | `lcr_rna_GA_rich_*`, `lcr_rna_UC_rich_*` |
| Genel analizde Alu/B1 zenginleşmesi yok | Fig. 3f | B1 sütunları tier 3 |
| Etkileşim bölgesi tercihi deneye göre değişiyor: çoğunda 5′UTR, PARIS2 fare beyninde CDS. PARIS1 mESC'deki 3′UTR tepesi tek RNA'dan (Zmpste24, 254 etkileşim) | Fig. 3a–b | CDS/UTR uzunlukları |
| Fare MARIO verisinde RIME dahil araçların başarısı düşük | Supplementary Data 5 | — |

**Fare deneylerinde LCR zenginleşmesi (Fig. 1b, figürden okundu):** PARIS1 mESC (SR log2OR 1,0; LC 0,6) ve MARIO mESC (SR 0,9; LC 0,8) deneylerinde var; PARIS2 fare beyninde (polyA) yok, hafif azalmış (SR −0,1; LC −1,0). Makaledeki "SR 14 deneyin 12'sinde, LC 8'inde" sayıları bu iki mESC deneyini içeriyor. B1 (figürde "SINE Alu B1") farede zenginleşmiyor: mESC deneylerinde anlamlı değil, beyinde azalmış (−1,5).

## Hedef sızıntısı (leakage)

Fare RNAInter tablosunda da tahmin kayıtları baskın: mRNA–miRNA kayıtlarının %90'ı yalnızca hesaplamalı tahmin (1.561.626 / 1.735.257), ve 44.000 kayıt IntaRNA tahmini. Bu yüzden seed eşleşmesi sayısı bu pakette yok; IntaRNA/RIblast gibi etkileşim enerjisi feature'ları da pakette yok. Paketteki sütunların hiçbiri RNAInter kayıtlarından türetilmedi.

## Bilinen not

`gencode_lncRNA_count` insan paketindeki tanımla aynı: gen türünde "lncrna" geçenler ve "antisense" sayılıyor; GENCODE'un "lincRNA" türü bu sayıma girmiyor (`splicing_n_lncRNA_genes` ise yalnızca lincRNA sayıyor). Karşılaştırılabilirlik için insan tanımı korundu.

## Kaynak veri ve kod

- `RNA_feature_research/02_data_sources/Fare/` (GENCODE vM21, UCSC mm10 RepeatMasker, mm10 kromozom boyutları, ENCODE ENCSR000CGU, ENCODE ENCSR012KGU).
- Kod: `RNA_feature_research/03_processed_features/multi_resolution/build_mouse_features.py` (BIN_KB=100) ve `package_mouse_features.py` (sayfa düzeni ve miRNA ifadesi sütunu); paketin parçası değil.
