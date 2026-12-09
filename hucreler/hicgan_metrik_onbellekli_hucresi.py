# ===================== Arkadaşların değerlendirme koduyla ölçüm (ortak koşular + referanslar) — ÖNBELLEKLİ =====================
# YER: eski "Arkadaşların değerlendirme koduyla ölçüm" hücresinin YERİNE (rna_afm_pair, rna_pair_transformer,
#      rna_original_r3gan_ortak, rna_spade_v1_ortak — hepsinde aynı hücre). GPU gerekmez, eğitim yok.
# ÖNBELLEK: her koşunun kromozom sonuçları hicgan_metrikleri_ortak/onbellek/ altına yazılır. Bir sonraki çalıştırmada
#   tahmin dosyaları (pred_*_full.npy: değişiklik zamanı + boyut), experiment.json ve evaluation.py aynıysa koşu
#   yeniden hesaplanmaz, önbellekten okunur. Yalnız yeni ya da yeniden yazılmış koşular ölçülür.
#   Referanslar (P(d), kmer7 ham, seed ham) da bir kez hesaplanır. Hepsini baştan hesaplatmak için FORCE_RECOMPUTE = True.
# Kod: Hi-cGAN rna-benchmark-4way dalının EN SON evaluation.py'si (31e033b, 30 Kasım) birebir kopya:
#   r3gan_drive_paylasim/hicgan_evaluation_31e033b.py  (Drive'a yükle; repoya hiçbir şey yazılmaz, indirilmez)
# Metrikler onların evaluate_chromosome_pair fonksiyonundan: Composite_Score_100, Pearson_AUC, Spearman_AUC,
# AUPRC_GTpos, aktif hücre / satır toplamı korelasyonu, SSIM, TAD... Onlarla aynı ayar: ham sayım, üst üçgen,
# köşegenden 64 bin uzaklığa kadar bant (max_distance_bins = WINDOW).
# Bizim tahminler [0,1] normalize uzayda → ham sayıma geri: expm1(tahmin · hi) / 10 (normalize_target'ın tersi).
# AUPRC ve Spearman bu dönüşümden etkilenmez; Pearson ham uzayda hesaplandığı için etkilenir.
#
# Referans satırları (eğitimsiz):
#   "Baseline P(d) [aynı kromozom]"  : onların include_baseline'ı; hedefin kendi uzaklık ortalaması (sızıntılı tavan)
#   "Baseline P(d) [eğitim kromozomları]": eğitim kromozomlarının P(d) eğrisi (örnek dışı; onların yeni düzeltmesi)
#   "kmer7 ham" / "seed ham"         : çift feature matrisi doğrudan tahmin gibi (onların "eğitimsiz ham kmer7"si)

import importlib, shutil, sys

RUN_HICGAN_EVAL = True
EVAL_RUNS = ["pruned6", "pairtf", "afmpair", "rna_spade_v1_out", "kmer7_seed_out", "orig_feat27_out", "ensemble_human_250_z1"]
#   klasör adında geçen parçalar; None = Drive'da test tahmini olan bütün koşular (yavaş)
EVAL_REFERENCES = True
FORCE_RECOMPUTE = False

EVAL_SRC = next((p for p in [WORK_DIR / "r3gan_drive_paylasim" / "hicgan_evaluation_31e033b.py",
                             WORK_DIR / "hicgan_evaluation_31e033b.py",
                             WORK_DIR / "models" / "r3gan_drive_paylasim" / "hicgan_evaluation_31e033b.py"]
                 if p.is_file()), None)
if EVAL_SRC is None:
    raise FileNotFoundError("hicgan_evaluation_31e033b.py bulunamadı. models/r3gan_drive_paylasim içinden "
                            "Drive'da cs_bitirme/ ya da cs_bitirme/r3gan_drive_paylasim/ altına yükle.")


def _load_eval(src):
    pkg = Path("/content/hicgan_eval_31e033b") if Path("/content").is_dir() else Path(WORK_DIR) / "_hicgan_eval_31e033b"
    pkg.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, pkg / "evaluation.py")
    (pkg / "__init__.py").write_text("")
    # evaluation.py'nin "from . import utils" ile kullandığı tek fonksiyon (TAD insulation): Hi-cGAN utils'ten birebir
    (pkg / "utils.py").write_text(
        "def getDiamondIndices(pMatsize, pDiamondsize):\n"
        "    nr_diamonds = pMatsize - 2*pDiamondsize\n"
        "    if nr_diamonds <= 1:\n"
        "        raise ValueError(\"Diamondsize too large for Matsize\")\n"
        "    start_offset = pDiamondsize\n"
        "    rowEndList = [i + start_offset for i in range(nr_diamonds)]\n"
        "    rowStartList = [i-pDiamondsize for i in rowEndList]\n"
        "    columnStartList = [i+1 for i in rowEndList]\n"
        "    columnEndList = [i+pDiamondsize for i in columnStartList]\n"
        "    return rowStartList, rowEndList, columnStartList, columnEndList\n")
    if str(pkg.parent) not in sys.path:
        sys.path.insert(0, str(pkg.parent))
    for m in [m for m in sys.modules if m.startswith(pkg.name)]:
        del sys.modules[m]
    return importlib.import_module(f"{pkg.name}.evaluation")


def _raw(chrom, cfg):
    return sparse.load_npz(Path(cfg["DATA_DIR"]) / "targets" / f"{chrom}.npz").toarray().astype(np.float64)


def _to_raw(pred_norm, gt_raw, scale=10.0, pct=99.0):
    m = np.log1p(np.maximum(gt_raw, 0.0) * scale)
    nz = m[m > 0]
    hi = float(np.percentile(nz, pct)) if nz.size > 10 else float(nz.max()) if nz.size else 1.0
    p = np.nan_to_num(np.asarray(pred_norm, np.float64), nan=0.0, posinf=1.0, neginf=0.0)
    return np.expm1(np.clip(p, 0.0, 1.0) * hi) / scale


def _run_label(folder):
    exp = folder / "experiment.json"
    base = folder.parent.name if folder.name in ("spade_gan", "spade_l1", "r3gan", "afm", "transformer", "pair_mlp") else folder.name
    model = ("ENSEMBLE" if "ensemble" in base else "R3GAN" if "r3gan" in base else "AFM" if "afm" in base
             else folder.name.upper() if folder.name in ("transformer", "pair_mlp") else "SPADE")
    if exp.is_file():
        e = json.loads(exp.read_text())
        tags = {"kmer7_revcomp_cosine": "kmer7", "mirna_seed_sites_3utr": "seed"}
        pairs = "+".join(tags.get(p, p) for p in e.get("PAIR_FEATURES", [])) or "pair yok"
        return f"{model} | {len(e.get('FEATURES', []))} f. + {pairs} | seed {e.get('SEED', '?')} | {base}"
    return f"{model} | {base}"


def _find_eval_runs(cfg):
    found = {}
    for p in sorted(WORK_DIR.glob("rna_*_out/**/pred_chr1_full.npy")):
        f = p.parent
        if not all((f / f"pred_{c}_full.npy").is_file() for c in cfg["TEST_CHROMS"]):
            continue
        if EVAL_RUNS is None or any(k in str(f) for k in EVAL_RUNS):
            found[_run_label(f)] = f
    return found


COLS = ["Composite_Score_100", "Pearson_AUC", "Spearman_AUC", "AUPRC_GTpos", "AUROC_GTpos",
        "DistStrat_Pearson_log1p", "DistStrat_Spearman_log1p", "Pearson_GTpos_log1p", "Spearman_GTpos_log1p",
        "Marginal1D_Pearson_log1p", "SSIM_log1p", "Cosine_log1p", "TAD_Pearson", "MSE_log1p"]


import hashlib

CACHE = WORK_DIR / "hicgan_metrikleri_ortak" / "onbellek"
_EVAL_MD5 = hashlib.md5(Path(EVAL_SRC).read_bytes()).hexdigest()


def _fsig(paths):
    out = []
    for p in paths:
        p = Path(p)
        st = p.stat() if p.is_file() else None
        out.append([p.name, st.st_mtime_ns if st else None, st.st_size if st else None])
    return out


def _cache_key(label):
    return hashlib.md5(label.encode()).hexdigest()[:16]


def _cache_get(label, sig):
    f = CACHE / f"{_cache_key(label)}.json"
    if FORCE_RECOMPUTE or not f.is_file():
        return None
    d = json.loads(f.read_text())
    return pd.DataFrame(d["rows"]) if d.get("sig") == sig and d.get("label") == label else None


def _cache_put(label, sig, rows):
    CACHE.mkdir(parents=True, exist_ok=True)
    clean = [{k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in r.items()} for r in rows]
    (CACHE / f"{_cache_key(label)}.json").write_text(json.dumps(dict(label=label, sig=sig, rows=clean)))


def hicgan_eval_ortak(cfg):
    ev, W, test, gts = None, int(cfg["WINDOW"]), list(cfg["TEST_CHROMS"]), {}

    def _ev():
        nonlocal ev
        if ev is None:
            ev = _load_eval(EVAL_SRC)
            prepare_data(cfg)
        return ev

    def _gt(c):
        if c not in gts:
            _ev()
            gts[c] = _raw(c, cfg)
        return gts[c]

    def _score(label, per):
        rows = []
        for c in test:
            r = _ev().evaluate_chromosome_pair(_gt(c), per(c), chrom=c, include_baseline=False, max_distance_bins=W)
            rows.append(dict(koşu=label, chrom=c, **{k: float(r.get(k, np.nan)) for k in COLS}))
        return rows

    frames, n_new, n_cached = [], 0, 0

    def _run(label, sig, per):
        nonlocal n_new, n_cached
        hit = _cache_get(label, sig)
        if hit is not None:
            frames.append(hit); n_cached += 1
            print("önbellekten:", label, flush=True)
            return
        rows = per()
        _cache_put(label, sig, rows)
        frames.append(pd.DataFrame(rows)); n_new += 1
        print("ölçüldü:", label, flush=True)

    base_sig = [_EVAL_MD5, W, test]
    for label, folder in _find_eval_runs(cfg).items():
        sig = base_sig + [str(folder), _fsig([folder / f"pred_{c}_full.npy" for c in test] + [folder / "experiment.json"])]
        _run(label, sig, lambda folder=folder, label=label: _score(
            label, lambda c: _to_raw(np.load(folder / f"pred_{c}_full.npy"), _gt(c))))

    if EVAL_REFERENCES:
        data_sig = _fsig([cfg["DATA_ZIP"]])

        def _pd_rows():
            D = max(len(_gt(c)) for c in test)
            s, n = np.zeros(D), np.zeros(D)
            for c in cfg["TRAIN_CHROMS"]:
                g = _raw(c, cfg)
                for d in range(min(D, len(g))):
                    dg = np.diagonal(g, d); s[d] += dg.sum(); n[d] += dg.size
            ref_pd = s / np.maximum(n, 1)
            return _score("Baseline P(d) [eğitim kromozomları]",
                          lambda c: _ev().build_distance_decay_baseline(_gt(c), reference_pd=ref_pd))
        _run("Baseline P(d) [eğitim kromozomları]", base_sig + ["pd_train", data_sig, cfg["TRAIN_CHROMS"]], _pd_rows)

        def _same_rows():
            rows = []
            for c in test:
                g = _gt(c)
                r = _ev().evaluate_chromosome_pair(g, _ev().build_distance_decay_baseline(g), chrom=c,
                                                   include_baseline=True, max_distance_bins=W)
                rows.append(dict(koşu="Baseline P(d) [aynı kromozom]", chrom=c,
                                 **{k: float(r.get(f"Baseline_{k}", np.nan)) for k in COLS}))
            return rows
        _run("Baseline P(d) [aynı kromozom]", base_sig + ["pd_same", data_sig], _same_rows)

        pair_cfg = {**cfg, "PAIR_FEATURES": ["kmer7_revcomp_cosine", "mirna_seed_sites_3utr"]}
        for name, lab in [("kmer7_revcomp_cosine", "kmer7 ham (eğitimsiz)"), ("mirna_seed_sites_3utr", "seed ham (eğitimsiz)")]:
            def _pair_rows(name=name, lab=lab):
                folder = _pair_dir(pair_cfg)
                return _score(lab, lambda c: np.maximum(np.nan_to_num(np.load(folder / name / f"{c}.npy").astype(np.float64)), 0.0))
            _run(lab, base_sig + ["pair", name, data_sig], _pair_rows)

    per_chrom = pd.concat(frames, ignore_index=True)
    table = per_chrom.groupby("koşu")[COLS].mean().sort_values("Composite_Score_100", ascending=False)
    out = WORK_DIR / "hicgan_metrikleri_ortak"
    out.mkdir(exist_ok=True)
    per_chrom.to_csv(out / "kromozom.csv", index=False)
    table.to_csv(out / "ozet.csv")
    print(f"Kaydedildi: {out} | yeni ölçülen {n_new}, önbellekten {n_cached}")
    return table, per_chrom


if RUN_HICGAN_EVAL:
    hicgan_table, hicgan_per_chrom = hicgan_eval_ortak(CFG)
    display(hicgan_table.round(4))
