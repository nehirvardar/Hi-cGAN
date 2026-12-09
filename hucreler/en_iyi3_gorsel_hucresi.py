# ===================== Görseller: hedef + en iyi 3 sonuç, ve karşılaştırma grafikleri =====================
# YER: rna_afm_pair.ipynb'de, ensemble_val_secim_hucresi'nden SONRA (WORK_DIR, CFG, load_target oradan gelir).
#      Yeni oturumdaysan önce o hücreyi çalıştır. Eğitim yok, yalnız kayıtlı test tahminleri okunur.
# Karşılaştırma grafikleri için arkadaşların metrik hücresinin kaydettiği hicgan_metrikleri_ortak/kromozom.csv kullanılır
# (yoksa o iki grafik atlanır).
#
# 1) Tam kromozom: hedef | 3 model (her biri ayrı panel, aynı renk skalası)
# 2) Yakın plan: köşegende hedefin en yoğun 128×128 bin penceresi, aynı 4 panel
# 3) Kromozom başına Composite (arkadaşların metriği): 3 model + eğitimsiz seed referansı
# 4) Alt metrikler (7 test kromozomu ortalaması): 3 model + seed referansı
# 5) PR eğrileri: 7 test kromozomu birlikte (üst üçgen)
# 6) Genomik uzaklığa göre AUPRC: model hangi uzaklıkta iyi, hangisinde zayıf
#
# Renkler: ısı haritaları tek ton (beyaz -> koyu mavi). Hedef kendi sıfır olmayanlarının %99'una göre ölçeklenir.
# Tahmin her hücreye bir olasılık verir; panelde yalnız hedefteki etkileşim sayısı kadar en yüksek hücre renkli
# görünür (gerisi beyaz), böylece "model her yerde etkileşim diyor" yanılsaması olmaz (yalnız gösterim).
# 1b / 2b) İlk N görünümü: modelin en yüksek N hücresi (N = hedefteki etkileşim sayısı) doğru / yanlış / kaçırılan
#           diye boyanır. Ölçeklemeden bağımsızdır; "hangisi doğru hücreleri buluyor" sorusunu doğrudan gösterir.
# Tam kromozomda 2×2 blokların EN BÜYÜĞÜ alınır ki tek hücrelik noktalar ekran küçültmesinde kaybolmasın.
# Çıktı: WORK_DIR/gorseller_en_iyi3/ (PNG, 200 dpi) + ekranda gösterim.

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from sklearn.metrics import precision_recall_curve

PLOT_MODELS = {   # etiket -> klasör (WORK_DIR altında); sıra = panel / renk sırası
    "Ensemble (AFM + SPADE, w 0.8)": "rna_ensemble_pruned6_kmer7_valsec_out",
    "SPADE (23 f. + kmer7 + seed)": "rna_spade_v1_kmer7_seed_out/spade_gan",
    "AFM (seed 7)": "rna_afmpair_human_250_pruned6_kmer7_afm_v2_seed7_out/afm",
}   # Pearson_AUC'ye göre ilk 3 (tek ensemble). 6 feature ile sınırlı karşılaştırma için SPADE satırı yerine:
#   "SPADE + çapraz": "rna_spade_v1_pruned6_kmer7_cross_out/spade_gan",
REF_LABEL = "seed ham (eğitimsiz)"   # karşılaştırma grafiklerinde gri referans; None = gösterme
HEAT_CHROMS = ["chr1", "chr17"]     # 1) ve 2) için; boş liste = bütün test kromozomları
ZOOM = 128                          # yakın plan pencere boyu (bin); 128 bin = 32 Mb
MAX_PIX = 500                       # tam kromozomda panel başına en fazla piksel

SERIES = ["#257de0", "#f47230", "#00b894"]       # mavi, turuncu, su yeşili (renk körlüğüne göre doğrulanmış ilk 3 sıra)
REF_COLOR, INK, INK2, GRID = "#8c8c8c", "#191919", "#666666", "#e6e6e6"
BLUE = LinearSegmentedColormap.from_list("beyaz_mavi", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
plt.rcParams.update({"axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titlecolor": INK, "axes.titlesize": 11, "axes.spines.top": False, "axes.spines.right": False})

OUT = WORK_DIR / "gorseller_en_iyi3"
OUT.mkdir(exist_ok=True)
TEST = list(CFG["TEST_CHROMS"])
COLOR = dict(zip(PLOT_MODELS, SERIES))

missing = [f"{f}/pred_{c}_full.npy" for f in PLOT_MODELS.values() for c in TEST
           if not (WORK_DIR / f / f"pred_{c}_full.npy").is_file()]
if missing:
    raise FileNotFoundError(f"Eksik tahmin: {missing[:3]}")


def _save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.show()


def _scale_gt(g):
    nz = g[g > 0]
    return np.clip(g / max(float(np.percentile(nz, 99)) if nz.size else 1.0, 1e-6), 0, 1)


def _pos_frac(g):
    return max(float((g[np.triu_indices(len(g))] > 0).mean()), 1e-4)


def _scale_pred(p, frac):
    # renkli hücre sayısı hedefle aynı olsun: en yüksek "frac" kadar hücre renkli, gerisi beyaz.
    # (Model her hücreye bir olasılık verir; medyandan başlatınca hücrelerin yarısı boyanıyordu.)
    lo, hi = np.quantile(p[np.triu_indices(len(p))], [1 - frac, 1 - frac / 50])
    return np.clip((p - lo) / max(hi - lo, 1e-6), 0, 1)


def _topn_codes(g, p):
    # modelin en yüksek N hücresi, N = hedefteki etkileşimli hücre sayısı. 0 boş, 1 kaçırılan, 2 yanlış, 3 doğru
    iu = np.triu_indices(len(g))
    gp = g > 0
    n_pos = int(gp[iu].sum())
    thr = np.partition(p[iu], len(iu[0]) - n_pos)[len(iu[0]) - n_pos] if n_pos else np.inf
    pp = p >= thr
    code = np.zeros(g.shape, np.int8)
    code[gp & ~pp] = 1; code[~gp & pp] = 2; code[gp & pp] = 3
    tp = int(np.triu(code == 3).sum())
    return code, tp, n_pos


TOPN_CMAP = ListedColormap(["#ffffff", "#c8c8c8", "#f47230", "#1b64be"])   # boş, kaçırılan, yanlış, doğru


def _pool_max(m, k):
    if k <= 1:
        return m
    n = (m.shape[0] // k) * k
    return m[:n, :n].reshape(n // k, k, n // k, k).max(axis=(1, 3))


def _densest_diag(g, w):
    n = len(g)
    if n <= w:
        return 0
    starts = list(range(0, n - w + 1, 8)) + [n - w]
    return max(starts, key=lambda i: int((g[i:i + w, i:i + w] > 0).sum()))


def _mb_ticks(ax, n, k, offset=0):
    span = n * 0.25
    step = 50 if span > 150 else 20 if span > 60 else 10 if span > 25 else 5
    first = np.ceil(offset * 0.25 / step) * step
    t = np.arange(first, offset * 0.25 + span + 1e-9, step)
    pos = (t / 0.25 - offset) / k
    ax.set_xticks(pos); ax.set_xticklabels([f"{x:.0f}" for x in t], fontsize=8)
    ax.set_yticks(pos); ax.set_yticklabels([f"{x:.0f}" for x in t], fontsize=8)


def _heat_row(c, panels, n, k, offset, title, fname, cmap=BLUE, vmax=1, legend=None):
    fig, axs = plt.subplots(1, len(panels), figsize=(4.3 * len(panels), 4.9), constrained_layout=True)
    for ax, (lab, (m, sub)) in zip(axs, panels.items()):
        im = ax.imshow(_pool_max(m, k), cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_title(lab + (f"\n{sub}" if sub else "\n "), fontsize=10)
        _mb_ticks(ax, n, k, offset)
        ax.set_xlabel("Mb", fontsize=8)
        for s in ax.spines.values():
            s.set_visible(True); s.set_color("#cccccc")
    axs[0].set_ylabel("Mb", fontsize=8)
    if legend is None:
        cb = fig.colorbar(im, ax=axs, fraction=0.012, pad=0.01)
        cb.set_ticks([0, 1]); cb.set_ticklabels(["düşük", "yüksek"]); cb.ax.tick_params(labelsize=8)
        cb.outline.set_visible(False)
    else:
        from matplotlib.patches import Patch
        fig.legend(handles=[Patch(color=col, label=lab) for lab, col in legend], loc="upper center",
                   bbox_to_anchor=(0.5, 0.0), ncol=len(legend), frameon=False, fontsize=9)
    fig.suptitle(title, fontsize=12, color=INK)
    _save(fig, fname)


# ---------- metrik tablosu (arkadaşların koduyla, kromozom bazında) ----------
per = None
kc = WORK_DIR / "hicgan_metrikleri_ortak" / "kromozom.csv"
if kc.is_file():
    allc = pd.read_csv(kc)
    parts = []
    for lab, f in PLOT_MODELS.items():
        base = Path(f).parts[0]
        parts.append(allc[allc["koşu"].str.contains(base, regex=False)].assign(model=lab))
    if REF_LABEL:
        parts.append(allc[allc["koşu"] == REF_LABEL].assign(model=REF_LABEL))
    per = pd.concat(parts)
    per = per[per["chrom"].isin(TEST)]
    if per.empty:
        per = None


def _sub(lab, c):
    if per is None:
        return ""
    r = per[(per["model"] == lab) & (per["chrom"] == c)]
    return "" if r.empty else f"Composite {r['Composite_Score_100'].iloc[0]:.1f} · AUPRC {r['AUPRC_GTpos'].iloc[0]:.3f}"


# ---------- 1) ve 2) ısı haritaları, 1b) ve 2b) ilk N görünümü ----------
TOPN_LEGEND = [("doğru (hedefte de var)", "#1b64be"), ("yanlış (hedefte yok)", "#f47230"), ("kaçırılan (hedefte var)", "#c8c8c8")]


def _topn_row(c, g, preds, n, k, offset, title, fname):
    panels = {"Hedef (RNAInter)": (np.where(g > 0, 3, 0).astype(np.int8), f"{int((np.triu(g) > 0).sum())} etkileşimli hücre")}
    for lab, p in preds.items():
        code, tp, n_pos = _topn_codes(g, p)
        panels[lab] = (code, f"ilk {n_pos} hücrenin %{100 * tp / max(n_pos, 1):.0f}'i doğru")
    _heat_row(c, panels, n, k, offset, title, fname, cmap=TOPN_CMAP, vmax=3, legend=TOPN_LEGEND)


for c in (HEAT_CHROMS or TEST):
    gt = load_target(c, CFG)
    n = len(gt)
    preds = {lab: np.load(WORK_DIR / f / f"pred_{c}_full.npy").astype(np.float32) for lab, f in PLOT_MODELS.items()}
    k = int(np.ceil(n / MAX_PIX))
    frac = _pos_frac(gt)
    panels = {"Hedef (RNAInter)": (_scale_gt(gt), f"{int((np.triu(gt) > 0).sum()):,} etkileşimli hücre".replace(",", "."))}
    panels.update({lab: (_scale_pred(p, frac), _sub(lab, c)) for lab, p in preds.items()})
    blk = f", ekranda {k}×{k} blok en büyüğü" if k > 1 else ""
    _heat_row(c, panels, n, k, 0, f"{c}: tam kromozom ({n} bin × 250 kb){blk}\n"
              f"tahminlerde yalnız en yüksek %{100 * frac:.1f} hücre renkli (hedefteki etkileşim oranı kadar)", f"1_{c}_tam")
    _topn_row(c, gt, preds, n, k, 0, f"{c}: modelin en yüksek N hücresi, N = hedefteki etkileşim sayısı{blk}", f"1b_{c}_ilkN")

    i = _densest_diag(gt, ZOOM)
    w = min(ZOOM, n)
    sl = slice(i, i + w)
    g_w = gt[sl, sl]
    frac_w = _pos_frac(g_w)
    panels = {"Hedef (RNAInter)": (_scale_gt(g_w), f"{int((np.triu(g_w) > 0).sum())} etkileşimli hücre")}
    panels.update({lab: (_scale_pred(p[sl, sl], frac_w), "") for lab, p in preds.items()})
    _heat_row(c, panels, w, 1, i, f"{c}: hedefin en yoğun bölgesi, {i * 0.25:.0f}–{(i + w) * 0.25:.0f} Mb ({w}×{w} bin)\n"
              f"tahminlerde yalnız en yüksek %{100 * frac_w:.1f} hücre renkli", f"2_{c}_yakin")
    _topn_row(c, g_w, {lab: p[sl, sl] for lab, p in preds.items()}, w, 1, i,
              f"{c}: aynı bölgede modelin en yüksek N hücresi (N = bölgedeki etkileşim sayısı)", f"2b_{c}_yakin_ilkN")

# ---------- 3) kromozom başına Composite ----------
if per is not None:
    fig, ax = plt.subplots(figsize=(11, 4.2))
    x = np.arange(len(TEST)); bw = 0.8 / len(PLOT_MODELS)
    for k_, lab in enumerate(PLOT_MODELS):
        v = per[per["model"] == lab].set_index("chrom").reindex(TEST)["Composite_Score_100"]
        ax.bar(x + (k_ - (len(PLOT_MODELS) - 1) / 2) * bw, v, bw * 0.92, color=COLOR[lab],
               label=f"{lab} (ort. {v.mean():.1f})")
    if REF_LABEL and (per["model"] == REF_LABEL).any():
        v = per[per["model"] == REF_LABEL].set_index("chrom").reindex(TEST)["Composite_Score_100"]
        ax.scatter(x, v, marker="_", s=900, lw=2, color=REF_COLOR, zorder=3, label=f"{REF_LABEL} (ort. {v.mean():.1f})")
    ax.set_xticks(x); ax.set_xticklabels(TEST)
    ax.set_ylabel("Composite_Score_100")
    lo = np.floor(per["Composite_Score_100"].min() / 10) * 10 - 10
    ax.set_ylim(max(0, lo), None)
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.set_title("Test kromozomlarında Composite (arkadaşların değerlendirme kodu)", loc="left")
    _save(fig, "3_composite_kromozom")

# ---------- 4) alt metrikler ----------
if per is not None:
    METRICS = [("AUPRC_GTpos", "AUPRC"), ("AUROC_GTpos", "AUROC"), ("Pearson_AUC", "Pearson AUC\n(uzaklığa göre)"),
               ("Spearman_AUC", "Spearman AUC\n(uzaklığa göre)"), ("Spearman_GTpos_log1p", "Spearman\n(yalnız pozitifler)"),
               ("Marginal1D_Pearson_log1p", "Satır toplamı\nPearson"), ("SSIM_log1p", "SSIM"), ("TAD_Pearson", "TAD Pearson")]
    mean = per.groupby("model")[[m for m, _ in METRICS]].mean()
    fig, ax = plt.subplots(figsize=(12, 4.4))
    x = np.arange(len(METRICS)); bw = 0.8 / len(PLOT_MODELS)
    for k_, lab in enumerate(PLOT_MODELS):
        ax.bar(x + (k_ - (len(PLOT_MODELS) - 1) / 2) * bw, [mean.loc[lab, m] for m, _ in METRICS], bw * 0.92,
               color=COLOR[lab], label=lab)
    if REF_LABEL and REF_LABEL in mean.index:
        ax.scatter(x, [mean.loc[REF_LABEL, m] for m, _ in METRICS], marker="_", s=900, lw=2, color=REF_COLOR,
                   zorder=3, label=REF_LABEL)
    ax.set_xticks(x); ax.set_xticklabels([t for _, t in METRICS], fontsize=9)
    ax.set_ylim(0, 1); ax.set_ylabel("değer (7 test kromozomu ortalaması)")
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    ax.set_title("Alt metrikler (arkadaşların değerlendirme kodu)", loc="left", pad=28)
    _save(fig, "4_alt_metrikler")

# ---------- 5) ve 6) PR eğrileri, uzaklığa göre AUPRC (bizim ölçüm, üst üçgen) ----------
BANDS = [(0, 1), (1, 4), (4, 16), (16, 64), (64, 256), (256, 10 ** 6)]     # bin; 1 bin = 250 kb
ys, ss, ds = [], {lab: [] for lab in PLOT_MODELS}, []
for c in TEST:
    gt = load_target(c, CFG)
    iu = np.triu_indices(len(gt))
    ys.append(gt[iu] > 0); ds.append(iu[1] - iu[0])
    for lab, f in PLOT_MODELS.items():
        ss[lab].append(np.load(WORK_DIR / f / f"pred_{c}_full.npy").astype(np.float32)[iu])
y, d = np.concatenate(ys), np.concatenate(ds)
s = {lab: np.concatenate(v) for lab, v in ss.items()}

fig, ax = plt.subplots(figsize=(6.2, 5))
for lab in PLOT_MODELS:
    pr, rc, _ = precision_recall_curve(y, s[lab])
    ax.plot(rc, pr, lw=2, color=COLOR[lab], label=f"{lab}  AP {average_precision_score(y, s[lab]):.3f}")
ax.axhline(y.mean(), ls=":", lw=1.2, color=REF_COLOR, label=f"şans (pozitif oranı {y.mean():.3f})")
ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.grid(color=GRID); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8.5, loc="upper right")
ax.set_title("PR eğrileri, 7 test kromozomu birlikte (üst üçgen)", loc="left")
_save(fig, "5_pr_egrileri")

rows = []
for a, b in BANDS:
    m = (d >= a) & (d < b)
    if m.sum() == 0 or y[m].sum() == 0:
        continue
    name = "aynı bin" if (a, b) == (0, 1) else f"{a * 0.25:g}–{b * 0.25:g} Mb" if b < 10 ** 6 else f"≥ {a * 0.25:g} Mb"
    r = dict(bant=name, şans=float(y[m].mean()))
    for lab in PLOT_MODELS:
        r[lab] = average_precision_score(y[m], s[lab][m])
    rows.append(r)
band = pd.DataFrame(rows).set_index("bant")
fig, ax = plt.subplots(figsize=(9, 4.2))
xb = np.arange(len(band))
for lab in PLOT_MODELS:
    ax.plot(xb, band[lab], "o-", lw=2, ms=7, color=COLOR[lab], label=lab)
ax.plot(xb, band["şans"], "o:", lw=1.2, ms=5, color=REF_COLOR, label="şans (pozitif oranı)")
ax.set_xticks(xb); ax.set_xticklabels(band.index, fontsize=9)
ax.set_xlabel("iki bin arasındaki genomik uzaklık"); ax.set_ylabel("AUPRC")
ax.set_ylim(0, 1); ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=9)
ax.set_title("Uzaklığa göre AUPRC (7 test kromozomu, üst üçgen)", loc="left")
_save(fig, "6_uzakliga_gore_auprc")
display(band.round(4))

print("Kaydedildi:", OUT)
