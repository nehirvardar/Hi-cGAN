# ===================== Ensemble ağırlığını VAL'de seç, testte bir kez ölç — TEK BAŞINA ÇALIŞAN HÜCRE =====================
# YER: rna_afm_pair.ipynb'de "Arkadaşların değerlendirme koduyla ölçüm" hücresinden ÖNCE. Başka hücreye ihtiyaç duymaz.
# UYARI: bu hücre rna_afm_pair'in AYARLAR'ını (varsayılan RUN_TAG / SEED / LAMBDA_ADV), CFG'yi, modeli ve RUN_DIR'i
#        YENİDEN TANIMLAR. Notebook'ta eğitim hücrelerinin ÜSTÜNE koyma; koyarsan sonraki eğitim varsayılan ayarlarla
#        yanlış klasöre yazar. Ayrı bir oturumda ya da notebook'un en sonunda çalıştır.
# ÖNCE: SPADE notebook'unda spade_val_tahmin_hucresi.py çalışmış olmalı (valpred_chr8/10/14.npy).
# Ne yapar:
#   1) İki AFM koşusunun (seed 42, seed 7) best_G ağırlıklarıyla val kromozomlarına (chr8, chr10, chr14) tahmin üretir.
#   2) Üyeler önceki ensemble ile aynı ve sabit: AFM = iki seed ortalaması, SPADE = çapraz koşu.
#      Yalnız AFM ağırlığı w seçilir (0, 0.1, ..., 1; SPADE = 1 − w). Ölçüt: val'de arkadaşların Composite_Score_100'ü
#      (test ölçümüyle aynı ayar: ham sayım, 64 bin bant). Test kromozomlarına seçim sırasında hiç bakılmaz.
#   3) Seçilen w ile test ensemble'ı rna_ensemble_pruned6_kmer7_valsec_out/ klasörüne yazılır.
#      Sonra metrik hücresi bunu ayrı bir "ENSEMBLE ... valsec" satırı olarak ölçer.
# Eğitim yok. GPU yalnız AFM val tahmini için (T4 yeter).

# ===== AYARLAR =====
RUN_TAG = "pruned6_kmer7_afm_v2"           # v1: OT açık, saf AFM denemesi (bozuldu)
SEED = 42

FEATURES = ["gencode_protein_coding_count", "rna_seq_sum_log1p_tpm_rep1", "refseq_mean_gene_transcript_length_nt",
            "rmsk_pc_exonic_bp", "mirna_mature_count", "mirna_expr_sum_log1p_cpm"]   # pruned_core_6
PAIR_FEATURES = ["kmer7_revcomp_cosine"]

# Üretici = pair_mlp (rna_pair_transformer.ipynb ile aynı boyutlar; ağırlıklar oradan yüklenebilsin)
D_MODEL, PAIR_DIM, PAIR_HIDDEN, DROPOUT = 128, 64, 128, 0.1
INIT_RUN = "rna_pairtf_human_250_pruned6_kmer7_v1_out/pair_mlp"   # WORK_DIR altında; yoksa BCE ön eğitimi yapılır
PRETRAIN_EPOCHS = 200

# Ayırt edici
WIN, D_WINDOWS = 64, 16            # her adımda kromozomdan kesilen pencere sayısı
D_CHANNELS = (32, 64, 128, 128)

# AFM eğitimi
EPOCHS, VAL_EVERY, PATIENCE, MIN_EPOCHS = 300, 10, 10, 50
LR_G, LR_D, BETAS, WEIGHT_DECAY = 5e-5, 1e-4, (0.0, 0.9), 0.01
POS_WEIGHT = 16.0
LAMBDA_BCE = 1.0                   # 0 = saf AFM (makaledeki gibi); >0 = BCE korunur
LAMBDA_ADV = 0.1
LAMBDA_GP, GP_EPS, GP_FRAC, LAMBDA_CP = 0.25, 0.01, 0.25, 0.01
LAMBDA_OT_START, LAMBDA_OT_END = 0.0, 0.0     # KAPALI. D yalnız 16 pencere görürken OT bütün hücreleri gürültüye çekiyordu
                                               # (saf AFM denemesinde val AUPRC 0.41 -> 0.01). Makalede 0.2 -> 0.01.
GRAD_NORM, GN_BETA = True, 0.9
EMA_DECAY = 0.99
Z_SAMPLES = 1
ROW_CHUNK = 256


import os, io, re, json, math, time, zipfile, random, copy
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from scipy import sparse
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score

try:
    from google.colab import drive
except ImportError:
    drive = None
WORK_DIR = Path("/content/drive/MyDrive/cs_bitirme") if drive is not None else Path.cwd()
if drive is None and (WORK_DIR / "models").is_dir():
    WORK_DIR /= "models"

CFG = dict(
    DATASET="human_250",
    DATA_ZIP=str(WORK_DIR / "rna_data_250kb.zip"),
    DATA_DIR="/content/rna_data_human_250" if drive is not None else str(WORK_DIR / "rna_data_human_250"),
    WINDOW=WIN,
    TRAIN_CHROMS=["chr2", "chr4", "chr6", "chr12", "chr13", "chr15", "chr16", "chr18", "chr19", "chr20", "chr21", "chr22", "chrX"],
    VAL_CHROMS=["chr8", "chr10", "chr14"],
    TEST_CHROMS=["chr1", "chr3", "chr5", "chr7", "chr9", "chr11", "chr17"],
    FEATURES=FEATURES, PAIR_FEATURES=PAIR_FEATURES, MODEL="afm_pair_mlp", SEED=SEED, RUN_TAG=RUN_TAG,
    D_MODEL=D_MODEL, PAIR_DIM=PAIR_DIM, PAIR_HIDDEN=PAIR_HIDDEN, DROPOUT=DROPOUT, INIT_RUN=INIT_RUN,
    D_WINDOWS=D_WINDOWS, D_CHANNELS=list(D_CHANNELS), LR_G=LR_G, LR_D=LR_D, POS_WEIGHT=POS_WEIGHT, LAMBDA_BCE=LAMBDA_BCE,
    LAMBDA_ADV=LAMBDA_ADV, LAMBDA_GP=LAMBDA_GP, LAMBDA_CP=LAMBDA_CP, LAMBDA_OT=[LAMBDA_OT_START, LAMBDA_OT_END],
    GRAD_NORM=GRAD_NORM, EMA_DECAY=EMA_DECAY, EPOCHS=EPOCHS, PATIENCE=PATIENCE, MIN_EPOCHS=MIN_EPOCHS,
)
OUT_ROOT = WORK_DIR / f"rna_afmpair_human_250_{RUN_TAG}_out"
RUN_DIR = OUT_ROOT / "afm"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
USE_BF16 = DEV == "cuda" and torch.cuda.is_bf16_supported()
print("cihaz:", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "", "| bf16:", USE_BF16, "| çıktı:", RUN_DIR)


def prepare_data(cfg):
    if drive is not None:
        drive.mount("/content/drive")
    folder = Path(cfg["DATA_DIR"])
    need = [folder / "bin_features.tsv.gz"] + [folder / "targets" / f"{c}.npz"
            for s in ("TRAIN_CHROMS", "VAL_CHROMS", "TEST_CHROMS") for c in cfg[s]]
    if not all(p.is_file() for p in need):
        with zipfile.ZipFile(cfg["DATA_ZIP"]) as z:
            z.extractall(folder)
    missing = [str(p) for p in need if not p.is_file()]
    if missing:
        raise FileNotFoundError(missing)


def normalize_target(raw, scale=10.0, pct=99.0):
    # R3GAN / SPADE ile aynı: log1p(scale·x) / (sıfır olmayanların pct. persentili), [0, 1]
    m = np.maximum(np.nan_to_num(np.asarray(raw, np.float32), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    m = np.log1p(m * float(scale)).astype(np.float32)
    nz = m[m > 0]
    if nz.size:
        hi = float(np.percentile(nz, pct)) if nz.size > 10 else float(nz.max())
        if hi <= 0:
            hi = float(nz.max())
        m = np.clip(m / hi, 0.0, 1.0)
    return m


def load_target(chrom, cfg=None):
    cfg = cfg or CFG
    return normalize_target(sparse.load_npz(os.path.join(cfg["DATA_DIR"], "targets", f"{chrom}.npz")).toarray())


ACTIVE_COLS = {"rmsk_lcr_pc_exonic_fraction", "gencode_protein_coding_count", "rmsk_pc_exonic_bp",
               "gencode_transcripts_with_cds", "gencode_lncRNA_count", "mirna_mature_count", "pc_genes_with_3utr"}
EXONIC_FLAG_COL = "rmsk_lcr_pc_exonic_fraction"


def load_bin_features(cfg=None):
    # R3GAN / SPADE ile aynı ölçek: log1p(v / (p99/5)) / log1p(5), p99 tüm genomdaki sıfır olmayanlardan; aktif bin maskesi
    cfg = cfg or CFG
    names = list(cfg["FEATURES"])
    df = pd.read_csv(os.path.join(cfg["DATA_DIR"], "bin_features.tsv.gz"), sep="\t", dtype={"chrom": str})
    has_exon = df[EXONIC_FLAG_COL].notna().to_numpy() if EXONIC_FLAG_COL in df.columns else np.zeros(len(df), bool)
    vals = np.maximum(np.nan_to_num(df[names].to_numpy(np.float32), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    p99 = np.ones(len(names), np.float32)
    for k in range(len(names)):
        nz = vals[vals[:, k] > 0, k]
        if nz.size:
            p99[k] = max(float(np.percentile(nz, 99.0)), 1e-8)
    scaled = np.clip(np.log1p(vals / (p99[None, :] / 5.0)) / np.log1p(5.0), 0.0, 1.0).astype(np.float32)
    act_idx = [i for i, n in enumerate(names) if n in ACTIVE_COLS]
    active = has_exon | (scaled[:, act_idx] > 0).any(axis=1)
    out = {}
    chrom_col, idx_col = df["chrom"].to_numpy(), df["matrix_bin_index"].to_numpy()
    for c in pd.unique(chrom_col):
        sel = chrom_col == c
        n = int(idx_col[sel].max()) + 1
        feat = np.zeros((n, len(names)), np.float32); act = np.zeros(n, np.float32)
        feat[idx_col[sel]] = scaled[sel]; act[idx_col[sel]] = active[sel]
        out["chr" + str(c).replace("chr", "")] = (feat, act)
    return out


_PAIR_ZIP_NAME = "pair_features_2d_250kb.zip"
PAIR_ZIP = next((p for p in [WORK_DIR / _PAIR_ZIP_NAME, WORK_DIR / "r3gan_drive_paylasim" / _PAIR_ZIP_NAME] if p.is_file()),
                WORK_DIR / _PAIR_ZIP_NAME)
_PAIR_MATS, _PAIR_SCALE = {}, {}


def _pair_dir(cfg):
    out = Path(cfg["DATA_DIR"]).parent / "pair_2d_250kb"
    if not all((out / n / "chr1.npy").is_file() for n in cfg.get("PAIR_FEATURES", [])):
        if not Path(PAIR_ZIP).is_file():
            raise FileNotFoundError(f"Çift feature zip'i yok: {PAIR_ZIP}")
        with zipfile.ZipFile(PAIR_ZIP) as z:
            z.extractall(out)
    return out


def _pair_scale(name, folder):
    if name not in _PAIR_SCALE:
        vals = [np.load(p, mmap_mode="r") for p in sorted((folder / name).glob("chr*.npy"))]
        nz = np.concatenate([np.asarray(v[np.asarray(v) > 0], np.float32) for v in vals])
        _PAIR_SCALE[name] = float(np.log1p(np.percentile(nz, 99.0))) if nz.size else 1.0
    return _PAIR_SCALE[name]


def load_pair_matrix(name, chrom, n_bins, cfg):
    # R3GAN / SPADE ile aynı ölçek: log1p(x) / log1p(p99), [0, 1]
    key = (name, chrom)
    if key not in _PAIR_MATS:
        folder = _pair_dir(cfg)
        m = np.nan_to_num(np.load(folder / name / f"{chrom}.npy").astype(np.float32))
        if m.shape != (n_bins, n_bins):
            raise ValueError(f"{name} {chrom}: {m.shape}, hedef {n_bins} bin")
        _PAIR_MATS[key] = np.clip(np.log1p(np.maximum(m, 0.0)) / _pair_scale(name, folder), 0.0, 1.0).astype(np.float16)
    return _PAIR_MATS[key]


prepare_data(CFG)
BINF = load_bin_features(CFG)
ALL = CFG["TRAIN_CHROMS"] + CFG["VAL_CHROMS"] + CFG["TEST_CHROMS"]
MAX_N = max(BINF[c][0].shape[0] for c in ALL)
DATA = {}
for c in ALL:
    feat, act = BINF[c]
    tgt = load_target(c, CFG)
    n = tgt.shape[0]
    assert feat.shape[0] == n, (c, feat.shape, n)
    x = torch.tensor(np.concatenate([feat, act[:, None]], 1), device=DEV)                     # (N, F+1)
    idx = np.arange(n)
    dist = np.log1p(np.abs(idx[:, None] - idx[None, :])) / np.log1p(MAX_N)
    pf = [load_pair_matrix(p, c, n, CFG).astype(np.float32) for p in PAIR_FEATURES] + [dist.astype(np.float32)]
    DATA[c] = dict(x=x, pf=torch.tensor(np.stack(pf, -1), device=DEV), y=torch.tensor(tgt, device=DEV), n=n)
N_IN, N_PF = len(FEATURES) + 1, len(PAIR_FEATURES) + 1
print(f"{len(FEATURES)} feature + aktif bayrağı | çift kanal {PAIR_FEATURES} + uzaklık | en büyük kromozom {MAX_N} bin")


class PairHead(nn.Module):
    # simetrik birleşim [h_i + h_j, h_i * h_j, |h_i - h_j|, çift feature'lar, gürültü] -> MLP -> logit; yalnız i <= j hesaplanır
    def __init__(s, d, pd_, hid, n_in_pf, p):
        super().__init__()
        s.proj = nn.Linear(d, pd_)
        s.mlp = nn.Sequential(nn.Linear(3 * pd_ + n_in_pf, hid), nn.GELU(), nn.Dropout(p),
                              nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, 1))

    def forward(s, h, pf, chunk=ROW_CHUNK):
        z = s.proj(h)
        n = z.shape[0]
        out = z.new_zeros(n, n)
        for r in range(0, n, chunk):
            zi, zj = z[r:r + chunk, None, :], z[None, r:, :]
            feats = torch.cat([(zi + zj).expand(-1, n - r, -1), zi * zj, (zi - zj).abs(),
                               pf[r:r + chunk, r:].to(z.dtype)], -1)
            out[r:r + chunk, r:] = s.mlp(feats).squeeze(-1)
        return torch.triu(out) + torch.triu(out, 1).T


class PairMLPGenerator(nn.Module):
    # rna_pair_transformer.ipynb'deki pair_mlp ile aynı parametre adları (ağırlık yüklenebilsin); çift başına +1 gürültü kanalı
    def __init__(s):
        super().__init__()
        s.inp = nn.Sequential(nn.Linear(N_IN, D_MODEL), nn.GELU(), nn.Linear(D_MODEL, D_MODEL))
        s.layers = nn.ModuleList([nn.Sequential(nn.LayerNorm(D_MODEL), nn.Linear(D_MODEL, 2 * D_MODEL), nn.GELU(),
                                                nn.Dropout(DROPOUT), nn.Linear(2 * D_MODEL, D_MODEL)) for _ in range(2)])
        s.norm = nn.LayerNorm(D_MODEL)
        s.head = PairHead(D_MODEL, PAIR_DIM, PAIR_HIDDEN, N_PF + 1, DROPOUT)

    def forward(s, x, pf, z):                       # z: (N, N) simetrik gürültü -> (N, N) logit
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=USE_BF16):
            h = s.inp(x)
            for layer in s.layers:
                h = h + layer(h)
            out = s.head(s.norm(h), torch.cat([pf, z[..., None]], -1))
        return out.float()


def load_pair_mlp_weights(gen, path):
    # pair_mlp ağırlıkları; gürültü kanalı için çift başının ilk katmanına sıfır sütun eklenir (başlangıçta gürültü etkisiz)
    sd = torch.load(path, map_location=DEV)
    own = gen.state_dict()
    for k, v in sd.items():
        if k == "head.mlp.0.weight":
            w = torch.zeros_like(own[k]); w[:, :v.shape[1]] = v; own[k] = w
        elif k in own and own[k].shape == v.shape:
            own[k] = v
        else:
            raise ValueError(f"Uyuşmayan ağırlık: {k} {tuple(v.shape)} / {tuple(own[k].shape) if k in own else '-'}")
    gen.load_state_dict(own)


def sym_noise(n, gen=None):
    a = torch.randn(n, n, device=DEV, generator=gen)
    return (a + a.T) / math.sqrt(2.0)


class Discriminator(nn.Module):
    # 64x64 pencere + koşul kanalları -> skor; normalizasyonsuz ResNet benzeri (R3GAN çizgisi), kaynak gürültüyü görmez
    def __init__(s, in_ch, chans=D_CHANNELS):
        super().__init__()
        layers, c = [], in_ch
        for k, o in enumerate(chans):
            layers += [nn.Conv2d(c, o, 3, stride=2, padding=1), nn.LeakyReLU(0.2), nn.Conv2d(o, o, 3, padding=1), nn.LeakyReLU(0.2)]
            c = o
        s.net = nn.Sequential(*layers)
        s.out = nn.Linear(c * (WIN // 2 ** len(chans)) ** 2, 1)

    def forward(s, x, cond):
        return s.out(s.net(torch.cat([x, cond], 1)).flatten(1)).squeeze(-1)


ARW = torch.arange(WIN, device=DEV)
N_COND = len(FEATURES) + len(PAIR_FEATURES) + 1          # sqrt(x_i·x_j) haritaları + kmer7 + uzaklık


def window_batch(c, pos):
    # pos: (K, 2) pencere köşeleri -> (koşul (K, C, W, W), satır/sütun indeksleri)
    d = DATA[c]
    ii = pos[:, 0, None] + ARW[None]; jj = pos[:, 1, None] + ARW[None]
    feat = d["x"][:, :-1]; act = d["x"][:, -1]
    fi, fj = feat[ii], feat[jj]                                            # (K, W, F)
    gate = act[ii][:, :, None] * act[jj][:, None, :]
    cond = torch.sqrt(fi[:, :, None, :] * fj[:, None, :, :] + 1e-12) * gate[..., None]
    pfw = d["pf"][ii[:, :, None], jj[:, None, :]]                          # (K, W, W, P)
    return torch.cat([cond, pfw], -1).permute(0, 3, 1, 2).contiguous(), ii, jj


def sample_positions(n, k, gen):
    s = torch.arange(0, max(1, n - WIN + 1), 8, device=DEV)
    if n > WIN and s[-1] != n - WIN:
        s = torch.cat([s, torch.tensor([n - WIN], device=DEV)])
    a = s[torch.randint(len(s), (k,), device=DEV, generator=gen)]
    b = s[torch.randint(len(s), (k,), device=DEV, generator=gen)]
    return torch.stack([torch.minimum(a, b), torch.maximum(a, b)], 1)


N_IN, N_PF = len(FEATURES) + 1, len(PAIR_FEATURES) + 1
G = PairMLPGenerator().to(DEV)
D = Discriminator(1 + N_COND).to(DEV)
print(f"G {sum(p.numel() for p in G.parameters()) / 1e6:.3f}M | D {sum(p.numel() for p in D.parameters()) / 1e6:.3f}M parametre")


@torch.no_grad()
def predict(m, c):
    m.eval()
    d = DATA[c]
    g = torch.Generator(device=DEV).manual_seed(0)
    p = sum(torch.sigmoid(m(d["x"], d["pf"], sym_noise(d["n"], g))) for _ in range(Z_SAMPLES)).float() / Z_SAMPLES
    p = 0.5 * (p + p.T)
    return p.cpu().numpy()


def mcc_at(p, y, thr):
    pr = p >= thr
    tp, fp = np.sum(pr & y), np.sum(pr & ~y); fn, tn = np.sum(~pr & y), np.sum(~pr & ~y)
    den = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    return (tp * tn - fp * fn) / den if den > 0 else 0.0


def top5_pearson(pred, gt, W=64, stride=8):
    n = len(gt); s = list(range(0, max(1, n - W + 1), stride)) + ([n - W] if n > W else [])
    cs = np.pad(gt, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    win = sorted(((cs[i+W, j+W] - cs[i, j+W] - cs[i+W, j] + cs[i, j], i, j) for i in s for j in s if j >= i), reverse=True)
    r = []
    for _, i, j in win[:5]:
        a, b = pred[i:i+W, j:j+W].ravel(), gt[i:i+W, j:j+W].ravel()
        if a.std() > 0 and b.std() > 0:
            r.append(pearsonr(a, b)[0])
    return float(np.mean(r)) if r else float("nan")


def chrom_metrics(c, pred, thr=None):
    gt = DATA[c]["y"].cpu().numpy(); iu = np.triu_indices(len(gt))
    p, t = pred[iu], gt[iu]; y = t > 0
    m = dict(chrom=c, auprc=average_precision_score(y, p), pos_rate=float(y.mean()))
    m["pos_pearson"] = pearsonr(p[y], t[y])[0]; m["pos_spearman"] = spearmanr(p[y], t[y])[0]
    n = int(y.sum()); m["p_at_n"] = float(y[np.argsort(-p)[:n]].mean())
    m["mse"] = float(np.mean((p - t) ** 2)); m["top5_pearson"] = top5_pearson(pred, gt)
    if thr is not None:
        m["mcc"] = mcc_at(p, y, thr)
    return m


def pick_threshold(preds):
    p = np.concatenate([preds[c][np.triu_indices(len(preds[c]))] for c in preds])
    y = np.concatenate([DATA[c]["y"].cpu().numpy()[np.triu_indices(DATA[c]["n"])] > 0 for c in preds])
    cands = np.unique(np.quantile(p, np.linspace(0.5, 0.9999, 200)))
    return float(cands[int(np.argmax([mcc_at(p, y, t) for t in cands]))])


# ----------------------------- arkadaşların değerlendirme kodu (metrik hücresinden, aynı) -----------------------------
import importlib, shutil, sys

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




# ----------------------------- ensemble: val'de seçim -----------------------------
AFM_RUNS = ["rna_afmpair_human_250_pruned6_kmer7_afm_v1_out/afm",          # seed 42 (BCE + adversarial)
            "rna_afmpair_human_250_pruned6_kmer7_afm_v2_seed7_out/afm"]    # seed 7
SPADE_RUN = "rna_spade_v1_pruned6_kmer7_cross_out/spade_gan"
W_GRID = [round(0.1 * k, 1) for k in range(11)]                            # AFM ağırlığı; SPADE = 1 − w
ENS_DIR = WORK_DIR / "rna_ensemble_pruned6_kmer7_valsec_out"
VAL, TEST = list(CFG["VAL_CHROMS"]), list(CFG["TEST_CHROMS"])

# 1) AFM val tahminleri (varsa yeniden üretilmez)
for r in AFM_RUNS:
    f = WORK_DIR / r
    if all((f / f"valpred_{c}.npy").is_file() for c in VAL):
        continue
    G.load_state_dict(torch.load(f / "best_G.pt", map_location=DEV))
    for c in VAL:
        np.save(f / f"valpred_{c}.npy", predict(G, c).astype(np.float32))
    print("AFM val tahmini:", r)

missing = [f"{r}/valpred_{c}.npy" for r in AFM_RUNS + [SPADE_RUN] for c in VAL if not (WORK_DIR / r / f"valpred_{c}.npy").is_file()]
missing += [f"{r}/pred_{c}_full.npy" for r in AFM_RUNS + [SPADE_RUN] for c in TEST if not (WORK_DIR / r / f"pred_{c}_full.npy").is_file()]
if missing:
    raise FileNotFoundError(f"Eksik dosyalar (SPADE val tahmini için spade_val_tahmin_hucresi.py): {missing[:4]}")


def _member(runs, c, name):
    return np.clip(np.mean([np.nan_to_num(np.load(WORK_DIR / r / name.format(c=c)).astype(np.float32)) for r in runs], 0), 0.0, 1.0)


def _blend(w, a, s):
    p = w * a + (1.0 - w) * s
    return 0.5 * (p + p.T)


# 2) val'de w seçimi
ev = _load_eval(EVAL_SRC)
W = int(CFG["WINDOW"])
sel_rows = []
val_parts = {c: (_member(AFM_RUNS, c, "valpred_{c}.npy"), _member([SPADE_RUN], c, "valpred_{c}.npy"), _raw(c, CFG)) for c in VAL}
for w in W_GRID:
    comp, ap, ssim = [], [], []
    for c, (a, s, g) in val_parts.items():
        r = ev.evaluate_chromosome_pair(g, _to_raw(_blend(w, a, s), g), chrom=c, include_baseline=False, max_distance_bins=W)
        comp.append(r["Composite_Score_100"]); ap.append(r["AUPRC_GTpos"]); ssim.append(r["SSIM_log1p"])
    sel_rows.append(dict(w_AFM=w, val_Composite=np.mean(comp), val_AUPRC=np.mean(ap), val_SSIM=np.mean(ssim)))
    print(f"w_AFM {w:.1f} | val Composite {np.mean(comp):.3f} | val AUPRC {np.mean(ap):.4f}", flush=True)
sel_df = pd.DataFrame(sel_rows).set_index("w_AFM")
W_BEST = float(sel_df["val_Composite"].idxmax())
print(f"\nVal'de seçilen AFM ağırlığı: {W_BEST:.1f} (SPADE {1 - W_BEST:.1f})")
display(sel_df.round(4))

# 3) seçilen w ile test ensemble'ı (tek ölçüm)
ENS_DIR.mkdir(parents=True, exist_ok=True)
(ENS_DIR / "experiment.json").write_text(json.dumps(dict(
    MODEL="ensemble", FEATURES=FEATURES, PAIR_FEATURES=PAIR_FEATURES, SEED=f"42+7, w val {W_BEST:.1f}",
    MEMBERS=dict(AFM=AFM_RUNS, SPADE_cross=[SPADE_RUN]), WEIGHTS=dict(AFM=W_BEST, SPADE_cross=round(1 - W_BEST, 1)),
    SELECTION="w_AFM, val (chr8, chr10, chr14) Composite_Score_100 en yüksek; ızgara 0..1 adım 0.1",
    VAL_TABLE=sel_df.reset_index().to_dict("records")), indent=2))
rows = []
for c in TEST:
    p = _blend(W_BEST, _member(AFM_RUNS, c, "pred_{c}_full.npy"), _member([SPADE_RUN], c, "pred_{c}_full.npy"))
    np.save(ENS_DIR / f"pred_{c}_full.npy", p.astype(np.float32))
    iu = np.triu_indices(len(p))
    rows.append(dict(chrom=c, auprc=average_precision_score(DATA[c]["y"].cpu().numpy()[iu] > 0, p[iu])))
ens_df = pd.DataFrame(rows).set_index("chrom")
ens_df.loc["mean"] = ens_df.mean()
print("Kaydedildi:", ENS_DIR, "| şimdi arkadaşların metrik hücresini çalıştır (satır: ENSEMBLE ... w val).")
display(ens_df.round(4))
