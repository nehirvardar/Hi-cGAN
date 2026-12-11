"""
Standalone PyTorch training and prediction runner for full-chromosome Pair models
(`transformer`, `pair_mlp`, and `afm`) on the `rna-benchmark-4way` data and evaluation contract.

Zero TensorFlow imports: shares `hicgan.lib.featurePack` and `hicgan.lib.utils` directly
and exports predictions in `predict_run/npz_matrices/chr{X}.npz` raw-count CSR format.
"""

import argparse
import copy
import csv
import json
import logging
import math
import os
import pickle
import random
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse

from .lib import featurePack, utils

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:  # pragma: no cover - handled cleanly in --dryRun / non-torch environments
    torch = None
    nn = None
    F = None
    HAS_TORCH = False

log = logging.getLogger(__name__)

PRUNED6_EXCLUDE = (
    "rna_seq_sum_log1p_tpm_rep2",
    "rmsk_lcr_pc_exonic_fraction",
    "lcr_rna_G_rich_pc_exonic_fraction",
    "lcr_rna_C_rich_pc_exonic_fraction",
    "lcr_rna_GA_rich_pc_exonic_fraction",
    "lcr_rna_UC_rich_pc_exonic_fraction",
)


def _require_torch():
    if not HAS_TORCH:
        raise RuntimeError(
            "PyTorch (`torch`) is required for training and prediction. "
            "Install PyTorch or run inside Google Colab."
        )


def resolve_feature_selection(feature_set: str, exclude_features: Optional[str]) -> Tuple[str, List[str]]:
    """Resolve `pruned_core_6` alias into `core_shared` + pruned exclusions while preserving custom exclusions."""
    fset = str(feature_set or "core_shared").strip()
    excl = featurePack.parse_exclude_features(exclude_features)
    if fset.lower() == "pruned_core_6":
        fset = "core_shared"
        for col in PRUNED6_EXCLUDE:
            if col not in excl:
                excl.append(col)
    return fset, excl


def resolve_device(device_pref: str = "auto") -> str:
    _require_torch()
    pref = str(device_pref or "auto").strip().lower()
    if pref == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if pref == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested --device cuda, but CUDA is not available.")
    if pref == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("Requested --device mps, but MPS is not available.")
    return pref


def supports_bf16(device: str) -> bool:
    if not HAS_TORCH or device != "cuda":
        return False
    try:
        return bool(torch.cuda.is_bf16_supported())
    except Exception:
        return False


def _safe_torch_load(path: str, map_location: str):
    _require_torch()
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    if HAS_TORCH:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def _average_precision_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=bool).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == y.size:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order].astype(np.float64)
    tp = np.cumsum(y_sorted)
    ranks = np.arange(1, y_sorted.size + 1, dtype=np.float64)
    prec = tp / ranks
    return float((prec * y_sorted).sum() / n_pos)


def _safe_pearson_np(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size < 2 or np.ptp(x) == 0.0 or np.ptp(y) == 0.0:
        return float("nan")
    xm = x - x.mean()
    ym = y - y.mean()
    den = math.sqrt(float((xm * xm).sum() * (ym * ym).sum()))
    return float((xm * ym).sum() / den) if den > 0.0 else float("nan")


# ---------------------------------------------------------------------------
# PyTorch Models (only defined when torch is available)
# ---------------------------------------------------------------------------
if HAS_TORCH:

    def sincos_pos(n: int, d: int, device) -> "torch.Tensor":
        pos = torch.arange(n, device=device, dtype=torch.float32)[:, None]
        freq = torch.exp(-math.log(10000.0) * torch.arange(0, d, 2, device=device, dtype=torch.float32) / d)
        pe = torch.zeros(n, d, device=device, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * freq)
        pe[:, 1::2] = torch.cos(pos * freq)
        return pe

    class PairBiasLayer(nn.Module):
        """Pre-LN Transformer block; 2D pair features bias attention logits per head."""

        def __init__(self, d_model: int, n_heads: int, dropout: float, n_pf: int):
            super().__init__()
            if d_model % n_heads != 0:
                raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
            self.h = int(n_heads)
            self.dh = d_model // n_heads
            self.n1 = nn.LayerNorm(d_model)
            self.n2 = nn.LayerNorm(d_model)
            self.qkv = nn.Linear(d_model, 3 * d_model)
            self.o = nn.Linear(d_model, d_model)
            self.bias = nn.Linear(n_pf, n_heads)
            self.ff = nn.Sequential(
                nn.Linear(d_model, 4 * d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(4 * d_model, d_model),
            )
            self.drop = nn.Dropout(dropout)
            self.p = float(dropout)

        def forward(self, x: "torch.Tensor", pf: "torch.Tensor") -> "torch.Tensor":
            B, N, d = x.shape
            q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
            # Explicit dtype cast ensures bf16/fp16 autocast compatibility with PyTorch 2.x SDPA
            bias = self.bias(pf.to(q.dtype)).permute(2, 0, 1).unsqueeze(0).to(q.dtype)
            attn = F.scaled_dot_product_attention(
                q, k, v, attn_mask=bias, dropout_p=self.p if self.training else 0.0
            )
            x = x + self.drop(self.o(attn.transpose(1, 2).reshape(B, N, d)))
            return x + self.drop(self.ff(self.n2(x)))

    class PairHead(nn.Module):
        """Symmetric upper-triangle chunked pairwise MLP: [z_i+z_j, z_i*z_j, |z_i-z_j|, pf_ij] -> logit."""

        def __init__(self, d_model: int, pair_dim: int, pair_hidden: int, n_pf_in: int, dropout: float, row_chunk: int = 256):
            super().__init__()
            self.proj = nn.Linear(d_model, pair_dim)
            self.mlp = nn.Sequential(
                nn.Linear(3 * pair_dim + n_pf_in, pair_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(pair_hidden, pair_hidden),
                nn.GELU(),
                nn.Linear(pair_hidden, 1),
            )
            self.row_chunk = int(row_chunk)

        def forward(self, h: "torch.Tensor", pf: "torch.Tensor", chunk: Optional[int] = None) -> "torch.Tensor":
            z = self.proj(h)
            n = z.shape[0]
            step = int(chunk or self.row_chunk)
            out = z.new_zeros(n, n)
            for r in range(0, n, step):
                zi = z[r : r + step, None, :]
                zj = z[None, r:, :]
                feats = torch.cat(
                    [
                        (zi + zj).expand(-1, n - r, -1),
                        zi * zj,
                        (zi - zj).abs(),
                        pf[r : r + step, r:].to(z.dtype),
                    ],
                    dim=-1,
                )
                out[r : r + step, r:] = self.mlp(feats).squeeze(-1)
            return torch.triu(out) + torch.triu(out, 1).T

    class ChromPairModel(nn.Module):
        """Full-chromosome Pair MLP or Pair Transformer, with optional noise channel for AFM."""

        def __init__(
            self,
            n_in: int,
            n_pf: int,
            mode: str = "transformer",
            d_model: int = 128,
            pair_dim: int = 64,
            pair_hidden: int = 128,
            dropout: float = 0.1,
            n_layers: int = 4,
            n_heads: int = 4,
            use_position: bool = True,
            noise_channel: bool = False,
            row_chunk: int = 256,
            use_bf16: bool = False,
            device: str = "cpu",
        ):
            super().__init__()
            self.mode = str(mode)
            self.d_model = int(d_model)
            self.use_position = bool(use_position)
            self.noise_channel = bool(noise_channel)
            self.use_bf16 = bool(use_bf16)
            self.device_type = "cuda" if str(device).startswith("cuda") else "cpu"

            self.inp = nn.Sequential(
                nn.Linear(n_in, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )
            if self.mode == "transformer":
                self.layers = nn.ModuleList(
                    [PairBiasLayer(d_model, n_heads, dropout, n_pf) for _ in range(int(n_layers))]
                )
            elif self.mode == "pair_mlp":
                self.layers = nn.ModuleList(
                    [
                        nn.Sequential(
                            nn.LayerNorm(d_model),
                            nn.Linear(d_model, 2 * d_model),
                            nn.GELU(),
                            nn.Dropout(dropout),
                            nn.Linear(2 * d_model, d_model),
                        )
                        for _ in range(2)
                    ]
                )
            else:
                raise ValueError(f"Unsupported ChromPairModel mode: {mode!r}")

            self.norm = nn.LayerNorm(d_model)
            n_head_pf = n_pf + (1 if self.noise_channel else 0)
            self.head = PairHead(d_model, pair_dim, pair_hidden, n_head_pf, dropout, row_chunk=row_chunk)

        def forward(
            self,
            x: "torch.Tensor",
            pf: "torch.Tensor",
            z: Optional["torch.Tensor"] = None,
        ) -> "torch.Tensor":
            with torch.amp.autocast(device_type=self.device_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                h = self.inp(x)
                if self.mode == "transformer":
                    if self.use_position:
                        h = h + sincos_pos(h.shape[0], self.d_model, h.device).to(h.dtype)
                    h_seq = h[None]
                    for layer in self.layers:
                        h_seq = layer(h_seq, pf)
                    h = self.norm(h_seq[0])
                else:
                    for layer in self.layers:
                        h = h + layer(h)
                    h = self.norm(h)

                if self.noise_channel:
                    if z is None:
                        raise ValueError("Noise tensor `z` is required when noise_channel=True.")
                    pf_head = torch.cat([pf, z[..., None].to(pf.dtype)], dim=-1)
                else:
                    pf_head = pf
                out = self.head(h, pf_head)
            return out.float()

    class PatchDiscriminator(nn.Module):
        """64x64 window CNN discriminator for AFM adversarial training (no normalization layers)."""

        def __init__(self, in_ch: int, win_size: int = 64, chans: Tuple[int, ...] = (32, 64, 128, 128)):
            super().__init__()
            if win_size % (2 ** len(chans)) != 0:
                raise ValueError(f"win_size ({win_size}) must be divisible by {2 ** len(chans)}.")
            layers = []
            c = in_ch
            for o in chans:
                layers += [
                    nn.Conv2d(c, o, 3, stride=2, padding=1),
                    nn.LeakyReLU(0.2),
                    nn.Conv2d(o, o, 3, padding=1),
                    nn.LeakyReLU(0.2),
                ]
                c = o
            self.net = nn.Sequential(*layers)
            feat_hw = win_size // (2 ** len(chans))
            self.out = nn.Linear(c * feat_hw * feat_hw, 1)

        def forward(self, x: "torch.Tensor", cond: "torch.Tensor") -> "torch.Tensor":
            return self.out(self.net(torch.cat([x, cond], dim=1)).flatten(1)).squeeze(-1)

    class AdvGradNorm(torch.autograd.Function):
        """AFM adversarial gradient normalization by EMA of per-sample squared gradient norm."""

        @staticmethod
        def forward(ctx, x, state, gn_beta):
            ctx.state = state
            ctx.gn_beta = float(gn_beta)
            return x.view_as(x)

        @staticmethod
        def backward(ctx, g):
            st = ctx.state
            B, n = g.shape[0], g[0].numel()
            sq = g.detach().pow(2).flatten(1).sum(1).mean()
            st["ema"] = sq if st["ema"] is None else ctx.gn_beta * st["ema"] + (1.0 - ctx.gn_beta) * sq
            return g / (torch.sqrt(st["ema"]) + 1e-20) / (math.sqrt(n) * B), None, None

    def sym_noise(n: int, device: str, gen=None) -> "torch.Tensor":
        a = torch.randn(n, n, device=device, generator=gen)
        return (a + a.T) / math.sqrt(2.0)

    def load_pretrained_into_afm(gen: ChromPairModel, ckpt_path: str, device: str):
        sd = _safe_torch_load(ckpt_path, map_location=device)
        own = gen.state_dict()
        for k, v in sd.items():
            if k == "head.mlp.0.weight" and own[k].shape[1] == v.shape[1] + 1:
                w = torch.zeros_like(own[k])
                w[:, : v.shape[1]] = v
                own[k] = w
            elif k in own and own[k].shape == v.shape:
                own[k] = v
            else:
                raise ValueError(
                    f"Checkpoint mismatch for {k}: checkpoint {tuple(v.shape)} vs model "
                    f"{tuple(own[k].shape) if k in own else 'missing'}"
                )
        gen.load_state_dict(own)


# ---------------------------------------------------------------------------
# Data Loading & Zero-Leakage Normalization
# ---------------------------------------------------------------------------
def _compute_pair_scale_train(fp_dir: str, train_chroms: List[str], chrom_bins: Dict[str, int]) -> float:
    pos_chunks = []
    for ch in train_chroms:
        try:
            mat_sp = featurePack.get_chrom_pair_matrix(fp_dir, ch, pNumBins=chrom_bins.get(ch))
        except Exception:
            continue
        if mat_sp is not None and mat_sp.nnz > 0:
            vals = mat_sp.data[np.isfinite(mat_sp.data) & (mat_sp.data > 0)]
            if vals.size > 0:
                pos_chunks.append(vals.astype(np.float32))
    if not pos_chunks:
        return 1.0
    all_pos = np.concatenate(pos_chunks)
    scale = float(np.log1p(np.percentile(all_pos, 99.0)))
    return scale if (np.isfinite(scale) and scale > 0.0) else 1.0


def _load_target_range_meta(train_dir: str) -> Optional[dict]:
    p = os.path.join(train_dir, "target_value_range.json")
    if os.path.isfile(p):
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return None


def prepare_chromosome_dataset(
    data_dir: str,
    fp_dir: str,
    split_file: str,
    bin_size: int,
    feature_set: str,
    exclude_features: Optional[str],
    use_pair_features: bool,
    include_indicators: bool,
    target_norm: str,
    train_dir: str,
    is_predict_only: bool = False,
) -> dict:
    """Load split chromosomes, zero-leakage target & 2D pair normalization, and 1D/2D inputs."""
    splits = utils.parseSplitFile(split_file)
    eff_fset, eff_excl = resolve_feature_selection(feature_set, exclude_features)
    has_pair = bool(use_pair_features) and featurePack.has_pair_features_source(fp_dir)

    all_chroms: List[str] = []
    for split_key in ("train", "val", "test"):
        for ch in splits.get(split_key, []):
            if ch not in all_chroms:
                all_chroms.append(ch)

    raw_targets: Dict[str, np.ndarray] = {}
    chrom_bins: Dict[str, int] = {}
    for ch in all_chroms:
        mat_sp, _ = utils.getMatrixFromNpz(data_dir, ch, pBinSizeInt=bin_size)
        arr = np.maximum(np.asarray(mat_sp.toarray(), dtype=np.float32), 0.0)
        raw_targets[ch] = arr
        chrom_bins[ch] = int(arr.shape[0])

    # Determine saved normalization parameters if predicting
    meta_range = _load_target_range_meta(train_dir) if is_predict_only else None
    exp_json_path = os.path.join(train_dir, "experiment.json")
    saved_exp = None
    if is_predict_only and os.path.isfile(exp_json_path):
        with open(exp_json_path, "r", encoding="utf-8") as fh:
            saved_exp = json.load(fh)

    global_hi = None
    if target_norm == "p99_log10":
        if meta_range and meta_range.get("hi"):
            global_hi = float(meta_range["hi"])
        else:
            range_path = os.path.join(train_dir, "target_value_range.json") if train_dir else None
            if range_path:
                os.makedirs(train_dir, exist_ok=True)
            cfg_range = utils.computeGlobalP99TargetRange(
                data_dir,
                splits["train"],
                scale_factor=10.0,
                clip_percentile=99.0,
                pSavePath=range_path,
            )
            global_hi = float(cfg_range["hi"])

    pair_scale = None
    if has_pair:
        if saved_exp and saved_exp.get("PAIR_SCALE") is not None:
            pair_scale = float(saved_exp["PAIR_SCALE"])
        else:
            pair_scale = _compute_pair_scale_train(fp_dir, splits["train"], chrom_bins)

    if saved_exp and saved_exp.get("MAX_N") is not None:
        max_n = int(saved_exp["MAX_N"])
    else:
        max_n = max(chrom_bins.values()) if chrom_bins else 1

    chrom_data: Dict[str, dict] = {}
    feature_names: Optional[List[str]] = None
    per_chrom_hi: Dict[str, float] = {}

    for ch in all_chroms:
        n = chrom_bins[ch]
        feat, fnames = featurePack.get_chrom_bin_features(
            fp_dir,
            ch,
            pFeatureSet=eff_fset,
            pNumBins=n,
            pIncludeIndicators=bool(include_indicators),
            pExcludeFeatures=eff_excl,
        )
        feat = np.asarray(feat, dtype=np.float32)
        if feature_names is None:
            feature_names = list(fnames)

        # Active bin indicator channel matching `models` branch
        act = (feat > 0.0).any(axis=1).astype(np.float32)
        x_in = np.concatenate([feat, act[:, None]], axis=1).astype(np.float32)

        idx = np.arange(n, dtype=np.float32)
        dist = (np.log1p(np.abs(idx[:, None] - idx[None, :])) / math.log1p(max(max_n, 1))).astype(np.float32)

        pf_chans: List[np.ndarray] = []
        if has_pair:
            p_sp = featurePack.get_chrom_pair_matrix(fp_dir, ch, pNumBins=n)
            p_arr = np.nan_to_num(np.asarray(p_sp.toarray(), dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            p_norm = np.clip(np.log1p(np.maximum(p_arr, 0.0)) / max(pair_scale, 1e-8), 0.0, 1.0).astype(np.float32)
            pf_chans.append(p_norm)
        pf_chans.append(dist)
        pf = np.stack(pf_chans, axis=-1).astype(np.float32)

        gt_raw = raw_targets[ch]
        if target_norm == "p99_log10":
            y_norm = utils.toP99LogUnitRange(gt_raw, global_hi, scale_factor=10.0).astype(np.float32)
            per_chrom_hi[ch] = float(global_hi)
        elif target_norm == "per_chrom_p99":
            m = np.log1p(np.maximum(gt_raw, 0.0) * 10.0).astype(np.float32)
            nz = m[m > 0]
            hi_c = float(np.percentile(nz, 99.0)) if nz.size > 10 else (float(nz.max()) if nz.size else 1.0)
            hi_c = hi_c if hi_c > 0.0 else 1.0
            y_norm = np.clip(m / hi_c, 0.0, 1.0).astype(np.float32)
            per_chrom_hi[ch] = hi_c
        else:
            y_norm = np.clip(gt_raw, 0.0, 1.0).astype(np.float32)
            per_chrom_hi[ch] = 1.0

        chrom_data[ch] = {
            "x": x_in,
            "feat": feat,
            "act": act,
            "pf": pf,
            "y": y_norm,
            "y_raw": gt_raw,
            "n": n,
        }

    return {
        "splits": splits,
        "all_chroms": all_chroms,
        "chrom_data": chrom_data,
        "feature_names": feature_names or [],
        "eff_feature_set": eff_fset,
        "eff_exclude_features": eff_excl,
        "has_pair_features": has_pair,
        "pair_scale": pair_scale,
        "global_hi": global_hi,
        "per_chrom_hi": per_chrom_hi,
        "max_n": max_n,
    }


def denormalize_prediction(pred_norm: np.ndarray, target_norm: str, hi: Optional[float]) -> np.ndarray:
    p = np.nan_to_num(np.asarray(pred_norm, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0)
    p = 0.5 * (p + p.T)
    if target_norm in ("p99_log10", "per_chrom_p99") and hi is not None:
        raw = utils.fromP99LogUnitRange(np.clip(p, 0.0, 1.0), float(hi), scale_factor=10.0)
    else:
        raw = np.maximum(p, 0.0)
    raw = 0.5 * (raw + raw.T)
    return np.maximum(raw, 0.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Training & Inference Helpers
# ---------------------------------------------------------------------------
def _to_device_tensors(chrom_data: Dict[str, dict], device: str) -> Dict[str, dict]:
    _require_torch()
    out = {}
    for ch, d in chrom_data.items():
        out[ch] = {
            "x": torch.tensor(d["x"], dtype=torch.float32, device=device),
            "pf": torch.tensor(d["pf"], dtype=torch.float32, device=device),
            "y": torch.tensor(d["y"], dtype=torch.float32, device=device),
            "n": int(d["n"]),
        }
    return out


def _bce_loss(logit: "torch.Tensor", y: "torch.Tensor", pos_weight: float) -> "torch.Tensor":
    iu = torch.triu_indices(y.shape[0], y.shape[0], device=y.device)
    lg = logit[iu[0], iu[1]]
    t = y[iu[0], iu[1]]
    w = 1.0 + (float(pos_weight) - 1.0) * (t > 0).float()
    return (w * F.binary_cross_entropy_with_logits(lg, t, reduction="none")).mean()


@torch.no_grad() if HAS_TORCH else (lambda f: f)
def _predict_norm_matrix(model: "ChromPairModel", d_dev: dict, z_samples: int = 1, device: str = "cpu") -> np.ndarray:
    model.eval()
    if model.noise_channel:
        gen = torch.Generator(device=device).manual_seed(0)
        acc = None
        for _ in range(max(1, int(z_samples))):
            z = sym_noise(d_dev["n"], device=device, gen=gen)
            prob = torch.sigmoid(model(d_dev["x"], d_dev["pf"], z)).float()
            acc = prob if acc is None else (acc + prob)
        p = acc / float(max(1, int(z_samples)))
    else:
        p = torch.sigmoid(model(d_dev["x"], d_dev["pf"])).float()
    p = 0.5 * (p + p.T)
    return p.cpu().numpy().astype(np.float32)


def _chrom_val_metrics(pred_norm: np.ndarray, y_norm: np.ndarray) -> dict:
    iu = np.triu_indices(len(y_norm))
    p = pred_norm[iu]
    t = y_norm[iu]
    y_bin = t > 0
    auprc = _average_precision_np(y_bin, p)
    pos_pearson = _safe_pearson_np(p[y_bin], t[y_bin]) if y_bin.any() else float("nan")
    mse = float(np.mean((p - t) ** 2))
    return {"auprc": auprc, "pos_pearson": pos_pearson, "mse": mse}


def _train_bce_model(
    model: "ChromPairModel",
    dev_data: Dict[str, dict],
    raw_data: Dict[str, dict],
    train_chroms: List[str],
    val_chroms: List[str],
    epochs: int,
    lr: float,
    warmup_epochs: int,
    weight_decay: float,
    pos_weight: float,
    val_every: int,
    patience: int,
    min_epochs: int,
    seed: int,
    ckpt_path: str,
    log_path: Optional[str],
    device: str,
    tag: str,
) -> float:
    opt = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    rng = np.random.default_rng(seed)
    best = -1.0
    bad = 0
    t0 = time.time()

    def _lr_at(ep: int) -> float:
        if warmup_epochs > 0 and ep <= warmup_epochs:
            return float(lr) * float(ep) / float(warmup_epochs)
        t = (ep - warmup_epochs) / max(1, epochs - warmup_epochs)
        return float(lr) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * t)))

    torch.save(model.state_dict(), ckpt_path)
    for ep in range(1, int(epochs) + 1):
        model.train()
        cur_lr = _lr_at(ep)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        losses = []
        for ch in rng.permutation(train_chroms):
            d = dev_data[ch]
            if model.noise_channel:
                z = torch.zeros((d["n"], d["n"]), device=device, dtype=torch.float32)
                logit = model(d["x"], d["pf"], z)
            else:
                logit = model(d["x"], d["pf"])
            loss = _bce_loss(logit, d["y"], pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))

        if ep % max(1, int(val_every)) == 0 or ep == int(epochs):
            vms = [
                _chrom_val_metrics(_predict_norm_matrix(model, dev_data[c], z_samples=1, device=device), raw_data[c]["y"])
                for c in val_chroms
            ]
            auprcs = [m["auprc"] for m in vms if np.isfinite(m["auprc"])]
            va = float(np.mean(auprcs)) if auprcs else -1.0
            improved = va > best
            if improved:
                best = va
                bad = 0
                torch.save(model.state_dict(), ckpt_path)
            else:
                bad += 1
            rec = {
                "stage": tag,
                "epoch": ep,
                "val_auprc": va,
                "train_loss": float(np.mean(losses)),
                "lr": cur_lr,
            }
            if log_path:
                with open(log_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
            print(
                f"[{tag}] epoch {ep:4d} | loss {rec['train_loss']:.4f} | val AUPRC {va:.4f}"
                f"{' | best' if improved else ''} | {(time.time() - t0) / 60.0:.1f} min",
                flush=True,
            )
            if ep >= int(min_epochs) and bad >= int(patience):
                print(f"[{tag}] Early stopping at epoch {ep}.", flush=True)
                break
    return best


def _sample_window_positions(n: int, win: int, k: int, device: str, gen) -> "torch.Tensor":
    max_start = max(1, n - win + 1)
    s = torch.arange(0, max_start, 8, device=device)
    if n > win and s[-1] != n - win:
        s = torch.cat([s, torch.tensor([n - win], device=device)])
    a = s[torch.randint(len(s), (k,), device=device, generator=gen)]
    b = s[torch.randint(len(s), (k,), device=device, generator=gen)]
    return torch.stack([torch.minimum(a, b), torch.maximum(a, b)], dim=1)


def _window_batch(d_dev: dict, pos: "torch.Tensor", arw: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    n = d_dev["n"]
    ii = torch.clamp(pos[:, 0, None] + arw[None], max=n - 1)
    jj = torch.clamp(pos[:, 1, None] + arw[None], max=n - 1)
    feat = d_dev["x"][:, :-1]
    act = d_dev["x"][:, -1]
    fi = feat[ii]
    fj = feat[jj]
    gate = act[ii][:, :, None] * act[jj][:, None, :]
    cond = torch.sqrt(fi[:, :, None, :] * fj[:, None, :, :] + 1e-12) * gate[..., None]
    pfw = d_dev["pf"][ii[:, :, None], jj[:, None, :]]
    return torch.cat([cond, pfw], dim=-1).permute(0, 3, 1, 2).contiguous(), ii, jj


def _train_afm(
    args,
    dataset: dict,
    dev_data: Dict[str, dict],
    train_dir: str,
    device: str,
):
    raw_data = dataset["chrom_data"]
    splits = dataset["splits"]
    train_chroms = splits["train"]
    val_chroms = splits["val"]

    n_in = len(dataset["feature_names"]) + 1
    n_pf = (1 if dataset["has_pair_features"] else 0) + 1
    n_feat = len(dataset["feature_names"])
    n_cond = n_feat + n_pf
    use_bf16 = supports_bf16(device)

    gen_mode = str(args.afmGenerator)
    G = ChromPairModel(
        n_in=n_in,
        n_pf=n_pf,
        mode=gen_mode,
        d_model=args.dModel,
        pair_dim=args.pairDim,
        pair_hidden=args.pairHidden,
        dropout=args.dropout,
        n_layers=args.nLayers,
        n_heads=args.nHeads,
        use_position=args.usePosition,
        noise_channel=True,
        row_chunk=args.rowChunk,
        use_bf16=use_bf16,
        device=device,
    ).to(device)

    D = PatchDiscriminator(in_ch=1 + n_cond, win_size=args.winSize).to(device)
    print(
        f"[AFM] Generator ({gen_mode}): {sum(p.numel() for p in G.parameters()) / 1e6:.3f}M | "
        f"Discriminator: {sum(p.numel() for p in D.parameters()) / 1e6:.3f}M params",
        flush=True,
    )

    log_path = os.path.join(train_dir, "train_log.jsonl")
    init_ckpt = None
    if args.initRun:
        cand = args.initRun
        if os.path.isdir(cand):
            for fn in ("best_model.pt", "pretrain_best.pt"):
                if os.path.isfile(os.path.join(cand, fn)):
                    cand = os.path.join(cand, fn)
                    break
        if os.path.isfile(cand):
            init_ckpt = cand

    if init_ckpt is not None:
        print(f"[AFM] Loading pretrained weights into {gen_mode}: {init_ckpt}", flush=True)
        load_pretrained_into_afm(G, init_ckpt, device=device)
    else:
        pre_model = ChromPairModel(
            n_in=n_in,
            n_pf=n_pf,
            mode=gen_mode,
            d_model=args.dModel,
            pair_dim=args.pairDim,
            pair_hidden=args.pairHidden,
            dropout=args.dropout,
            n_layers=args.nLayers,
            n_heads=args.nHeads,
            use_position=args.usePosition,
            noise_channel=False,
            row_chunk=args.rowChunk,
            use_bf16=use_bf16,
            device=device,
        ).to(device)
        pre_ckpt = os.path.join(train_dir, "pretrain_best.pt")
        print(f"[AFM] No --initRun found; pretraining {gen_mode} with BCE ({args.pretrainEpochs} epochs)...", flush=True)
        _train_bce_model(
            model=pre_model,
            dev_data=dev_data,
            raw_data=raw_data,
            train_chroms=train_chroms,
            val_chroms=val_chroms,
            epochs=args.pretrainEpochs,
            lr=args.pretrainLr,
            warmup_epochs=args.warmupEpochs,
            weight_decay=args.weightDecay,
            pos_weight=args.posWeight,
            val_every=args.valEvery,
            patience=args.patience,
            min_epochs=args.minEpochs,
            seed=args.seed,
            ckpt_path=pre_ckpt,
            log_path=log_path,
            device=device,
            tag=f"pretrain_{gen_mode}",
        )
        load_pretrained_into_afm(G, pre_ckpt, device=device)

    start_vals = [
        _chrom_val_metrics(_predict_norm_matrix(G, dev_data[c], z_samples=args.zSamples, device=device), raw_data[c]["y"])["auprc"]
        for c in val_chroms
    ]
    start_val = float(np.mean([v for v in start_vals if np.isfinite(v)])) if start_vals else -1.0
    print(f"[AFM] Pre-AFM val AUPRC: {start_val:.4f}", flush=True)

    G_ema = copy.deepcopy(G).eval().requires_grad_(False)
    best_g_path = os.path.join(train_dir, "best_G.pt")
    last_g_path = os.path.join(train_dir, "last_G.pt")
    torch.save(G_ema.state_dict(), best_g_path)

    optG = torch.optim.AdamW(G.parameters(), lr=float(args.lrG), betas=(0.0, 0.9), weight_decay=float(args.weightDecay))
    optD = torch.optim.AdamW(D.parameters(), lr=float(args.lrD), betas=(0.0, 0.9), weight_decay=float(args.weightDecay))
    gen = torch.Generator(device=device).manual_seed(int(args.seed))
    rng = np.random.default_rng(int(args.seed))
    arw = torch.arange(int(args.winSize), device=device)
    gn_state = {"ema": None}

    def _rel(a: "torch.Tensor", b: "torch.Tensor") -> "torch.Tensor":
        return F.softplus(-(a - b)).mean()

    def _fd_penalty(x: "torch.Tensor", cond: "torch.Tensor") -> "torch.Tensor":
        k = max(1, int(round(x.shape[0] * float(args.gpFrac))))
        xs, cs = x[:k], cond[:k]
        return ((D(xs + float(args.gpEps) * torch.randn_like(xs), cs) - D(xs, cs)) ** 2).mean() / (float(args.gpEps) ** 2)

    def _lambda_ot(step_idx: int, total_steps: int) -> float:
        t = min(step_idx / max(total_steps, 1), 1.0)
        return float(args.lambdaOtEnd) + 0.5 * (float(args.lambdaOtStart) - float(args.lambdaOtEnd)) * (1.0 + math.cos(math.pi * t))

    total_steps = int(args.afmEpochs) * max(1, len(train_chroms))
    best = start_val
    bad = 0
    step = 0
    t0 = time.time()

    for ep in range(1, int(args.afmEpochs) + 1):
        G.train()
        D.train()
        ep_logs = []
        for ch in rng.permutation(train_chroms):
            step += 1
            d = dev_data[ch]
            n = d["n"]
            z = sym_noise(n, device=device, gen=gen)
            logit = G(d["x"], d["pf"], z)
            prob = torch.sigmoid(logit)

            # --- Discriminator step ---
            pos = _sample_window_positions(n, int(args.winSize), int(args.dWindows), device=device, gen=gen)
            cond, ii, jj = _window_batch(d, pos, arw)
            real = d["y"][ii[:, :, None], jj[:, None, :]][:, None]
            fake = prob.detach()[ii[:, :, None], jj[:, None, :]][:, None]
            dr, df = D(real, cond), D(fake, cond)
            loss_d = (
                _rel(dr, df)
                + float(args.lambdaGp) * (_fd_penalty(real, cond) + _fd_penalty(fake, cond))
                + float(args.lambdaCp) * ((dr + df) ** 2).mean()
            )
            optD.zero_grad(set_to_none=True)
            loss_d.backward()
            optD.step()

            # --- Generator step ---
            pos = _sample_window_positions(n, int(args.winSize), int(args.dWindows), device=device, gen=gen)
            cond, ii, jj = _window_batch(d, pos, arw)
            real = d["y"][ii[:, :, None], jj[:, None, :]][:, None]
            fake = prob[ii[:, :, None], jj[:, None, :]][:, None]
            D.requires_grad_(False)
            f_in = AdvGradNorm.apply(fake, gn_state, args.gnBeta) if args.gradNorm else fake
            with torch.no_grad():
                dr_g = D(real, cond)
            adv = _rel(D(f_in, cond), dr_g)
            D.requires_grad_(True)

            iu = torch.triu_indices(n, n, device=device)
            ot = ((logit - z)[iu[0], iu[1]] ** 2).mean()
            bce = _bce_loss(logit, d["y"], pos_weight=args.posWeight)
            loss_g = float(args.lambdaBce) * bce + float(args.lambdaAdv) * adv + _lambda_ot(step, total_steps) * ot
            optG.zero_grad(set_to_none=True)
            loss_g.backward()
            nn.utils.clip_grad_norm_(G.parameters(), 1.0)
            optG.step()

            with torch.no_grad():
                for pe, pp in zip(G_ema.parameters(), G.parameters()):
                    pe.lerp_(pp, 1.0 - float(args.emaDecay))

            ep_logs.append(
                {
                    "d_loss": float(loss_d.item()),
                    "d_gap": float((dr.mean() - df.mean()).item()),
                    "adv": float(adv.item()),
                    "bce": float(bce.item()),
                    "ot": float(ot.item()),
                }
            )

        if ep % max(1, int(args.valEvery)) == 0 or ep == int(args.afmEpochs):
            vms = [
                _chrom_val_metrics(_predict_norm_matrix(G_ema, dev_data[c], z_samples=args.zSamples, device=device), raw_data[c]["y"])
                for c in val_chroms
            ]
            va = float(np.mean([m["auprc"] for m in vms if np.isfinite(m["auprc"])]))
            vmse = float(np.mean([m["mse"] for m in vms]))
            vpp = float(np.mean([m["pos_pearson"] for m in vms if np.isfinite(m["pos_pearson"])]))
            mean_logs = {k: float(np.mean([r[k] for r in ep_logs])) for k in ep_logs[0]}
            improved = va > best
            if improved:
                best = va
                bad = 0
                torch.save(G_ema.state_dict(), best_g_path)
            else:
                bad += 1
            torch.save(G_ema.state_dict(), last_g_path)

            rec = {"stage": "afm", "epoch": ep, "val_auprc": va, "val_mse": vmse, "val_pos_pearson": vpp, **mean_logs}
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(
                f"[AFM] epoch {ep:4d} | val AUPRC {va:.4f} MSE {vmse:.4f} pos_r {vpp:.3f}"
                f"{' | best' if improved else ''} | D {mean_logs['d_loss']:.3f} adv {mean_logs['adv']:.3f} "
                f"BCE {mean_logs['bce']:.4f} | {(time.time() - t0) / 60.0:.1f} min",
                flush=True,
            )
            if ep >= int(args.minEpochs) and bad >= int(args.patience):
                print(f"[AFM] Early stopping at epoch {ep}.", flush=True)
                break
    return best_g_path


def _save_metadata_and_experiment(args, dataset: dict, train_dir: str):
    os.makedirs(train_dir, exist_ok=True)
    exp = {
        "MODEL": str(args.modelType),
        "AFM_GENERATOR": str(args.afmGenerator) if args.modelType == "afm" else None,
        "SPECIES": str(args.species),
        "BIN_SIZE": int(args.binSize),
        "FEATURE_SET": dataset["eff_feature_set"],
        "EXCLUDE_FEATURES": dataset["eff_exclude_features"],
        "FEATURES": dataset["feature_names"],
        "USE_PAIR_FEATURES": dataset["has_pair_features"],
        "PAIR_FEATURES": ["kmer7_revcomp_cosine"] if dataset["has_pair_features"] else [],
        "PAIR_SCALE": dataset["pair_scale"],
        "TARGET_NORM": str(args.targetNorm),
        "GLOBAL_HI": dataset["global_hi"],
        "MAX_N": int(dataset["max_n"]),
        "SEED": int(args.seed),
        "D_MODEL": int(args.dModel),
        "PAIR_DIM": int(args.pairDim),
        "PAIR_HIDDEN": int(args.pairHidden),
        "DROPOUT": float(args.dropout),
        "POS_WEIGHT": float(args.posWeight),
        "N_LAYERS": int(args.nLayers),
        "N_HEADS": int(args.nHeads),
        "USE_POSITION": bool(args.usePosition),
        "EPOCHS": int(args.epochs),
        "AFM_EPOCHS": int(args.afmEpochs),
        "PRETRAIN_EPOCHS": int(args.pretrainEpochs),
        "created_at": datetime.utcnow().isoformat(),
    }
    with open(os.path.join(train_dir, "experiment.json"), "w", encoding="utf-8") as fh:
        json.dump(exp, fh, indent=2)

    meta = {
        "modelType": str(args.modelType),
        "afmGenerator": str(args.afmGenerator) if args.modelType == "afm" else None,
        "species": str(args.species),
        "binSize": int(args.binSize),
        "featureSet": dataset["eff_feature_set"],
        "includeIndicators": bool(args.includeIndicators),
        "excludeFeatures": dataset["eff_exclude_features"],
        "selectedFeatureNames": dataset["feature_names"],
        "selectedFeatureCount": len(dataset["feature_names"]),
        "usePairFeatures": dataset["has_pair_features"],
        "targetNorm": str(args.targetNorm),
        "seed": int(args.seed),
        "created_at": exp["created_at"],
    }
    with open(os.path.join(train_dir, "hicgan_metadata.pkl"), "wb") as fh:
        pickle.dump(meta, fh)


def _checkpoint_for_model(train_dir: str, model_type: str) -> Optional[str]:
    names = ("best_G.pt", "last_G.pt") if model_type == "afm" else ("best_model.pt",)
    for fn in names:
        p = os.path.join(train_dir, fn)
        if os.path.isfile(p):
            return p
    return None


def _run_predict(args, dataset: dict, dev_data: Dict[str, dict], train_dir: str, predict_dir: str, device: str):
    ckpt_path = _checkpoint_for_model(train_dir, args.modelType)
    if ckpt_path is None:
        raise FileNotFoundError(f"No trained checkpoint found in {train_dir} for modelType={args.modelType}")

    n_in = len(dataset["feature_names"]) + 1
    n_pf = (1 if dataset["has_pair_features"] else 0) + 1
    use_bf16 = supports_bf16(device)

    is_afm = args.modelType == "afm"
    model_mode = str(args.afmGenerator) if is_afm else str(args.modelType)
    model = ChromPairModel(
        n_in=n_in,
        n_pf=n_pf,
        mode=model_mode,
        d_model=args.dModel,
        pair_dim=args.pairDim,
        pair_hidden=args.pairHidden,
        dropout=args.dropout,
        n_layers=args.nLayers,
        n_heads=args.nHeads,
        use_position=args.usePosition,
        noise_channel=is_afm,
        row_chunk=args.rowChunk,
        use_bf16=use_bf16,
        device=device,
    ).to(device)
    model.load_state_dict(_safe_torch_load(ckpt_path, map_location=device))
    model.eval()

    splits = dataset["splits"]
    if args.split == "all":
        target_chroms = dataset["all_chroms"]
    else:
        target_chroms = list(splits.get(args.split, []))

    npz_dir = os.path.join(predict_dir, "npz_matrices")
    os.makedirs(npz_dir, exist_ok=True)
    index_rows = []
    summary_rows = []

    for ch in target_chroms:
        pred_norm = _predict_norm_matrix(
            model,
            dev_data[ch],
            z_samples=args.zSamples if is_afm else 1,
            device=device,
        )
        hi = dataset["per_chrom_hi"].get(ch, dataset["global_hi"])
        pred_raw = denormalize_prediction(pred_norm, args.targetNorm, hi)

        out_npz = os.path.join(npz_dir, f"chr{ch}.npz")
        sp_mat = sparse.csr_matrix(pred_raw)
        sp_mat.eliminate_zeros()
        sparse.save_npz(out_npz, sp_mat)

        n = int(pred_raw.shape[0])
        index_rows.append({"chrom": f"chr{ch}", "n_bins": n})
        iu = np.triu_indices(n)
        auprc = _average_precision_np(dataset["chrom_data"][ch]["y"][iu] > 0, pred_norm[iu])
        summary_rows.append({"chrom": f"chr{ch}", "n_bins": n, "nnz": int(sp_mat.nnz), "auprc_norm": auprc})
        print(f"[PREDICT:{args.modelType}] chr{ch} | shape=({n}, {n}) | nnz={sp_mat.nnz} | AUPRC={auprc:.4f}", flush=True)

    with open(os.path.join(npz_dir, "chrom_index.csv"), "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["chrom", "n_bins"])
        writer.writeheader()
        writer.writerows(index_rows)

    summary = {
        "modelType": args.modelType,
        "afmGenerator": args.afmGenerator if is_afm else None,
        "checkpoint": ckpt_path,
        "split": args.split,
        "npz_dir": npz_dir,
        "chromosomes": summary_rows,
    }
    with open(os.path.join(predict_dir, "predict_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


# ---------------------------------------------------------------------------
# CLI Argument Parser & Entrypoint
# ---------------------------------------------------------------------------
def parse_arguments(args=None):
    p = argparse.ArgumentParser(description="PyTorch Full-Chromosome Pair Transformer & AFM Runner")
    p.add_argument("--modelType", "-mt", required=True, choices=["transformer", "afm", "pair_mlp"])
    p.add_argument("--mode", choices=["train", "predict", "all"], default="all")
    p.add_argument("--species", type=str, default="human")
    p.add_argument("--dataDir", "-d", type=str, default="data/human/250kb/rna_gt")
    p.add_argument("--featurePackDir", "-fp", type=str, default="data/human/250kb/feature_pack")
    p.add_argument("--splitFile", "-sf", type=str, default="data/human/splits.txt")
    p.add_argument("--binSize", "-b", type=utils.parseBinSize, default=250000)
    p.add_argument("--outputFolder", "-o", type=str, default="output_models/torch_pair")
    p.add_argument("--trainDir", type=str, default=None)
    p.add_argument("--predictDir", type=str, default=None)
    p.add_argument("--split", choices=["test", "val", "train", "all"], default="test")

    p.add_argument("--featureSet", "-fs", type=str, default="core_shared")
    p.add_argument("--excludeFeatures", "-ef", type=str, default="")
    p.add_argument("--usePairFeatures", dest="usePairFeatures", action="store_true", default=True)
    p.add_argument("--noPairFeatures", dest="usePairFeatures", action="store_false")
    p.add_argument("--includeIndicators", dest="includeIndicators", action="store_true", default=False)
    p.add_argument("--noIndicators", dest="includeIndicators", action="store_false")
    p.add_argument("--targetNorm", choices=["p99_log10", "per_chrom_p99", "none"], default="p99_log10")

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    p.add_argument("--skipExisting", action="store_true", default=False)
    p.add_argument("--dryRun", action="store_true", default=False)

    # Shared architecture hyperparameters
    p.add_argument("--dModel", type=int, default=128)
    p.add_argument("--pairDim", type=int, default=64)
    p.add_argument("--pairHidden", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--posWeight", type=float, default=16.0)
    p.add_argument("--rowChunk", type=int, default=256)
    p.add_argument("--valEvery", type=int, default=10)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--minEpochs", type=int, default=50)

    # Transformer / pair_mlp hyperparameters
    p.add_argument("--nLayers", type=int, default=4)
    p.add_argument("--nHeads", type=int, default=4)
    p.add_argument("--usePosition", dest="usePosition", action="store_true", default=True)
    p.add_argument("--noPosition", dest="usePosition", action="store_false")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmupEpochs", type=int, default=10)
    p.add_argument("--weightDecay", type=float, default=0.01)

    # AFM hyperparameters
    p.add_argument("--afmGenerator", choices=["pair_mlp", "transformer"], default="pair_mlp")
    p.add_argument("--initRun", type=str, default=None)
    p.add_argument("--pretrainEpochs", type=int, default=200)
    p.add_argument("--pretrainLr", type=float, default=3e-4)
    p.add_argument("--afmEpochs", type=int, default=300)
    p.add_argument("--lrG", type=float, default=5e-5)
    p.add_argument("--lrD", type=float, default=1e-4)
    p.add_argument("--winSize", type=int, default=64)
    p.add_argument("--dWindows", type=int, default=16)
    p.add_argument("--lambdaBce", type=float, default=1.0)
    p.add_argument("--lambdaAdv", type=float, default=0.1)
    p.add_argument("--lambdaGp", type=float, default=0.25)
    p.add_argument("--gpEps", type=float, default=0.01)
    p.add_argument("--gpFrac", type=float, default=0.25)
    p.add_argument("--lambdaCp", type=float, default=0.01)
    p.add_argument("--lambdaOtStart", type=float, default=0.0)
    p.add_argument("--lambdaOtEnd", type=float, default=0.0)
    p.add_argument("--gradNorm", dest="gradNorm", action="store_true", default=True)
    p.add_argument("--noGradNorm", dest="gradNorm", action="store_false")
    p.add_argument("--gnBeta", type=float, default=0.9)
    p.add_argument("--emaDecay", type=float, default=0.99)
    p.add_argument("--zSamples", type=int, default=1)
    return p.parse_args(args)


def main(argv=None) -> dict:
    args = parse_arguments(argv)
    _seed_everything(int(args.seed))

    train_dir = os.path.abspath(args.trainDir or os.path.join(args.outputFolder, "train_run"))
    predict_dir = os.path.abspath(args.predictDir or os.path.join(args.outputFolder, "predict_run"))

    if args.dryRun:
        eff_fset, eff_excl = resolve_feature_selection(args.featureSet, args.excludeFeatures)
        splits = utils.parseSplitFile(args.splitFile)
        fp_info = featurePack.describe_feature_pack(
            args.featurePackDir,
            pFeatureSet=eff_fset,
            pIncludeIndicators=bool(args.includeIndicators),
            pExcludeFeatures=eff_excl,
        )
        has_pair = bool(args.usePairFeatures) and bool(fp_info.get("has_pair_features"))
        dry_summary = {
            "dry_run": True,
            "torch_available": HAS_TORCH,
            "torch_version": getattr(torch, "__version__", None) if HAS_TORCH else None,
            "cuda_available": bool(torch.cuda.is_available()) if HAS_TORCH else False,
            "modelType": args.modelType,
            "afmGenerator": args.afmGenerator if args.modelType == "afm" else None,
            "species": args.species,
            "binSize": int(args.binSize),
            "featureSet": eff_fset,
            "excludeFeatures": eff_excl,
            "selectedFeatureCount": len(fp_info["selected_features"]),
            "selectedFeatures": fp_info["selected_features"],
            "hasPairFeatures": has_pair,
            "splits": {k: len(v) for k, v in splits.items()},
            "trainDir": train_dir,
            "predictDir": predict_dir,
        }
        print(json.dumps(dry_summary, indent=2))
        return dry_summary

    _require_torch()
    device = resolve_device(args.device)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(
        f"[RUNNER] modelType={args.modelType} | device={device} | bf16={supports_bf16(device)} | "
        f"torch={torch.__version__} | seed={args.seed}",
        flush=True,
    )

    predict_only = args.mode == "predict"
    dataset = prepare_chromosome_dataset(
        data_dir=args.dataDir,
        fp_dir=args.featurePackDir,
        split_file=args.splitFile,
        bin_size=int(args.binSize),
        feature_set=args.featureSet,
        exclude_features=args.excludeFeatures,
        use_pair_features=bool(args.usePairFeatures),
        include_indicators=bool(args.includeIndicators),
        target_norm=args.targetNorm,
        train_dir=train_dir,
        is_predict_only=predict_only,
    )
    print(
        f"[DATA] {len(dataset['feature_names'])} 1D features (+1 active) | pair_kmer7={dataset['has_pair_features']} | "
        f"max_n={dataset['max_n']} | splits={{train:{len(dataset['splits']['train'])}, "
        f"val:{len(dataset['splits']['val'])}, test:{len(dataset['splits']['test'])}}}",
        flush=True,
    )

    dev_data = _to_device_tensors(dataset["chrom_data"], device=device)

    if args.mode in ("train", "all"):
        os.makedirs(train_dir, exist_ok=True)
        existing_ckpt = _checkpoint_for_model(train_dir, args.modelType)
        if args.skipExisting and existing_ckpt is not None:
            print(f"[SKIP-EXISTING] Checkpoint already exists: {existing_ckpt}", flush=True)
        else:
            _save_metadata_and_experiment(args, dataset, train_dir)
            if args.modelType == "afm":
                _train_afm(args, dataset, dev_data, train_dir=train_dir, device=device)
            else:
                n_in = len(dataset["feature_names"]) + 1
                n_pf = (1 if dataset["has_pair_features"] else 0) + 1
                model = ChromPairModel(
                    n_in=n_in,
                    n_pf=n_pf,
                    mode=args.modelType,
                    d_model=args.dModel,
                    pair_dim=args.pairDim,
                    pair_hidden=args.pairHidden,
                    dropout=args.dropout,
                    n_layers=args.nLayers,
                    n_heads=args.nHeads,
                    use_position=args.usePosition,
                    noise_channel=False,
                    row_chunk=args.rowChunk,
                    use_bf16=supports_bf16(device),
                    device=device,
                ).to(device)
                print(
                    f"[{args.modelType}] {sum(p.numel() for p in model.parameters()) / 1e6:.3f}M params",
                    flush=True,
                )
                _train_bce_model(
                    model=model,
                    dev_data=dev_data,
                    raw_data=dataset["chrom_data"],
                    train_chroms=dataset["splits"]["train"],
                    val_chroms=dataset["splits"]["val"],
                    epochs=args.epochs,
                    lr=args.lr,
                    warmup_epochs=args.warmupEpochs,
                    weight_decay=args.weightDecay,
                    pos_weight=args.posWeight,
                    val_every=args.valEvery,
                    patience=args.patience,
                    min_epochs=args.minEpochs,
                    seed=args.seed,
                    ckpt_path=os.path.join(train_dir, "best_model.pt"),
                    log_path=os.path.join(train_dir, "train_log.jsonl"),
                    device=device,
                    tag=args.modelType,
                )

    pred_summary = None
    if args.mode in ("predict", "all"):
        npz_dir = os.path.join(predict_dir, "npz_matrices")
        target_chroms = dataset["all_chroms"] if args.split == "all" else dataset["splits"].get(args.split, [])
        all_exist = bool(target_chroms) and all(
            os.path.isfile(os.path.join(npz_dir, f"chr{c}.npz")) for c in target_chroms
        )
        if args.skipExisting and all_exist:
            print(f"[SKIP-EXISTING] Predictions already exist in: {npz_dir}", flush=True)
        else:
            pred_summary = _run_predict(args, dataset, dev_data, train_dir=train_dir, predict_dir=predict_dir, device=device)

    return {"train_dir": train_dir, "predict_dir": predict_dir, "predict_summary": pred_summary}


if __name__ == "__main__":
    main()
