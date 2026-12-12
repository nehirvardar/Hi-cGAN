"""
Two-stage PyTorch runner:
  Stage 1: K-fold Out-of-Fold (OOF) `PairMLP` (16x weighted soft-target BCE) producing
           zero-leakage chromosome-wide prior probability matrices `P_mlp`.
  Stage 2: Conditional Residual (or Direct) DDPM/DDIM 2D U-Net trained directly on
           GPU-resident 64x64 windows conditioned on [P_mlp, sqrt(f_i*f_j), kmer7, dist],
           evaluated with raised-cosine full-chromosome DDIM tiling.

Zero TensorFlow imports: shares `hicgan.lib.featurePack`, `hicgan.lib.utils`, and
`hicgan.torch_pair_runner` data/model utilities directly.
"""

import argparse
import copy
import csv
import json
import math
import os
import pickle
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse

from .lib import featurePack, utils
from .torch_pair_runner import (
    HAS_TORCH,
    _average_precision_np,
    _predict_norm_matrix,
    _require_torch,
    _safe_pearson_np,
    _safe_torch_load,
    _seed_everything,
    _to_device_tensors,
    _train_bce_model,
    denormalize_prediction,
    prepare_chromosome_dataset,
    resolve_device,
    resolve_feature_selection,
    supports_bf16,
)

if HAS_TORCH:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from .torch_pair_runner import ChromPairModel
else:  # pragma: no cover
    torch = None
    nn = None
    F = None
    ChromPairModel = None


# ---------------------------------------------------------------------------
# Stage 2 PyTorch Conditional DDPM/DDIM 2D U-Net
# ---------------------------------------------------------------------------
if HAS_TORCH:

    class SinusoidalTimeEmb(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.dim = int(dim)

        def forward(self, t: "torch.Tensor") -> "torch.Tensor":
            t = t.view(-1).float()
            half = self.dim // 2
            freqs = torch.exp(
                -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
            )
            args = t[:, None] * freqs[None, :]
            emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
            if self.dim % 2 == 1:
                emb = F.pad(emb, (0, 1))
            return emb

    class ResBlock2D(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, time_dim: int, dropout: float = 0.1):
            super().__init__()
            g1 = min(8, in_ch)
            while in_ch % g1 != 0 and g1 > 1:
                g1 -= 1
            g2 = min(8, out_ch)
            while out_ch % g2 != 0 and g2 > 1:
                g2 -= 1
            self.norm1 = nn.GroupNorm(g1, in_ch)
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
            self.time_proj = nn.Linear(time_dim, out_ch)
            self.norm2 = nn.GroupNorm(g2, out_ch)
            self.drop = nn.Dropout2d(float(dropout)) if dropout > 0.0 else nn.Identity()
            self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
            self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

        def forward(self, x: "torch.Tensor", t_emb: "torch.Tensor") -> "torch.Tensor":
            h = self.conv1(F.silu(self.norm1(x)))
            h = h + self.time_proj(F.silu(t_emb))[:, :, None, None]
            h = self.conv2(self.drop(F.silu(self.norm2(h))))
            return h + self.skip(x)

    class UNetDenoiser2D(nn.Module):
        """
        2D Conditional DDPM/DDIM U-Net operating on 64x64 windows:
          Input: noisy_target (B, 1, W, W) + cond (B, C_cond, W, W) + t (B,)
          Output: predicted noise epsilon_hat (B, 1, W, W)
        """

        def __init__(
            self,
            cond_ch: int,
            base_ch: int = 48,
            dropout: float = 0.1,
            timesteps: int = 1000,
            use_bf16: bool = False,
            device: str = "cpu",
        ):
            super().__init__()
            self.timesteps = max(1, int(timesteps))
            self.use_bf16 = bool(use_bf16)
            self.device_type = "cuda" if str(device).startswith("cuda") else "cpu"

            # Linear DDPM variance schedule matching HiCGAN
            betas_steps = torch.linspace(1e-4, 0.02, self.timesteps, dtype=torch.float32)
            betas = torch.cat([torch.zeros(1, dtype=torch.float32), betas_steps], dim=0)
            alphas = 1.0 - betas
            alphas_bar = torch.cumprod(alphas, dim=0)
            self.register_buffer("betas", betas)
            self.register_buffer("alphas_bar", alphas_bar)

            time_dim = 4 * int(base_ch)
            self.time_mlp = nn.Sequential(
                SinusoidalTimeEmb(base_ch),
                nn.Linear(base_ch, time_dim),
                nn.SiLU(),
                nn.Linear(time_dim, time_dim),
            )

            c1, c2, c3 = int(base_ch), 2 * int(base_ch), 4 * int(base_ch)
            self.in_conv = nn.Conv2d(1 + int(cond_ch), c1, 3, padding=1)

            # Encoder: 64 -> 32 -> 16 -> 8
            self.enc1 = ResBlock2D(c1, c1, time_dim, dropout=0.0)
            self.down1 = nn.Conv2d(c1, c2, 4, stride=2, padding=1)
            self.enc2 = ResBlock2D(c2, c2, time_dim, dropout=0.0)
            self.down2 = nn.Conv2d(c2, c3, 4, stride=2, padding=1)
            self.enc3 = ResBlock2D(c3, c3, time_dim, dropout=dropout)
            self.down3 = nn.Conv2d(c3, c3, 4, stride=2, padding=1)

            # Bottleneck (8x8)
            self.mid1 = ResBlock2D(c3, c3, time_dim, dropout=dropout)
            self.mid2 = ResBlock2D(c3, c3, time_dim, dropout=dropout)

            # Decoder: 8 -> 16 -> 32 -> 64
            self.up3 = nn.Conv2d(c3, c3, 3, padding=1)
            self.dec3 = ResBlock2D(c3 + c3, c3, time_dim, dropout=dropout)
            self.up2 = nn.Conv2d(c3, c2, 3, padding=1)
            self.dec2 = ResBlock2D(c2 + c2, c2, time_dim, dropout=0.0)
            self.up1 = nn.Conv2d(c2, c1, 3, padding=1)
            self.dec1 = ResBlock2D(c1 + c1, c1, time_dim, dropout=0.0)

            self.out_fuse = ResBlock2D(c1 + int(cond_ch), c1, time_dim, dropout=0.0)
            g_out = min(8, c1)
            while c1 % g_out != 0 and g_out > 1:
                g_out -= 1
            self.out_norm = nn.GroupNorm(g_out, c1)
            self.out_conv = nn.Conv2d(c1, 1, 1)

        def forward(self, noisy_x: "torch.Tensor", cond: "torch.Tensor", t: "torch.Tensor") -> "torch.Tensor":
            with torch.amp.autocast(device_type=self.device_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                t_emb = self.time_mlp(t)
                h0 = self.in_conv(torch.cat([noisy_x, cond], dim=1))
                e1 = self.enc1(h0, t_emb)
                e2 = self.enc2(self.down1(e1), t_emb)
                e3 = self.enc3(self.down2(e2), t_emb)
                m = self.mid2(self.mid1(self.down3(e3), t_emb), t_emb)

                d3 = self.up3(F.interpolate(m, size=e3.shape[-2:], mode="bilinear", align_corners=False))
                d3 = self.dec3(torch.cat([d3, e3], dim=1), t_emb)
                d2 = self.up2(F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False))
                d2 = self.dec2(torch.cat([d2, e2], dim=1), t_emb)
                d1 = self.up1(F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False))
                d1 = self.dec1(torch.cat([d1, e1], dim=1), t_emb)

                out = self.out_fuse(torch.cat([d1, cond.to(d1.dtype)], dim=1), t_emb)
                eps = self.out_conv(F.silu(self.out_norm(out)))
            return eps.float()


# ---------------------------------------------------------------------------
# Stage 1: K-Fold Out-of-Fold PairMLP Prior Generation
# ---------------------------------------------------------------------------
def _make_balanced_folds(train_chroms: List[str], n_folds: int, seed: int) -> List[List[str]]:
    rng = np.random.default_rng(int(seed))
    shuffled = list(rng.permutation(list(train_chroms)))
    k = max(1, min(int(n_folds), len(shuffled)))
    folds: List[List[str]] = [[] for _ in range(k)]
    for i, ch in enumerate(shuffled):
        folds[i % k].append(str(ch))
    return folds


def _save_npz_predictions(
    preds_raw: Dict[str, np.ndarray],
    chrom_order: List[str],
    npz_dir: str,
) -> List[dict]:
    os.makedirs(npz_dir, exist_ok=True)
    index_rows = []
    for ch in chrom_order:
        arr = np.maximum(np.asarray(preds_raw[ch], dtype=np.float32), 0.0)
        arr = 0.5 * (arr + arr.T)
        sp_mat = sparse.csr_matrix(arr)
        sp_mat.eliminate_zeros()
        sparse.save_npz(os.path.join(npz_dir, f"chr{ch}.npz"), sp_mat)
        index_rows.append({"chrom": f"chr{ch}", "n_bins": int(arr.shape[0])})
    with open(os.path.join(npz_dir, "chrom_index.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["chrom", "n_bins"])
        w.writeheader()
        w.writerows(index_rows)
    return index_rows


def _build_oof_pair_mlp_priors(
    args,
    dataset: dict,
    dev_data: Dict[str, dict],
    prior_root: str,
    device: str,
) -> Dict[str, np.ndarray]:
    """
    Build zero-leakage chromosome-wide PairMLP prior probability matrices `P_mlp in [0, 1]`:
      - Train chroms receive held-out OOF predictions from K-fold cross-fitting.
      - Val and Test chroms receive the ensemble mean across the K fold models.
    Also exports `Saf PairMLP` test predictions to `<prior_root>/predict_run/npz_matrices/`.
    """
    train_dir = os.path.join(prior_root, "train_run")
    pred_dir = os.path.join(prior_root, "predict_run")
    priors_dir = os.path.join(prior_root, "priors_norm")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(priors_dir, exist_ok=True)

    all_chroms = dataset["all_chroms"]
    splits = dataset["splits"]
    train_chroms = list(splits["train"])
    val_chroms = list(splits["val"])
    test_chroms = list(splits["test"])

    # Reuse cached priors when --skipExisting is set
    if args.skipExisting and all(os.path.isfile(os.path.join(priors_dir, f"chr{c}.npy")) for c in all_chroms):
        print(f"[STAGE 1: PairMLP] Reusing cached OOF priors from: {priors_dir}", flush=True)
        return {c: np.load(os.path.join(priors_dir, f"chr{c}.npy")).astype(np.float32) for c in all_chroms}

    n_in = len(dataset["feature_names"]) + 1
    n_pf = (1 if dataset["has_pair_features"] else 0) + 1
    use_bf16 = supports_bf16(device)

    folds = _make_balanced_folds(train_chroms, args.oofFolds, args.seed)
    k = len(folds)
    print(f"[STAGE 1: PairMLP OOF] Training {k}-fold PairMLP priors (epochs={args.pairEpochs})...", flush=True)

    priors_norm: Dict[str, np.ndarray] = {}
    eval_acc: Dict[str, List[np.ndarray]] = {c: [] for c in val_chroms + test_chroms}
    log_path = os.path.join(train_dir, "train_log.jsonl")

    for f_idx, held_out in enumerate(folds):
        fold_train = [c for c in train_chroms if c not in held_out] if k > 1 else list(train_chroms)
        fold_ckpt = os.path.join(train_dir, f"fold_{f_idx}_best.pt")
        model = ChromPairModel(
            n_in=n_in,
            n_pf=n_pf,
            mode="pair_mlp",
            d_model=args.dModel,
            pair_dim=args.pairDim,
            pair_hidden=args.pairHidden,
            dropout=args.dropout,
            use_position=False,
            noise_channel=False,
            row_chunk=args.rowChunk,
            use_bf16=use_bf16,
            device=device,
        ).to(device)

        if args.skipExisting and os.path.isfile(fold_ckpt):
            print(f"[STAGE 1] Reusing fold {f_idx} checkpoint: {fold_ckpt}", flush=True)
            model.load_state_dict(_safe_torch_load(fold_ckpt, map_location=device))
        else:
            _train_bce_model(
                model=model,
                dev_data=dev_data,
                raw_data=dataset["chrom_data"],
                train_chroms=fold_train,
                val_chroms=val_chroms,
                epochs=args.pairEpochs,
                lr=args.pairLr,
                warmup_epochs=args.pairWarmupEpochs,
                weight_decay=args.weightDecay,
                pos_weight=args.posWeight,
                val_every=args.pairValEvery,
                patience=args.pairPatience,
                min_epochs=args.pairMinEpochs,
                seed=int(args.seed) + f_idx,
                ckpt_path=fold_ckpt,
                log_path=log_path,
                device=device,
                tag=f"pair_mlp_fold{f_idx}",
            )
            model.load_state_dict(_safe_torch_load(fold_ckpt, map_location=device))

        model.eval()
        for ch in held_out:
            p = _predict_norm_matrix(model, dev_data[ch], z_samples=1, device=device)
            priors_norm[ch] = p
        for ch in val_chroms + test_chroms:
            eval_acc[ch].append(_predict_norm_matrix(model, dev_data[ch], z_samples=1, device=device))

    for ch, plist in eval_acc.items():
        p_mean = np.mean(plist, axis=0).astype(np.float32)
        priors_norm[ch] = 0.5 * (p_mean + p_mean.T)

    # Save norm priors & test raw-count .npz predictions for Saf PairMLP baseline comparison
    for ch in all_chroms:
        np.save(os.path.join(priors_dir, f"chr{ch}.npy"), priors_norm[ch].astype(np.float32))

    test_raw = {
        ch: denormalize_prediction(
            priors_norm[ch],
            args.targetNorm,
            dataset["per_chrom_hi"].get(ch, dataset["global_hi"]),
        )
        for ch in test_chroms
    }
    _save_npz_predictions(test_raw, test_chroms, os.path.join(pred_dir, "npz_matrices"))
    test_auprcs = [
        _average_precision_np(dataset["chrom_data"][ch]["y"][np.triu_indices(dataset["chrom_data"][ch]["n"])] > 0,
                              priors_norm[ch][np.triu_indices(dataset["chrom_data"][ch]["n"])])
        for ch in test_chroms
    ]
    print(
        f"[STAGE 1: PairMLP OOF] Done | mean test AUPRC={float(np.nanmean(test_auprcs)):.4f} | "
        f"saved Saf PairMLP npz -> {os.path.join(pred_dir, 'npz_matrices')}",
        flush=True,
    )
    return priors_norm


# ---------------------------------------------------------------------------
# Stage 2: Window Conditioning, DDPM/DDIM Training & Full-Chrom Tiling
# ---------------------------------------------------------------------------
def _build_chrom_window_cond(
    d_dev: dict,
    p_mlp_dev: "torch.Tensor",
    pos: "torch.Tensor",
    arw: "torch.Tensor",
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Build (K, 1 + F + P, W, W) conditioning tensor from GPU chromosome tensors."""
    n = d_dev["n"]
    ii = torch.clamp(pos[:, 0, None] + arw[None], max=n - 1)
    jj = torch.clamp(pos[:, 1, None] + arw[None], max=n - 1)
    feat = d_dev["x"][:, :-1]
    act = d_dev["x"][:, -1]
    fi = feat[ii]
    fj = feat[jj]
    gate = act[ii][:, :, None] * act[jj][:, None, :]
    pair_1d = torch.sqrt(fi[:, :, None, :] * fj[:, None, :, :] + 1e-12) * gate[..., None]
    pfw = d_dev["pf"][ii[:, :, None], jj[:, None, :]]
    p_win = p_mlp_dev[ii[:, :, None], jj[:, None, :]][..., None]
    cond = torch.cat([p_win, pair_1d, pfw], dim=-1).permute(0, 3, 1, 2).contiguous()
    return cond, ii, jj


def _sample_train_windows(n: int, win: int, k: int, diag_frac: float, device: str, rng: np.random.Generator) -> "torch.Tensor":
    max_s = max(0, n - win)
    if max_s == 0:
        return torch.zeros((k, 2), dtype=torch.long, device=device)
    n_diag = int(round(k * float(diag_frac)))
    n_rand = max(0, k - n_diag)

    coords = []
    for _ in range(n_diag):
        r = int(rng.integers(0, max_s + 1))
        c_hi = min(max_s, r + win)
        c = int(rng.integers(r, c_hi + 1))
        coords.append((r, c))
    for _ in range(n_rand):
        a = int(rng.integers(0, max_s + 1))
        b = int(rng.integers(0, max_s + 1))
        coords.append((min(a, b), max(a, b)))
    return torch.tensor(coords, dtype=torch.long, device=device)


def _pad_for_grid(arr: np.ndarray, target_size: int) -> np.ndarray:
    n = arr.shape[0]
    if n >= target_size:
        return arr
    pad = target_size - n
    if arr.ndim == 2:
        return np.pad(arr, ((0, pad), (0, pad)), mode="constant", constant_values=0.0)
    return np.pad(arr, ((0, pad), (0, pad), (0, 0)), mode="constant", constant_values=0.0)


@torch.no_grad() if HAS_TORCH else (lambda f: f)
def _ddim_sample_windows(
    denoiser: "UNetDenoiser2D",
    cond: "torch.Tensor",
    p_mlp_win: "torch.Tensor",
    diff_mode: str,
    sample_steps: int,
    seed: int = 42,
) -> "torch.Tensor":
    denoiser.eval()
    bsz, _, win, _ = cond.shape
    T = denoiser.timesteps
    steps = max(1, int(sample_steps))
    stride = max(1, T // steps)

    gen = torch.Generator(device=cond.device).manual_seed(int(seed))
    x_t = torch.randn((bsz, 1, win, win), device=cond.device, generator=gen, dtype=torch.float32)

    for t_step in range(T, 0, -stride):
        t_batch = torch.full((bsz,), float(t_step), device=cond.device, dtype=torch.float32)
        t_prev = max(0, t_step - stride)

        eps_pred = denoiser(x_t, cond, t_batch)
        ab_t = denoiser.alphas_bar[t_step]
        ab_prev = denoiser.alphas_bar[t_prev]

        sqrt_ab = torch.sqrt(torch.clamp(ab_t, min=1e-8))
        sqrt_1m_ab = torch.sqrt(torch.clamp(1.0 - ab_t, min=1e-8))

        x0_pred = (x_t - sqrt_1m_ab * eps_pred) / sqrt_ab
        if diff_mode == "residual":
            x0_pred = torch.clamp(x0_pred, -1.0, 1.0)
        else:
            x0_pred = torch.clamp(x0_pred, 0.0, 1.0)

        pred_eps = (x_t - sqrt_ab * x0_pred) / sqrt_1m_ab
        x_t = torch.sqrt(ab_prev) * x0_pred + torch.sqrt(torch.clamp(1.0 - ab_prev, min=0.0)) * pred_eps

    if diff_mode == "residual":
        y_pred = torch.clamp(p_mlp_win + x_t, 0.0, 1.0)
    else:
        y_pred = torch.clamp(x_t, 0.0, 1.0)
    return y_pred.squeeze(1)


def _raised_cosine_weight_2d(win: int) -> np.ndarray:
    i = np.arange(win, dtype=np.float64)
    w1 = np.maximum(0.5 * (1.0 - np.cos(2.0 * math.pi * (i + 0.5) / float(win))), 1e-3)
    return np.outer(w1, w1).astype(np.float32)


@torch.no_grad() if HAS_TORCH else (lambda f: f)
def _predict_chrom_ddim(
    denoiser: "UNetDenoiser2D",
    chrom_dict: dict,
    p_mlp_norm: np.ndarray,
    diff_mode: str,
    win_size: int,
    stride: int,
    batch_size: int,
    sample_steps: int,
    device: str,
    seed: int = 42,
) -> np.ndarray:
    """Tile upper triangle of full chromosome with DDIM sampling and raised-cosine overlap blending."""
    n = int(chrom_dict["n"])
    feat_np = chrom_dict["x"][:, :-1]
    act_np = chrom_dict["x"][:, -1]
    pf_np = chrom_dict["pf"]

    if n < win_size:
        feat_np = np.pad(feat_np, ((0, win_size - n), (0, 0)))
        act_np = np.pad(act_np, (0, win_size - n))
        pf_np = _pad_for_grid(pf_np, win_size)
        p_mlp_pad = _pad_for_grid(p_mlp_norm, win_size)
    else:
        p_mlp_pad = p_mlp_norm

    N = feat_np.shape[0]
    starts = list(range(0, max(1, N - win_size + 1), max(1, int(stride))))
    if N > win_size and starts[-1] != N - win_size:
        starts.append(N - win_size)
    coords = [(r, c) for r in starts for c in starts if r <= c]

    feat_t = torch.tensor(feat_np, dtype=torch.float32, device=device)
    act_t = torch.tensor(act_np, dtype=torch.float32, device=device)
    pf_t = torch.tensor(pf_np, dtype=torch.float32, device=device)
    p_mlp_t = torch.tensor(p_mlp_pad, dtype=torch.float32, device=device)
    arw = torch.arange(win_size, device=device)

    w2d = _raised_cosine_weight_2d(win_size)
    acc = np.zeros((N, N), dtype=np.float64)
    wsum = np.zeros((N, N), dtype=np.float64)

    for b in range(0, len(coords), int(batch_size)):
        batch_coords = coords[b : b + int(batch_size)]
        pos = torch.tensor(batch_coords, dtype=torch.long, device=device)
        ii = pos[:, 0, None] + arw[None]
        jj = pos[:, 1, None] + arw[None]
        fi = feat_t[ii]
        fj = feat_t[jj]
        gate = act_t[ii][:, :, None] * act_t[jj][:, None, :]
        pair_1d = torch.sqrt(fi[:, :, None, :] * fj[:, None, :, :] + 1e-12) * gate[..., None]
        pfw = pf_t[ii[:, :, None], jj[:, None, :]]
        p_win = p_mlp_t[ii[:, :, None], jj[:, None, :]][..., None]
        cond = torch.cat([p_win, pair_1d, pfw], dim=-1).permute(0, 3, 1, 2).contiguous()
        p_win_bchw = p_win.permute(0, 3, 1, 2).contiguous()

        pred_wins = _ddim_sample_windows(
            denoiser=denoiser,
            cond=cond,
            p_mlp_win=p_win_bchw,
            diff_mode=diff_mode,
            sample_steps=sample_steps,
            seed=seed,
        ).cpu().numpy()

        for (r, c), pw in zip(batch_coords, pred_wins):
            if r == c:
                pw_sym = 0.5 * (pw + pw.T)
                acc[r : r + win_size, c : c + win_size] += w2d * pw_sym
                wsum[r : r + win_size, c : c + win_size] += w2d
            else:
                acc[r : r + win_size, c : c + win_size] += w2d * pw
                wsum[r : r + win_size, c : c + win_size] += w2d
                acc[c : c + win_size, r : r + win_size] += w2d.T * pw.T
                wsum[c : c + win_size, r : r + win_size] += w2d.T

    pred = (acc / np.maximum(wsum, 1e-8))[:n, :n]
    pred = 0.5 * (pred + pred.T)
    return np.clip(pred, 0.0, 1.0).astype(np.float32)


def _train_diffusion(
    args,
    dataset: dict,
    dev_data: Dict[str, dict],
    priors_norm: Dict[str, np.ndarray],
    train_dir: str,
    device: str,
) -> str:
    raw_data = dataset["chrom_data"]
    splits = dataset["splits"]
    train_chroms = list(splits["train"])
    val_chroms = list(splits["val"])

    n_feat = len(dataset["feature_names"])
    n_pf = (1 if dataset["has_pair_features"] else 0) + 1
    cond_ch = 1 + n_feat + n_pf
    use_bf16 = supports_bf16(device)

    denoiser = UNetDenoiser2D(
        cond_ch=cond_ch,
        base_ch=args.unetBaseCh,
        dropout=args.unetDropout,
        timesteps=args.timesteps,
        use_bf16=use_bf16,
        device=device,
    ).to(device)
    denoiser_ema = copy.deepcopy(denoiser).eval().requires_grad_(False)

    print(
        f"[STAGE 2: Diffusion ({args.diffMode})] U-Net {sum(p.numel() for p in denoiser.parameters()) / 1e6:.3f}M params | "
        f"cond_ch={cond_ch} (1 P_mlp + {n_feat} 1D_pair + {n_pf} pf)",
        flush=True,
    )

    p_mlp_dev = {
        ch: torch.tensor(priors_norm[ch], dtype=torch.float32, device=device)
        for ch in dataset["all_chroms"]
    }

    opt = torch.optim.AdamW(denoiser.parameters(), lr=float(args.diffLr), weight_decay=float(args.weightDecay))
    rng = np.random.default_rng(int(args.seed))
    arw = torch.arange(int(args.winSize), device=device)
    best_path = os.path.join(train_dir, "best_denoiser.pt")
    last_path = os.path.join(train_dir, "last_denoiser.pt")
    log_path = os.path.join(train_dir, "train_log.jsonl")

    torch.save(denoiser_ema.state_dict(), best_path)
    best_score = -1e9
    bad = 0
    t0 = time.time()

    for ep in range(1, int(args.diffEpochs) + 1):
        denoiser.train()
        ep_losses, ep_noise, ep_x0, ep_bg = [], [], [], []

        for ch in rng.permutation(train_chroms):
            d = dev_data[ch]
            n = d["n"]
            pos = _sample_train_windows(n, int(args.winSize), int(args.windowsPerChrom), args.diagFrac, device, rng)
            cond, ii, jj = _build_chrom_window_cond(d, p_mlp_dev[ch], pos, arw)
            y_win = d["y"][ii[:, :, None], jj[:, None, :]][:, None]
            p_win = cond[:, 0:1]

            if args.diffMode == "residual":
                x0_all = torch.clamp(y_win - p_win, -1.0, 1.0)
            else:
                x0_all = y_win

            bsz = max(1, int(args.batchSize))
            for s_idx in range(0, cond.shape[0], bsz):
                c_b = cond[s_idx : s_idx + bsz]
                y_b = y_win[s_idx : s_idx + bsz]
                p_b = p_win[s_idx : s_idx + bsz]
                x0_b = x0_all[s_idx : s_idx + bsz]

                t_int = torch.randint(1, denoiser.timesteps + 1, (c_b.shape[0],), device=device)
                ab_t = denoiser.alphas_bar[t_int][:, None, None, None]
                sqrt_ab = torch.sqrt(torch.clamp(ab_t, min=1e-8))
                sqrt_1m_ab = torch.sqrt(torch.clamp(1.0 - ab_t, min=1e-8))

                eps = torch.randn_like(x0_b)
                noisy = sqrt_ab * x0_b + sqrt_1m_ab * eps
                eps_pred = denoiser(noisy, c_b, t_int)

                fg = (y_b > 1e-5).float()
                w = 1.0 + float(args.fgWeight) * fg + float(args.peakWeight) * torch.clamp(y_b, 0.0, 1.0)
                noise_loss = (w * (eps - eps_pred) ** 2).mean()

                x0_raw = (noisy - sqrt_1m_ab * eps_pred) / sqrt_ab
                if args.diffMode == "residual":
                    x0_clip = torch.clamp(x0_raw, -1.0, 1.0)
                    x0_eff = x0_clip + float(args.leakyClipSlope) * (x0_raw - x0_clip.detach())
                    y_pred = p_b + x0_eff
                else:
                    x0_clip = torch.clamp(x0_raw, 0.0, 1.0)
                    y_pred = x0_clip + float(args.leakyClipSlope) * (x0_raw - x0_clip.detach())

                x0_loss = (ab_t * w * (y_b - y_pred) ** 2).mean()
                bg_l1 = (ab_t * (1.0 - fg) * torch.abs(y_pred)).mean()
                loss = noise_loss + float(args.x0Weight) * x0_loss + float(args.bgL1Weight) * bg_l1

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(denoiser.parameters(), 1.0)
                opt.step()

                with torch.no_grad():
                    for pe, pp in zip(denoiser_ema.parameters(), denoiser.parameters()):
                        pe.lerp_(pp, 1.0 - float(args.emaDecay))

                ep_losses.append(float(loss.item()))
                ep_noise.append(float(noise_loss.item()))
                ep_x0.append(float(x0_loss.item()))
                ep_bg.append(float(bg_l1.item()))

        if ep % max(1, int(args.valEvery)) == 0 or ep == int(args.diffEpochs):
            band_rs, mses, auprcs = [], [], []
            for vc in val_chroms:
                pred_v = _predict_chrom_ddim(
                    denoiser=denoiser_ema,
                    chrom_dict=raw_data[vc],
                    p_mlp_norm=priors_norm[vc],
                    diff_mode=args.diffMode,
                    win_size=int(args.winSize),
                    stride=int(args.predictStride),
                    batch_size=int(args.predictBatchSize),
                    sample_steps=int(args.sampleSteps),
                    device=device,
                    seed=int(args.seed),
                )
                gt_v = raw_data[vc]["y"]
                ii, jj = np.triu_indices(len(gt_v))
                bm = (jj - ii) < int(args.winSize)
                band_rs.append(_safe_pearson_np(gt_v[ii[bm], jj[bm]], pred_v[ii[bm], jj[bm]]))
                mses.append(float(np.mean((gt_v[ii[bm], jj[bm]] - pred_v[ii[bm], jj[bm]]) ** 2)))
                auprcs.append(_average_precision_np(gt_v[ii] > 0, pred_v[ii]))

            val_r = float(np.nanmean(band_rs)) if np.any(np.isfinite(band_rs)) else -1.0
            val_mse = float(np.mean(mses))
            val_auprc = float(np.nanmean(auprcs)) if np.any(np.isfinite(auprcs)) else float("nan")
            improved = val_r > best_score
            if improved:
                best_score = val_r
                bad = 0
                torch.save(denoiser_ema.state_dict(), best_path)
            else:
                bad += 1
            torch.save(denoiser_ema.state_dict(), last_path)

            rec = {
                "stage": "diffusion",
                "epoch": ep,
                "train_loss": float(np.mean(ep_losses)),
                "noise_loss": float(np.mean(ep_noise)),
                "x0_loss": float(np.mean(ep_x0)),
                "bg_l1": float(np.mean(ep_bg)),
                "val_band_pearson": val_r,
                "val_mse": val_mse,
                "val_auprc": val_auprc,
            }
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(
                f"[DIFF:{args.diffMode}] epoch {ep:4d} | loss {rec['train_loss']:.4f} "
                f"(noise {rec['noise_loss']:.4f} x0 {rec['x0_loss']:.4f}) | "
                f"val band_r {val_r:.4f} val AUPRC {val_auprc:.4f} MSE {val_mse:.5f}"
                f"{' | best' if improved else ''} | {(time.time() - t0) / 60.0:.1f} min",
                flush=True,
            )
            if ep >= int(args.minEpochs) and bad >= int(args.patience):
                print(f"[DIFF] Early stopping at epoch {ep}.", flush=True)
                break

    return best_path


# ---------------------------------------------------------------------------
# Metadata, Prediction & CLI
# ---------------------------------------------------------------------------
def _save_metadata(args, dataset: dict, train_dir: str):
    os.makedirs(train_dir, exist_ok=True)
    exp = {
        "MODEL": f"pair_mlp_diffusion_{args.diffMode}",
        "DIFF_MODE": str(args.diffMode),
        "SPECIES": str(args.species),
        "BIN_SIZE": int(args.binSize),
        "FEATURE_SET": dataset["eff_feature_set"],
        "EXCLUDE_FEATURES": dataset["eff_exclude_features"],
        "FEATURES": dataset["feature_names"],
        "USE_PAIR_FEATURES": dataset["has_pair_features"],
        "PAIR_SCALE": dataset["pair_scale"],
        "TARGET_NORM": str(args.targetNorm),
        "GLOBAL_HI": dataset["global_hi"],
        "MAX_N": int(dataset["max_n"]),
        "SEED": int(args.seed),
        "OOF_FOLDS": int(args.oofFolds),
        "PAIR_EPOCHS": int(args.pairEpochs),
        "DIFF_EPOCHS": int(args.diffEpochs),
        "WIN_SIZE": int(args.winSize),
        "UNET_BASE_CH": int(args.unetBaseCh),
        "TIMESTEPS": int(args.timesteps),
        "SAMPLE_STEPS": int(args.sampleSteps),
        "created_at": datetime.utcnow().isoformat(),
    }
    with open(os.path.join(train_dir, "experiment.json"), "w", encoding="utf-8") as fh:
        json.dump(exp, fh, indent=2)
    with open(os.path.join(train_dir, "hicgan_metadata.pkl"), "wb") as fh:
        pickle.dump(exp, fh)


def parse_arguments(args=None):
    p = argparse.ArgumentParser(description="Two-Stage PyTorch PairMLP + Conditional Residual DDPM/DDIM Runner")
    p.add_argument("--mode", choices=["train", "predict", "all"], default="all")
    p.add_argument("--species", type=str, default="human")
    p.add_argument("--dataDir", "-d", type=str, default="data/human/250kb/rna_gt")
    p.add_argument("--featurePackDir", "-fp", type=str, default="data/human/250kb/feature_pack")
    p.add_argument("--splitFile", "-sf", type=str, default="data/human/splits.txt")
    p.add_argument("--binSize", "-b", type=utils.parseBinSize, default=250000)
    p.add_argument("--outputFolder", "-o", type=str, default="output_models/pairmlp_diffusion")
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

    # Stage 1: PairMLP OOF Prior
    p.add_argument("--oofFolds", type=int, default=4)
    p.add_argument("--pairEpochs", type=int, default=150)
    p.add_argument("--pairLr", type=float, default=3e-4)
    p.add_argument("--pairWarmupEpochs", type=int, default=10)
    p.add_argument("--pairValEvery", type=int, default=10)
    p.add_argument("--pairPatience", type=int, default=10)
    p.add_argument("--pairMinEpochs", type=int, default=40)
    p.add_argument("--dModel", type=int, default=128)
    p.add_argument("--pairDim", type=int, default=64)
    p.add_argument("--pairHidden", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--posWeight", type=float, default=16.0)
    p.add_argument("--rowChunk", type=int, default=256)
    p.add_argument("--weightDecay", type=float, default=0.01)

    # Stage 2: Conditional Residual DDPM / DDIM
    p.add_argument("--diffMode", choices=["residual", "direct"], default="residual")
    p.add_argument("--winSize", type=int, default=64)
    p.add_argument("--diffEpochs", type=int, default=100)
    p.add_argument("--windowsPerChrom", type=int, default=48)
    p.add_argument("--batchSize", type=int, default=16)
    p.add_argument("--diffLr", type=float, default=2e-4)
    p.add_argument("--unetBaseCh", type=int, default=48)
    p.add_argument("--unetDropout", type=float, default=0.1)
    p.add_argument("--timesteps", type=int, default=1000)
    p.add_argument("--sampleSteps", type=int, default=25)
    p.add_argument("--predictStride", type=int, default=32)
    p.add_argument("--predictBatchSize", type=int, default=32)
    p.add_argument("--fgWeight", type=float, default=3.0)
    p.add_argument("--peakWeight", type=float, default=2.0)
    p.add_argument("--x0Weight", type=float, default=0.5)
    p.add_argument("--bgL1Weight", type=float, default=1.0)
    p.add_argument("--leakyClipSlope", type=float, default=0.25)
    p.add_argument("--emaDecay", type=float, default=0.995)
    p.add_argument("--valEvery", type=int, default=10)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--minEpochs", type=int, default=20)
    p.add_argument("--diagFrac", type=float, default=0.5)
    return p.parse_args(args)


def main(argv=None) -> dict:
    args = parse_arguments(argv)
    _seed_everything(int(args.seed))

    out_root = os.path.abspath(args.outputFolder)
    prior_root = os.path.join(out_root, "pair_mlp_prior")
    train_dir = os.path.join(out_root, "train_run")
    predict_dir = os.path.join(out_root, "predict_run")

    if args.dryRun:
        eff_fset, eff_excl = resolve_feature_selection(args.featureSet, args.excludeFeatures)
        splits = utils.parseSplitFile(args.splitFile)
        fp_info = featurePack.describe_feature_pack(
            args.featurePackDir,
            pFeatureSet=eff_fset,
            pIncludeIndicators=bool(args.includeIndicators),
            pExcludeFeatures=eff_excl,
        )
        dry = {
            "dry_run": True,
            "torch_available": HAS_TORCH,
            "torch_version": getattr(torch, "__version__", None) if HAS_TORCH else None,
            "diffMode": args.diffMode,
            "oofFolds": int(args.oofFolds),
            "species": args.species,
            "binSize": int(args.binSize),
            "featureSet": eff_fset,
            "excludeFeatures": eff_excl,
            "selectedFeatureCount": len(fp_info["selected_features"]),
            "selectedFeatures": fp_info["selected_features"],
            "hasPairFeatures": bool(args.usePairFeatures) and bool(fp_info.get("has_pair_features")),
            "splits": {k: len(v) for k, v in splits.items()},
            "priorDir": prior_root,
            "trainDir": train_dir,
            "predictDir": predict_dir,
        }
        print(json.dumps(dry, indent=2))
        return dry

    _require_torch()
    device = resolve_device(args.device)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(
        f"[PAIRMLP+DIFF] diffMode={args.diffMode} | oofFolds={args.oofFolds} | "
        f"device={device} | bf16={supports_bf16(device)} | torch={torch.__version__}",
        flush=True,
    )

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(predict_dir, exist_ok=True)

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
        is_predict_only=(args.mode == "predict"),
    )
    dev_data = _to_device_tensors(dataset["chrom_data"], device=device)

    priors_norm = _build_oof_pair_mlp_priors(args, dataset, dev_data, prior_root=prior_root, device=device)

    if args.mode in ("train", "all"):
        best_ckpt = os.path.join(train_dir, "best_denoiser.pt")
        if args.skipExisting and os.path.isfile(best_ckpt):
            print(f"[SKIP-EXISTING] Diffusion checkpoint exists: {best_ckpt}", flush=True)
        else:
            _save_metadata(args, dataset, train_dir)
            _train_diffusion(args, dataset, dev_data, priors_norm, train_dir=train_dir, device=device)

    pred_summary = None
    if args.mode in ("predict", "all"):
        target_chroms = dataset["all_chroms"] if args.split == "all" else list(dataset["splits"].get(args.split, []))
        npz_dir = os.path.join(predict_dir, "npz_matrices")
        all_exist = bool(target_chroms) and all(os.path.isfile(os.path.join(npz_dir, f"chr{c}.npz")) for c in target_chroms)
        if args.skipExisting and all_exist:
            print(f"[SKIP-EXISTING] Diffusion predictions exist in: {npz_dir}", flush=True)
        else:
            ckpt = os.path.join(train_dir, "best_denoiser.pt")
            if not os.path.isfile(ckpt):
                ckpt = os.path.join(train_dir, "last_denoiser.pt")
            if not os.path.isfile(ckpt):
                raise FileNotFoundError(f"No trained denoiser checkpoint in {train_dir}")

            n_feat = len(dataset["feature_names"])
            n_pf = (1 if dataset["has_pair_features"] else 0) + 1
            denoiser = UNetDenoiser2D(
                cond_ch=1 + n_feat + n_pf,
                base_ch=args.unetBaseCh,
                dropout=args.unetDropout,
                timesteps=args.timesteps,
                use_bf16=supports_bf16(device),
                device=device,
            ).to(device)
            denoiser.load_state_dict(_safe_torch_load(ckpt, map_location=device))
            denoiser.eval()

            preds_raw = {}
            summary_rows = []
            for ch in target_chroms:
                pred_norm = _predict_chrom_ddim(
                    denoiser=denoiser,
                    chrom_dict=dataset["chrom_data"][ch],
                    p_mlp_norm=priors_norm[ch],
                    diff_mode=args.diffMode,
                    win_size=int(args.winSize),
                    stride=int(args.predictStride),
                    batch_size=int(args.predictBatchSize),
                    sample_steps=int(args.sampleSteps),
                    device=device,
                    seed=int(args.seed),
                )
                hi = dataset["per_chrom_hi"].get(ch, dataset["global_hi"])
                preds_raw[ch] = denormalize_prediction(pred_norm, args.targetNorm, hi)
                iu = np.triu_indices(dataset["chrom_data"][ch]["n"])
                auprc = _average_precision_np(dataset["chrom_data"][ch]["y"][iu] > 0, pred_norm[iu])
                summary_rows.append({"chrom": f"chr{ch}", "n_bins": int(dataset["chrom_data"][ch]["n"]), "auprc_norm": auprc})
                print(f"[PREDICT:PAIRMLP+DIFF] chr{ch} | AUPRC={auprc:.4f}", flush=True)

            _save_npz_predictions(preds_raw, target_chroms, npz_dir)
            pred_summary = {
                "diffMode": args.diffMode,
                "checkpoint": ckpt,
                "npz_dir": npz_dir,
                "chromosomes": summary_rows,
            }
            with open(os.path.join(predict_dir, "predict_summary.json"), "w", encoding="utf-8") as fh:
                json.dump(pred_summary, fh, indent=2)

    return {
        "prior_dir": prior_root,
        "train_dir": train_dir,
        "predict_dir": predict_dir,
        "predict_summary": pred_summary,
    }


if __name__ == "__main__":
    main()
