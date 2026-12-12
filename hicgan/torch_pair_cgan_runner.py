"""
Two-stage PyTorch runner:
  Stage 1: K-fold Out-of-Fold (OOF) `PairMLP` (16x weighted BCE) producing zero-leakage
           prior probability matrices `P_mlp` (or reusing cached priors via `--reusePriorDir`).
  Stage 2: Zero-Init Residual (or Direct) 2D U-Net + Conditional PatchGAN Discriminator
           trained on GPU-resident 64x64 windows conditioned on [P_mlp, sqrt(f_i*f_j), kmer7, dist].

Zero TensorFlow imports: reuses `hicgan.lib.featurePack`, `hicgan.lib.utils`,
`hicgan.torch_pair_runner`, and `hicgan.torch_pair_diffusion_runner` helpers.
"""

import argparse
import copy
import json
import os
import pickle
import shutil
import time
from datetime import datetime
from typing import Dict, Optional, Tuple

import numpy as np

from .lib import featurePack, utils
from .torch_pair_diffusion_runner import (
    _build_chrom_window_cond,
    _build_oof_pair_mlp_priors,
    _pad_for_grid,
    _raised_cosine_weight_2d,
    _sample_train_windows,
    _save_npz_predictions,
)
from .torch_pair_runner import (
    HAS_TORCH,
    _average_precision_np,
    _require_torch,
    _safe_pearson_np,
    _safe_torch_load,
    _seed_everything,
    _to_device_tensors,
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
else:  # pragma: no cover
    torch = None
    nn = None
    F = None


# ---------------------------------------------------------------------------
# Stage 2 PyTorch Models: Zero-Init Residual U-Net + PatchGAN Discriminator
# ---------------------------------------------------------------------------
if HAS_TORCH:

    def _gn(ch: int) -> "nn.GroupNorm":
        g = min(8, ch)
        while ch % g != 0 and g > 1:
            g -= 1
        return nn.GroupNorm(g, ch)

    class ResidualUNetGenerator(nn.Module):
        """
        2D Conditional U-Net Generator (64 -> 32 -> 16 -> 8 -> 16 -> 32 -> 64).
        In `residual` mode, final 1x1 conv is zero-initialized so at step 0
        delta == 0 and y_pred == P_mlp identically.
        """

        def __init__(
            self,
            cond_ch: int,
            base_ch: int = 48,
            dropout: float = 0.2,
            mode: str = "residual",
            max_delta: float = 1.0,
            use_bf16: bool = False,
            device: str = "cpu",
        ):
            super().__init__()
            self.mode = str(mode)
            self.max_delta = float(max_delta)
            self.use_bf16 = bool(use_bf16)
            self.device_type = "cuda" if str(device).startswith("cuda") else "cpu"

            c1, c2, c3 = int(base_ch), 2 * int(base_ch), 4 * int(base_ch)

            # Encoder
            self.enc1 = nn.Sequential(
                nn.Conv2d(int(cond_ch), c1, 3, padding=1),
                _gn(c1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(c1, c1, 3, padding=1),
                _gn(c1),
                nn.LeakyReLU(0.2, inplace=True),
            )
            self.down1 = nn.Sequential(
                nn.Conv2d(c1, c2, 4, stride=2, padding=1),
                _gn(c2),
                nn.LeakyReLU(0.2, inplace=True),
            )
            self.down2 = nn.Sequential(
                nn.Conv2d(c2, c3, 4, stride=2, padding=1),
                _gn(c3),
                nn.LeakyReLU(0.2, inplace=True),
            )
            self.down3 = nn.Sequential(
                nn.Conv2d(c3, c3, 4, stride=2, padding=1),
                _gn(c3),
                nn.LeakyReLU(0.2, inplace=True),
            )

            # Bottleneck (8x8)
            self.bot = nn.Sequential(
                nn.Conv2d(c3, c3, 3, padding=1),
                _gn(c3),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Dropout2d(float(dropout)) if dropout > 0 else nn.Identity(),
                nn.Conv2d(c3, c3, 3, padding=1),
                _gn(c3),
                nn.LeakyReLU(0.2, inplace=True),
            )

            # Decoder
            self.up3 = nn.Sequential(
                nn.Conv2d(c3, c3, 3, padding=1),
                _gn(c3),
                nn.ReLU(inplace=True),
            )
            self.dec3 = nn.Sequential(
                nn.Conv2d(c3 + c3, c3, 3, padding=1),
                _gn(c3),
                nn.ReLU(inplace=True),
                nn.Dropout2d(float(dropout)) if dropout > 0 else nn.Identity(),
            )
            self.up2 = nn.Sequential(
                nn.Conv2d(c3, c2, 3, padding=1),
                _gn(c2),
                nn.ReLU(inplace=True),
            )
            self.dec2 = nn.Sequential(
                nn.Conv2d(c2 + c2, c2, 3, padding=1),
                _gn(c2),
                nn.ReLU(inplace=True),
            )
            self.up1 = nn.Sequential(
                nn.Conv2d(c2, c1, 3, padding=1),
                _gn(c1),
                nn.ReLU(inplace=True),
            )
            self.dec1 = nn.Sequential(
                nn.Conv2d(c1 + c1, c1, 3, padding=1),
                _gn(c1),
                nn.ReLU(inplace=True),
            )

            self.out_fuse = nn.Sequential(
                nn.Conv2d(c1 + int(cond_ch), c1, 3, padding=1),
                _gn(c1),
                nn.LeakyReLU(0.2, inplace=True),
            )
            self.out_conv = nn.Conv2d(c1, 1, 1)
            if self.mode == "residual":
                nn.init.zeros_(self.out_conv.weight)
                if self.out_conv.bias is not None:
                    nn.init.zeros_(self.out_conv.bias)

        def forward(
            self,
            cond: "torch.Tensor",
            p_mlp_win: "torch.Tensor",
        ) -> Tuple["torch.Tensor", "torch.Tensor"]:
            with torch.amp.autocast(device_type=self.device_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                e1 = self.enc1(cond)
                e2 = self.down1(e1)
                e3 = self.down2(e2)
                b = self.bot(self.down3(e3))

                d3 = self.up3(F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False))
                d3 = self.dec3(torch.cat([d3, e3], dim=1))
                d2 = self.up2(F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False))
                d2 = self.dec2(torch.cat([d2, e2], dim=1))
                d1 = self.up1(F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False))
                d1 = self.dec1(torch.cat([d1, e1], dim=1))

                fused = self.out_fuse(torch.cat([d1, cond.to(d1.dtype)], dim=1))
                raw = self.out_conv(fused)

            raw_f = raw.float()
            p_f = p_mlp_win.float()
            if self.mode == "residual":
                delta = self.max_delta * torch.tanh(raw_f)
                y_pred = torch.clamp(p_f + delta, 0.0, 1.0)
                return y_pred, delta
            y_pred = torch.sigmoid(raw_f)
            return y_pred, y_pred - p_f

    class PatchGANDiscriminator(nn.Module):
        """Conditional 64x64 -> 8x8 PatchGAN discriminator."""

        def __init__(self, in_ch: int, base_ch: int = 48):
            super().__init__()
            c1, c2, c3 = int(base_ch), 2 * int(base_ch), 4 * int(base_ch)
            self.net = nn.Sequential(
                nn.Conv2d(int(in_ch), c1, 4, stride=2, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(c1, c2, 4, stride=2, padding=1),
                _gn(c2),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(c2, c3, 4, stride=2, padding=1),
                _gn(c3),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(c3, c3, 4, stride=1, padding=1),
                _gn(c3),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(c3, 1, 3, stride=1, padding=1),
            )

        def forward(self, target_or_pred: "torch.Tensor", cond: "torch.Tensor") -> "torch.Tensor":
            return self.net(torch.cat([target_or_pred, cond], dim=1))


# ---------------------------------------------------------------------------
# Stage 1 Reuse Helper & Stage 2 cGAN Training / Prediction
# ---------------------------------------------------------------------------
def _resolve_or_build_priors(
    args,
    dataset: dict,
    dev_data: Dict[str, dict],
    prior_root: str,
    device: str,
) -> Dict[str, np.ndarray]:
    all_chroms = dataset["all_chroms"]
    test_chroms = list(dataset["splits"]["test"])

    if args.reusePriorDir:
        cand_dirs = [
            args.reusePriorDir,
            os.path.join(args.reusePriorDir, "priors_norm"),
            os.path.join(args.reusePriorDir, "pair_mlp_prior", "priors_norm"),
        ]
        found_priors = next(
            (d for d in cand_dirs if os.path.isdir(d) and all(os.path.isfile(os.path.join(d, f"chr{c}.npy")) for c in all_chroms)),
            None,
        )
        if found_priors is not None:
            print(f"[STAGE 1: Reuse] Loading cached PairMLP OOF priors from: {found_priors}", flush=True)
            priors_norm = {c: np.load(os.path.join(found_priors, f"chr{c}.npy")).astype(np.float32) for c in all_chroms}

            # Ensure Saf PairMLP test npz exists under prior_root for direct comparison
            local_priors_dir = os.path.join(prior_root, "priors_norm")
            local_npz_dir = os.path.join(prior_root, "predict_run", "npz_matrices")
            os.makedirs(local_priors_dir, exist_ok=True)
            for c in all_chroms:
                dst = os.path.join(local_priors_dir, f"chr{c}.npy")
                if not os.path.isfile(dst):
                    np.save(dst, priors_norm[c])
            if not all(os.path.isfile(os.path.join(local_npz_dir, f"chr{c}.npz")) for c in test_chroms):
                test_raw = {
                    ch: denormalize_prediction(
                        priors_norm[ch],
                        args.targetNorm,
                        dataset["per_chrom_hi"].get(ch, dataset["global_hi"]),
                    )
                    for ch in test_chroms
                }
                _save_npz_predictions(test_raw, test_chroms, local_npz_dir)
            return priors_norm
        print(f"[WARN] --reusePriorDir={args.reusePriorDir!r} incomplete/missing; falling back to OOF training.", flush=True)

    return _build_oof_pair_mlp_priors(args, dataset, dev_data, prior_root=prior_root, device=device)


@torch.no_grad() if HAS_TORCH else (lambda f: f)
def _predict_chrom_cgan(
    gen: "ResidualUNetGenerator",
    chrom_dict: dict,
    p_mlp_norm: np.ndarray,
    win_size: int,
    stride: int,
    batch_size: int,
    device: str,
) -> np.ndarray:
    """Single-pass raised-cosine full-chromosome prediction over upper triangle."""
    gen.eval()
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

        pred_wins, _ = gen(cond, p_win_bchw)
        pred_np = pred_wins.squeeze(1).cpu().numpy()

        for (r, c), pw in zip(batch_coords, pred_np):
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


def _train_cgan(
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

    G = ResidualUNetGenerator(
        cond_ch=cond_ch,
        base_ch=args.unetBaseCh,
        dropout=args.unetDropout,
        mode=args.cganMode,
        max_delta=args.maxDelta,
        use_bf16=use_bf16,
        device=device,
    ).to(device)
    D = PatchGANDiscriminator(in_ch=1 + cond_ch, base_ch=args.unetBaseCh).to(device)
    G_ema = copy.deepcopy(G).eval().requires_grad_(False)

    print(
        f"[STAGE 2: cGAN ({args.cganMode})] G {sum(p.numel() for p in G.parameters()) / 1e6:.3f}M | "
        f"D {sum(p.numel() for p in D.parameters()) / 1e6:.3f}M params | cond_ch={cond_ch}",
        flush=True,
    )

    p_mlp_dev = {
        ch: torch.tensor(priors_norm[ch], dtype=torch.float32, device=device)
        for ch in dataset["all_chroms"]
    }

    optG = torch.optim.AdamW(G.parameters(), lr=float(args.lrG), betas=(0.5, 0.999), weight_decay=float(args.weightDecay))
    optD = torch.optim.AdamW(D.parameters(), lr=float(args.lrD), betas=(0.5, 0.999), weight_decay=float(args.weightDecay))

    rng = np.random.default_rng(int(args.seed))
    arw = torch.arange(int(args.winSize), device=device)
    best_path = os.path.join(train_dir, "best_generator.pt")
    last_path = os.path.join(train_dir, "last_generator.pt")
    log_path = os.path.join(train_dir, "train_log.jsonl")

    # Baseline val metrics at epoch 0 (exact P_mlp when residual zero-init!)
    init_band_r = []
    for vc in val_chroms:
        pv0 = _predict_chrom_cgan(G_ema, raw_data[vc], priors_norm[vc], args.winSize, args.predictStride, args.predictBatchSize, device)
        gt_v = raw_data[vc]["y"]
        ii, jj = np.triu_indices(len(gt_v))
        bm = (jj - ii) < int(args.winSize)
        init_band_r.append(_safe_pearson_np(gt_v[ii[bm], jj[bm]], pv0[ii[bm], jj[bm]]))
    best_score = float(np.nanmean(init_band_r)) if np.any(np.isfinite(init_band_r)) else -1e9
    torch.save(G_ema.state_dict(), best_path)
    print(f"[STAGE 2: cGAN] Epoch 0 (init) val band_r={best_score:.4f}", flush=True)

    bad = 0
    t0 = time.time()

    for ep in range(1, int(args.cganEpochs) + 1):
        G.train()
        D.train()
        ep_l1, ep_bg, ep_bce, ep_adv, ep_d, ep_delta = [], [], [], [], [], []

        for ch in rng.permutation(train_chroms):
            d = dev_data[ch]
            n = d["n"]
            pos = _sample_train_windows(n, int(args.winSize), int(args.windowsPerChrom), args.diagFrac, device, rng)
            cond, ii, jj = _build_chrom_window_cond(d, p_mlp_dev[ch], pos, arw)
            y_win = d["y"][ii[:, :, None], jj[:, None, :]][:, None]
            p_win = cond[:, 0:1]

            bsz = max(1, int(args.batchSize))
            for s_idx in range(0, cond.shape[0], bsz):
                c_b = cond[s_idx : s_idx + bsz]
                y_b = y_win[s_idx : s_idx + bsz]
                p_b = p_win[s_idx : s_idx + bsz]

                # --- Discriminator step ---
                with torch.no_grad():
                    fake_b, _ = G(c_b, p_b)
                d_real = D(y_b, c_b)
                d_fake = D(fake_b.detach(), c_b)
                loss_d = 0.5 * (F.softplus(-d_real).mean() + F.softplus(d_fake).mean())
                if float(args.r1Weight) > 0.0:
                    eps = 0.01
                    r1_fd = ((D(y_b + eps * torch.randn_like(y_b), c_b) - d_real) ** 2).mean() / (eps ** 2)
                    loss_d = loss_d + float(args.r1Weight) * r1_fd

                optD.zero_grad(set_to_none=True)
                loss_d.backward()
                nn.utils.clip_grad_norm_(D.parameters(), 1.0)
                optD.step()

                # --- Generator step ---
                D.requires_grad_(False)
                y_pred, delta = G(c_b, p_b)
                d_gen = D(y_pred, c_b)
                D.requires_grad_(True)

                fg = (y_b > 1e-5).float()
                pix_w = 1.0 + float(args.fgWeight) * fg * (1.0 + 2.0 * torch.clamp(y_b, 0.0, 1.0))
                l1_loss = (pix_w * torch.abs(y_b - y_pred)).mean()
                bg_l1 = ((1.0 - fg) * torch.abs(y_pred)).mean()
                delta_reg = (delta ** 2).mean()

                bce_w = 1.0 + (float(args.posWeight) - 1.0) * fg
                yp_clip = torch.clamp(y_pred, 1e-5, 1.0 - 1e-5)
                bce_raw = -(y_b * torch.log(yp_clip) + (1.0 - y_b) * torch.log(1.0 - yp_clip))
                bce_anchor = (bce_w * bce_raw).mean()

                adv_loss = F.softplus(-d_gen).mean()

                loss_g = (
                    float(args.pixelWeight) * (l1_loss + float(args.bgL1Weight) * bg_l1)
                    + float(args.bceWeight) * bce_anchor
                    + float(args.deltaRegWeight) * delta_reg
                    + float(args.advWeight) * adv_loss
                )

                optG.zero_grad(set_to_none=True)
                loss_g.backward()
                nn.utils.clip_grad_norm_(G.parameters(), 1.0)
                optG.step()

                with torch.no_grad():
                    for pe, pp in zip(G_ema.parameters(), G.parameters()):
                        pe.lerp_(pp, 1.0 - float(args.emaDecay))

                ep_l1.append(float(l1_loss.item()))
                ep_bg.append(float(bg_l1.item()))
                ep_bce.append(float(bce_anchor.item()))
                ep_adv.append(float(adv_loss.item()))
                ep_d.append(float(loss_d.item()))
                ep_delta.append(float(delta.abs().mean().item()))

        if ep % max(1, int(args.valEvery)) == 0 or ep == int(args.cganEpochs):
            band_rs, maes, auprcs = [], [], []
            for vc in val_chroms:
                pv = _predict_chrom_cgan(G_ema, raw_data[vc], priors_norm[vc], args.winSize, args.predictStride, args.predictBatchSize, device)
                gt_v = raw_data[vc]["y"]
                ii, jj = np.triu_indices(len(gt_v))
                bm = (jj - ii) < int(args.winSize)
                band_rs.append(_safe_pearson_np(gt_v[ii[bm], jj[bm]], pv[ii[bm], jj[bm]]))
                maes.append(float(np.mean(np.abs(gt_v[ii[bm], jj[bm]] - pv[ii[bm], jj[bm]]))))
                auprcs.append(_average_precision_np(gt_v[ii] > 0, pv[ii]))

            val_r = float(np.nanmean(band_rs)) if np.any(np.isfinite(band_rs)) else -1.0
            val_mae = float(np.mean(maes))
            val_auprc = float(np.nanmean(auprcs)) if np.any(np.isfinite(auprcs)) else float("nan")
            improved = val_r > best_score
            if improved:
                best_score = val_r
                bad = 0
                torch.save(G_ema.state_dict(), best_path)
            else:
                bad += 1
            torch.save(G_ema.state_dict(), last_path)

            rec = {
                "stage": "cgan",
                "epoch": ep,
                "l1_loss": float(np.mean(ep_l1)),
                "bg_l1": float(np.mean(ep_bg)),
                "bce_anchor": float(np.mean(ep_bce)),
                "adv_loss": float(np.mean(ep_adv)),
                "d_loss": float(np.mean(ep_d)),
                "mean_abs_delta": float(np.mean(ep_delta)),
                "val_band_pearson": val_r,
                "val_mae": val_mae,
                "val_auprc": val_auprc,
            }
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(
                f"[cGAN:{args.cganMode}] epoch {ep:4d} | L1 {rec['l1_loss']:.4f} bg {rec['bg_l1']:.4f} "
                f"adv {rec['adv_loss']:.3f} |Δ| {rec['mean_abs_delta']:.4f} | "
                f"val band_r {val_r:.4f} AUPRC {val_auprc:.4f} MAE {val_mae:.5f}"
                f"{' | best' if improved else ''} | {(time.time() - t0) / 60.0:.1f} min",
                flush=True,
            )
            if ep >= int(args.minEpochs) and bad >= int(args.patience):
                print(f"[cGAN] Early stopping at epoch {ep}.", flush=True)
                break

    return best_path


def _save_metadata(args, dataset: dict, train_dir: str):
    os.makedirs(train_dir, exist_ok=True)
    exp = {
        "MODEL": f"pair_mlp_cgan_{args.cganMode}",
        "CGAN_MODE": str(args.cganMode),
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
        "CGAN_EPOCHS": int(args.cganEpochs),
        "WIN_SIZE": int(args.winSize),
        "UNET_BASE_CH": int(args.unetBaseCh),
        "created_at": datetime.utcnow().isoformat(),
    }
    with open(os.path.join(train_dir, "experiment.json"), "w", encoding="utf-8") as fh:
        json.dump(exp, fh, indent=2)
    with open(os.path.join(train_dir, "hicgan_metadata.pkl"), "wb") as fh:
        pickle.dump(exp, fh)


def parse_arguments(args=None):
    p = argparse.ArgumentParser(description="Two-Stage PyTorch PairMLP + Zero-Init Residual cGAN Runner")
    p.add_argument("--mode", choices=["train", "predict", "all"], default="all")
    p.add_argument("--species", type=str, default="human")
    p.add_argument("--dataDir", "-d", type=str, default="data/human/250kb/rna_gt")
    p.add_argument("--featurePackDir", "-fp", type=str, default="data/human/250kb/feature_pack")
    p.add_argument("--splitFile", "-sf", type=str, default="data/human/splits.txt")
    p.add_argument("--binSize", "-b", type=utils.parseBinSize, default=250000)
    p.add_argument("--outputFolder", "-o", type=str, default="output_models/pairmlp_cgan")
    p.add_argument("--reusePriorDir", type=str, default="")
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

    # Stage 2: Zero-Init Residual cGAN
    p.add_argument("--cganMode", choices=["residual", "direct"], default="residual")
    p.add_argument("--winSize", type=int, default=64)
    p.add_argument("--cganEpochs", type=int, default=80)
    p.add_argument("--windowsPerChrom", type=int, default=48)
    p.add_argument("--batchSize", type=int, default=16)
    p.add_argument("--lrG", type=float, default=1e-4)
    p.add_argument("--lrD", type=float, default=5e-5)
    p.add_argument("--unetBaseCh", type=int, default=48)
    p.add_argument("--unetDropout", type=float, default=0.2)
    p.add_argument("--maxDelta", type=float, default=1.0)
    p.add_argument("--predictStride", type=int, default=32)
    p.add_argument("--predictBatchSize", type=int, default=32)
    p.add_argument("--pixelWeight", type=float, default=10.0)
    p.add_argument("--fgWeight", type=float, default=2.5)
    p.add_argument("--bgL1Weight", type=float, default=0.5)
    p.add_argument("--bceWeight", type=float, default=0.2)
    p.add_argument("--deltaRegWeight", type=float, default=0.05)
    p.add_argument("--advWeight", type=float, default=0.02)
    p.add_argument("--r1Weight", type=float, default=0.1)
    p.add_argument("--emaDecay", type=float, default=0.99)
    p.add_argument("--valEvery", type=int, default=5)
    p.add_argument("--patience", type=int, default=8)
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
            "cganMode": args.cganMode,
            "oofFolds": int(args.oofFolds),
            "reusePriorDir": args.reusePriorDir or None,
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
        f"[PAIRMLP+cGAN] cganMode={args.cganMode} | oofFolds={args.oofFolds} | "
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

    priors_norm = _resolve_or_build_priors(args, dataset, dev_data, prior_root=prior_root, device=device)

    if args.mode in ("train", "all"):
        best_ckpt = os.path.join(train_dir, "best_generator.pt")
        if args.skipExisting and os.path.isfile(best_ckpt):
            print(f"[SKIP-EXISTING] cGAN checkpoint exists: {best_ckpt}", flush=True)
        else:
            _save_metadata(args, dataset, train_dir)
            _train_cgan(args, dataset, dev_data, priors_norm, train_dir=train_dir, device=device)

    pred_summary = None
    if args.mode in ("predict", "all"):
        target_chroms = dataset["all_chroms"] if args.split == "all" else list(dataset["splits"].get(args.split, []))
        npz_dir = os.path.join(predict_dir, "npz_matrices")
        all_exist = bool(target_chroms) and all(os.path.isfile(os.path.join(npz_dir, f"chr{c}.npz")) for c in target_chroms)
        if args.skipExisting and all_exist:
            print(f"[SKIP-EXISTING] cGAN predictions exist in: {npz_dir}", flush=True)
        else:
            ckpt = os.path.join(train_dir, "best_generator.pt")
            if not os.path.isfile(ckpt):
                ckpt = os.path.join(train_dir, "last_generator.pt")
            if not os.path.isfile(ckpt):
                raise FileNotFoundError(f"No trained generator checkpoint in {train_dir}")

            n_feat = len(dataset["feature_names"])
            n_pf = (1 if dataset["has_pair_features"] else 0) + 1
            G = ResidualUNetGenerator(
                cond_ch=1 + n_feat + n_pf,
                base_ch=args.unetBaseCh,
                dropout=args.unetDropout,
                mode=args.cganMode,
                max_delta=args.maxDelta,
                use_bf16=supports_bf16(device),
                device=device,
            ).to(device)
            G.load_state_dict(_safe_torch_load(ckpt, map_location=device))
            G.eval()

            preds_raw = {}
            summary_rows = []
            for ch in target_chroms:
                pred_norm = _predict_chrom_cgan(
                    gen=G,
                    chrom_dict=dataset["chrom_data"][ch],
                    p_mlp_norm=priors_norm[ch],
                    win_size=int(args.winSize),
                    stride=int(args.predictStride),
                    batch_size=int(args.predictBatchSize),
                    device=device,
                )
                hi = dataset["per_chrom_hi"].get(ch, dataset["global_hi"])
                preds_raw[ch] = denormalize_prediction(pred_norm, args.targetNorm, hi)
                iu = np.triu_indices(dataset["chrom_data"][ch]["n"])
                auprc = _average_precision_np(dataset["chrom_data"][ch]["y"][iu] > 0, pred_norm[iu])
                summary_rows.append({"chrom": f"chr{ch}", "n_bins": int(dataset["chrom_data"][ch]["n"]), "auprc_norm": auprc})
                print(f"[PREDICT:PAIRMLP+cGAN] chr{ch} | AUPRC={auprc:.4f}", flush=True)

            _save_npz_predictions(preds_raw, target_chroms, npz_dir)
            pred_summary = {
                "cganMode": args.cganMode,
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
