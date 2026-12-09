"""
train.py -- Train SolarBDH v2 on 5-minute GOES-R bars (T=144) with:
  - Natural chronological data distribution (NO WeightedRandomSampler)
  - SmoothL1Loss(beta=0.25) on max_flux_next_6h
  - Calibrated BCEWithLogitsLoss(pos_weight=3.5) on binary M/X flare alert
  - Gaussian feature noise augmentation (std=0.03) during training
  - AdamW (lr=3e-4, weight_decay=1e-2) + linear warmup + cosine annealing LR
  - Joint Hybrid Prediction Score: 0.6 * prob_alert + 0.4 * prob_flux
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from solar_bdh import SolarBDH, SolarBDHConfig

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data_goes_processed"
MODELS_DIR = ROOT / "models"
LOOKBACK = 144


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GOESBarWindowDataset(Dataset):
    """Zero-copy window slicer over standardized 5-min bars (N_bars, F)."""

    def __init__(
        self,
        features: np.ndarray,
        starts: np.ndarray,
        y_flux: np.ndarray,
        y_flare: np.ndarray,
    ):
        self.features = features
        self.starts = starts
        self.y_flux = y_flux.astype(np.float32)
        self.y_flare = y_flare.astype(np.float32)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s = int(self.starts[idx])
        x = torch.from_numpy(self.features[s : s + LOOKBACK].copy())
        yf = torch.tensor(self.y_flux[idx], dtype=torch.float32)
        yl = torch.tensor(self.y_flare[idx], dtype=torch.float32)
        return x, yf, yl


def compute_tss_hss(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    tpr = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    tss = tpr - fpr
    denom = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    hss = (2.0 * (tp * tn - fn * fp) / denom) if denom > 0 else 0.0
    return float(tss), float(hss)


def tune_thresholds(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    best_tss, best_tau_tss, best_hss_at_tss = -1.0, 0.5, 0.0
    best_hss, best_tau_hss, best_tss_at_hss = -1.0, 0.5, 0.0
    for tau in np.linspace(0.05, 0.95, 91):
        pred = (scores >= tau).astype(np.int32)
        tss, hss = compute_tss_hss(y_true, pred)
        if tss > best_tss:
            best_tss = tss
            best_tau_tss = float(tau)
            best_hss_at_tss = hss
        if hss > best_hss:
            best_hss = hss
            best_tau_hss = float(tau)
            best_tss_at_hss = tss
    return {
        "tau_tss": best_tau_tss,
        "tss": best_tss,
        "hss_at_tss": best_hss_at_tss,
        "tau_hss": best_tau_hss,
        "hss": best_hss,
        "tss_at_hss": best_tss_at_hss,
    }


def compute_hybrid_score(alert_logit: torch.Tensor, flux_pred: torch.Tensor) -> torch.Tensor:
    prob_alert = torch.sigmoid(alert_logit)
    prob_flux = torch.sigmoid((flux_pred - (-5.0)) * 4.0)
    return 0.6 * prob_alert + 0.4 * prob_flux


@torch.no_grad()
def run_eval(
    model: SolarBDH,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> dict[str, np.ndarray]:
    model.eval()
    flux_preds, prob_alerts, prob_fluxes, hybrids = [], [], [], []
    y_flux_all, y_flare_all = [], []

    for xb, yf, yl in loader:
        xb = xb.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            fp, logit = model(xb)
        fp_f = fp.float()
        logit_f = logit.float()
        pa = torch.sigmoid(logit_f)
        pf = torch.sigmoid((fp_f - (-5.0)) * 4.0)
        hyb = 0.6 * pa + 0.4 * pf

        flux_preds.append(fp_f.cpu().numpy())
        prob_alerts.append(pa.cpu().numpy())
        prob_fluxes.append(pf.cpu().numpy())
        hybrids.append(hyb.cpu().numpy())
        y_flux_all.append(yf.numpy())
        y_flare_all.append(yl.numpy())

    return {
        "flux_pred": np.concatenate(flux_preds),
        "prob_alert": np.concatenate(prob_alerts),
        "prob_flux": np.concatenate(prob_fluxes),
        "hybrid_score": np.concatenate(hybrids),
        "y_flux": np.concatenate(y_flux_all),
        "y_flare": np.concatenate(y_flare_all).astype(np.int32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SolarBDH v2 on 5-min GOES-R bars.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-stride", type=int, default=4,
                        help="Uniform subsample stride on train windows per pass (1 = full 204k)")
    parser.add_argument("--val-stride", type=int, default=20,
                        help="Uniform chronological stride on 2024 val windows (1 = full 90k)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--pos-weight", type=float, default=3.5)
    parser.add_argument("--lambda-alert", type=float, default=1.0)
    parser.add_argument("--noise-std", type=float, default=0.03)
    parser.add_argument("--num-threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(args.num_threads)
    use_amp = device.type == "cuda"
    print(f"[Train v2] Device={device} | AMP={use_amp} | CPU threads={torch.get_num_threads()}")

    features = np.load(DATA_DIR / "features.npy")
    win = np.load(DATA_DIR / "windows.npz")

    tr_all_starts = win["train_starts"]
    tr_all_yf = win["train_y_flux"]
    tr_all_yl = win["train_y_flare"]

    va_idx = np.arange(0, len(win["val_starts"]), max(1, args.val_stride))
    va_starts = win["val_starts"][va_idx]
    va_yf = win["val_y_flux"][va_idx]
    va_yl = win["val_y_flare"][va_idx]

    val_ds = GOESBarWindowDataset(features, va_starts, va_yf, va_yl)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False)

    stride_t = max(1, args.train_stride)
    n_epoch_tr = len(np.arange(0, len(tr_all_starts), stride_t))
    print(
        f"[Train v2] Full Train={len(tr_all_starts):,} ({int(tr_all_yl.sum()):,}+, {100*tr_all_yl.mean():.2f}%) | "
        f"Per-Epoch Rotating Subset={n_epoch_tr:,} (stride={stride_t}) | "
        f"Val={len(val_ds):,} ({int(va_yl.sum()):,}+, {100*va_yl.mean():.2f}%) | "
        f"Features={features.shape[1]}"
    )

    config = SolarBDHConfig(
        num_features=features.shape[1],
        n_layer=3,
        n_embd=96,
        n_head=4,
        mlp_internal_dim_multiplier=24,
        dropout=0.25,
        block_size=LOOKBACK,
    )
    model = SolarBDH(config).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model v2] SolarBDH params={n_params:,} | config={dataclasses.asdict(config)}")

    flux_loss_fn = nn.SmoothL1Loss(beta=0.25)
    alert_loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([args.pos_weight], device=device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    batches_per_epoch = math.ceil(n_epoch_tr / args.batch_size)
    total_steps = args.epochs * batches_per_epoch
    warmup_steps = max(1, int(0.08 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(1e-5 / args.lr, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_score = -1.0
    best_ckpt_path = MODELS_DIR / "solar_bdh_v2_best.pt"
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        offset = (epoch - 1) % stride_t
        tr_idx = np.arange(offset, len(tr_all_starts), stride_t)
        train_ds = GOESBarWindowDataset(
            features, tr_all_starts[tr_idx], tr_all_yf[tr_idx], tr_all_yl[tr_idx]
        )
        # Natural chronological distribution (NO WeightedRandomSampler)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)

        model.train()
        total_loss, total_flux_l, total_alert_l, n_batches = 0.0, 0.0, 0.0, 0

        for xb, yf, yl in train_loader:
            xb, yf, yl = xb.to(device), yf.to(device), yl.to(device)
            if args.noise_std > 0:
                xb = xb + args.noise_std * torch.randn_like(xb)

            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                flux_pred, alert_logit = model(xb)
                l_flux = flux_loss_fn(flux_pred, yf)
                l_alert = alert_loss_fn(alert_logit, yl)
                loss = l_flux + args.lambda_alert * l_alert

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_loss += float(loss.item())
            total_flux_l += float(l_flux.item())
            total_alert_l += float(l_alert.item())
            n_batches += 1
            if n_batches % 50 == 0 or n_batches == len(train_loader):
                print(
                    f"  [E{epoch:02d}] batch {n_batches}/{len(train_loader)} "
                    f"avg_loss={total_loss/n_batches:.4f} ({time.time()-t0:.0f}s)",
                    flush=True,
                )

        val_out = run_eval(model, val_loader, device, use_amp)
        val_rmse = float(np.sqrt(np.mean((val_out["flux_pred"] - val_out["y_flux"]) ** 2)))
        val_roc = float(roc_auc_score(val_out["y_flare"], val_out["hybrid_score"]))
        val_pr = float(average_precision_score(val_out["y_flare"], val_out["hybrid_score"]))
        th = tune_thresholds(val_out["y_flare"], val_out["hybrid_score"])

        dt = time.time() - t0
        rec = {
            "epoch": epoch,
            "train_loss": round(total_loss / max(1, n_batches), 4),
            "train_smoothl1": round(total_flux_l / max(1, n_batches), 4),
            "train_bce": round(total_alert_l / max(1, n_batches), 4),
            "val_rmse": round(val_rmse, 4),
            "val_roc_auc": round(val_roc, 4),
            "val_pr_auc": round(val_pr, 4),
            "val_tss": round(th["tss"], 4),
            "val_hss_at_tss": round(th["hss_at_tss"], 4),
            "val_tau_tss": round(th["tau_tss"], 3),
            "val_hss": round(th["hss"], 4),
            "val_tau_hss": round(th["tau_hss"], 3),
            "seconds": round(dt, 1),
        }
        history.append(rec)
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({dt:.1f}s) | "
            f"Loss={rec['train_loss']:.4f} (L1={rec['train_smoothl1']:.4f}, BCE={rec['train_bce']:.4f}) | "
            f"Val RMSE={val_rmse:.4f} | ROC={val_roc:.4f} | PR={val_pr:.4f} | "
            f"TSS={th['tss']:.4f} (tau={th['tau_tss']:.2f}) | HSS={th['hss']:.4f}",
            flush=True,
        )

        sel_score = 0.4 * th["tss"] + 0.3 * val_roc + 0.3 * val_pr
        if sel_score > best_score:
            best_score = sel_score
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": dataclasses.asdict(config),
                    "tau_tss": th["tau_tss"],
                    "tau_hss": th["tau_hss"],
                    "epoch": epoch,
                    "val_metrics": rec,
                },
                best_ckpt_path,
            )

    with open(MODELS_DIR / "solar_bdh_v2_train_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"\n[Done] Best v2 checkpoint saved to {best_ckpt_path}")


if __name__ == "__main__":
    main()
