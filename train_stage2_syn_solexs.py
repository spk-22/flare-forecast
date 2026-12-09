"""
train_stage2_syn_solexs.py -- Stage 2: 2.9-Year Synthetic SoLEXS Adaptation for BDHv2.

Loads `checkpoints/bdh_stage1_goes.pt`, swaps the MultiScaleCausalConvStem via
`model.replace_input_stem(len(SOLEXS_FEATURE_COLS), alert_threshold_log10=math.log10(750.0))`,
and adapts BDHv2 onto `synthetic_solexs_60m_dualhead.parquet` using:
  - Focal BCE Loss (gamma=1.5) on alert_head
  - Huber Loss on peak_head (0.5)
  - Focal BCE Loss (gamma=1.5) on auxiliary physical flare head (target_max_solexs_60m >= 750, weight=0.3)
  - L1 Sparsity regularization (0.05)

Training phases:
  - Warmup (2 epochs, lr=3e-4): freeze BDH core & heads; train ONLY `input_stem`.
  - Full Adaptation (12 epochs, lr=5e-5): unfreeze all layers with CosineAnnealingLR.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from model_bdh import BDHConfig, BDHv2
from train_stage1_goes import (
    CHECKPOINTS_DIR,
    LOOKBACK_BINS,
    SequenceWindowDataset,
    apply_standardizer,
    build_contiguous_window_indices,
    evaluate_predictions,
    fit_standardizer,
    resolve_device,
    run_inference,
    set_seed,
    train_one_epoch,
)

ROOT = Path(__file__).resolve().parent
SYN_PARQUET = ROOT / "synthetic_solexs_60m_dualhead.parquet"
SOLEXS_ALERT_FLUX = 750.0

SOLEXS_FEATURE_COLS = [
    "sample_count",
    "solexs_mean",
    "solexs_max",
    "solexs_std",
    "solexs_median",
    "solexs_p95",
    "has_flare_event_bin",
    "log10_solexs_mean",
    "log10_solexs_max",
    "bg_mean_2h",
    "bg_median_2h",
    "roll_max_2h",
    "roll_std_2h",
    "mean_to_bg_ratio_2h",
    "peak_to_bg_ratio_2h",
    "p95_to_bg_ratio_2h",
    "zscore_2h",
    "slope_mean_2h",
    "slope_max_2h",
    "slope_log10_max_2h",
    "current_flare_class_num",
]


def set_requires_grad(module: torch.nn.Module, flag: bool) -> None:
    for p in module.parameters():
        p.requires_grad = flag


def split_segments_chronological(df: pd.DataFrame, val_frac: float = 0.20) -> tuple[np.ndarray, np.ndarray]:
    """Split contiguous segment_ids chronologically without breaking any segment."""
    seg_counts = df.groupby("segment_id", sort=True)["bin_ts"].count()
    cum = seg_counts.cumsum()
    cutoff_rows = int(len(df) * (1.0 - val_frac))
    train_segs = set(cum[cum <= cutoff_rows].index.tolist())
    if not train_segs:
        train_segs = {int(seg_counts.index[0])}
    val_segs = set(seg_counts.index.tolist()) - train_segs
    if not val_segs:
        last_seg = int(seg_counts.index[-1])
        train_segs.discard(last_seg)
        val_segs = {last_seg}
    return np.array(sorted(train_segs)), np.array(sorted(val_segs))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 2: Synthetic SoLEXS Adaptation for BDHv2")
    p.add_argument("--stage1-ckpt", type=Path, default=CHECKPOINTS_DIR / "bdh_stage1_goes.pt")
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--adapt-epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--warmup-lr", type=float, default=3e-4)
    p.add_argument("--adapt-lr", type=float, default=5e-5)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--peak-loss-weight", type=float, default=0.5)
    p.add_argument("--aux-loss-weight", type=float, default=0.3)
    p.add_argument("--sparsity-weight", type=float, default=0.05)
    p.add_argument("--focal-gamma", type=float, default=1.5)
    p.add_argument("--val-frac", type=float, default=0.20)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[Stage 2] Loading synthetic dataset from {SYN_PARQUET}...")
    df = pd.read_parquet(SYN_PARQUET).sort_values("bin_ts").reset_index(drop=True)
    print(f"[Stage 2] Loaded {len(df):,} rows across {df['segment_id'].nunique()} segments | Using {len(SOLEXS_FEATURE_COLS)} causal features")

    train_segs, val_segs = split_segments_chronological(df, val_frac=args.val_frac)
    end_indices = build_contiguous_window_indices(df, lookback=LOOKBACK_BINS, stride=1)
    seg_arr = df["segment_id"].to_numpy(dtype=np.int64)
    train_idx = end_indices[np.isin(seg_arr[end_indices], train_segs)]
    val_idx = end_indices[np.isin(seg_arr[end_indices], val_segs)]

    raw_features = df[SOLEXS_FEATURE_COLS].to_numpy(dtype=np.float32)
    scaler_mean, scaler_std = fit_standardizer(raw_features, train_idx)
    scaled_features = apply_standardizer(raw_features, scaler_mean, scaler_std)

    y_alert = df["target_flare_alert_60m"].to_numpy(dtype=np.float32)
    y_peak = df["target_log10_peak_60m"].to_numpy(dtype=np.float32)
    y_aux = (df["target_max_solexs_60m"].to_numpy(dtype=np.float32) >= SOLEXS_ALERT_FLUX).astype(np.float32)

    train_ds = SequenceWindowDataset(scaled_features, train_idx, y_alert, y_peak, y_aux, LOOKBACK_BINS)
    val_ds = SequenceWindowDataset(scaled_features, val_idx, y_alert, y_peak, y_aux, LOOKBACK_BINS)

    train_pos = float(y_alert[train_idx].mean())
    aux_pos = float(y_aux[train_idx].mean())
    pos_weight = min(8.0, (1.0 - train_pos) / max(train_pos, 1e-4))
    aux_pos_weight = min(10.0, (1.0 - aux_pos) / max(aux_pos, 1e-4))
    print(
        f"[Stage 2] Train segments={len(train_segs)} windows={len(train_ds):,} (pos={100*train_pos:.2f}%, aux_pos={100*aux_pos:.2f}%) | "
        f"Val segments={len(val_segs)} windows={len(val_ds):,} | Device: {device}"
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    ckpt = torch.load(args.stage1_ckpt, map_location=device, weights_only=False)
    cfg = BDHConfig(**ckpt["config"])
    model = BDHv2(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.replace_input_stem(len(SOLEXS_FEATURE_COLS), alert_threshold_log10=math.log10(SOLEXS_ALERT_FLUX))
    print(f"[Stage 2] Loaded Stage 1 core from {args.stage1_ckpt}; swapped MultiScaleCausalConvStem to F={len(SOLEXS_FEATURE_COLS)}")

    history: list[dict] = []
    best_score = -1.0
    out_ckpt = CHECKPOINTS_DIR / "bdh_stage2_syn_solexs.pt"

    # --- Phase 1: Warmup (Input Stem Only) ---
    if args.warmup_epochs > 0:
        print(f"\n[Stage 2 - Warmup] Training ONLY input_stem for {args.warmup_epochs} epochs at lr={args.warmup_lr}")
        set_requires_grad(model.blocks, False)
        set_requires_grad(model.ln_final, False)
        set_requires_grad(model.peak_head, False)
        set_requires_grad(model.alert_head, False)
        set_requires_grad(model.aux_phys_head, False)
        set_requires_grad(model.input_stem, True)

        opt_warm = torch.optim.AdamW(model.input_stem.parameters(), lr=args.warmup_lr, weight_decay=args.weight_decay)
        for ep in range(1, args.warmup_epochs + 1):
            t0 = time.time()
            tr_loss = train_one_epoch(
                model, train_loader, opt_warm, device,
                pos_weight_val=pos_weight,
                aux_pos_weight_val=aux_pos_weight,
                peak_loss_weight=args.peak_loss_weight,
                aux_loss_weight=args.aux_loss_weight,
                sparsity_weight=args.sparsity_weight,
                focal_gamma=args.focal_gamma,
            )
            val_loss, ya_val, yp_val, probs_val, ppreds_val, mean_fr = run_inference(
                model, val_loader, device,
                pos_weight_val=pos_weight,
                aux_pos_weight_val=aux_pos_weight,
                peak_loss_weight=args.peak_loss_weight,
                aux_loss_weight=args.aux_loss_weight,
                sparsity_weight=args.sparsity_weight,
                focal_gamma=args.focal_gamma,
            )
            m = evaluate_predictions(ya_val, yp_val, probs_val, ppreds_val)
            elapsed = time.time() - t0
            row = {
                "phase": "warmup_stem",
                "epoch": ep,
                "lr": float(args.warmup_lr),
                "train_loss": float(tr_loss),
                "val_loss": float(val_loss),
                "val_roc_auc": m["roc_auc"],
                "val_pr_auc": m["pr_auc"],
                "val_accuracy": m["accuracy"],
                "val_precision": m["precision"],
                "val_recall": m["recall"],
                "val_tss": m["tss"],
                "val_hss": m["hss"],
                "val_threshold": m["threshold"],
                "val_peak_rmse": m["peak_rmse"],
                "mean_firing_rate": float(mean_fr),
                "seconds": float(elapsed),
            }
            history.append(row)
            print(
                f"Warmup {ep:02d}/{args.warmup_epochs:02d} ({elapsed:.1f}s) | "
                f"TrainLoss={tr_loss:.4f} ValLoss={val_loss:.4f} | "
                f"ROC={m['roc_auc']:.4f} PR={m['pr_auc']:.4f} TSS={m['tss']:.4f} HSS={m['hss']:.4f} RMSE={m['peak_rmse']:.4f}"
            )

    # --- Phase 2: Full Adaptation ---
    print(f"\n[Stage 2 - Adaptation] Unfreezing full BDHv2 for {args.adapt_epochs} epochs at lr={args.adapt_lr}")
    set_requires_grad(model, True)
    opt_adapt = torch.optim.AdamW(model.parameters(), lr=args.adapt_lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_adapt, T_max=max(1, args.adapt_epochs), eta_min=args.adapt_lr * 0.05)

    for ep in range(1, args.adapt_epochs + 1):
        t0 = time.time()
        tr_loss = train_one_epoch(
            model, train_loader, opt_adapt, device,
            pos_weight_val=pos_weight,
            aux_pos_weight_val=aux_pos_weight,
            peak_loss_weight=args.peak_loss_weight,
            aux_loss_weight=args.aux_loss_weight,
            sparsity_weight=args.sparsity_weight,
            focal_gamma=args.focal_gamma,
        )
        sched.step()
        val_loss, ya_val, yp_val, probs_val, ppreds_val, mean_fr = run_inference(
            model, val_loader, device,
            pos_weight_val=pos_weight,
            aux_pos_weight_val=aux_pos_weight,
            peak_loss_weight=args.peak_loss_weight,
            aux_loss_weight=args.aux_loss_weight,
            sparsity_weight=args.sparsity_weight,
            focal_gamma=args.focal_gamma,
        )
        m = evaluate_predictions(ya_val, yp_val, probs_val, ppreds_val)
        elapsed = time.time() - t0
        row = {
            "phase": "full_adapt",
            "epoch": ep,
            "lr": float(opt_adapt.param_groups[0]["lr"]),
            "train_loss": float(tr_loss),
            "val_loss": float(val_loss),
            "val_roc_auc": m["roc_auc"],
            "val_pr_auc": m["pr_auc"],
            "val_accuracy": m["accuracy"],
            "val_precision": m["precision"],
            "val_recall": m["recall"],
            "val_tss": m["tss"],
            "val_hss": m["hss"],
            "val_threshold": m["threshold"],
            "val_peak_rmse": m["peak_rmse"],
            "mean_firing_rate": float(mean_fr),
            "seconds": float(elapsed),
        }
        history.append(row)
        print(
            f"Adapt  {ep:02d}/{args.adapt_epochs:02d} ({elapsed:.1f}s) | "
            f"TrainLoss={tr_loss:.4f} ValLoss={val_loss:.4f} | "
            f"ROC={m['roc_auc']:.4f} PR={m['pr_auc']:.4f} TSS={m['tss']:.4f} HSS={m['hss']:.4f} "
            f"Acc={100*m['accuracy']:.1f}% P={100*m['precision']:.1f}% R={100*m['recall']:.1f}% "
            f"RMSE={m['peak_rmse']:.4f} Firing={100*mean_fr:.1f}%"
        )

        score = m["pr_auc"] if not math.isnan(m["pr_auc"]) else -val_loss
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "stage": 2,
                    "epoch": ep,
                    "config": dataclasses.asdict(model.config),
                    "feature_cols": SOLEXS_FEATURE_COLS,
                    "scaler_mean": scaler_mean,
                    "scaler_std": scaler_std,
                    "best_threshold": m["threshold"],
                    "val_metrics": row,
                    "model_state_dict": model.state_dict(),
                },
                out_ckpt,
            )

    with open(CHECKPOINTS_DIR / "stage2_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "stage": "Stage 2: 2.9-Year Synthetic SoLEXS Adaptation (BDHv2)",
                "checkpoint": str(out_ckpt),
                "best_val_pr_auc": best_score,
                "train_segments": train_segs.tolist(),
                "val_segments": val_segs.tolist(),
                "history": history,
            },
            f,
            indent=2,
        )
    print(f"[Stage 2] Saved best checkpoint to {out_ckpt} and metrics to {CHECKPOINTS_DIR / 'stage2_metrics.json'}")


if __name__ == "__main__":
    main()
