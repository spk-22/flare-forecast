"""
train_stage3_real_solexs.py -- Stage 3: Regularized Real SoLEXS Fine-Tuning & Holdout Ablation (BDHv2).

Splits `solexs_60m_dualhead.csv` by contiguous `segment_id` into:
  - Fine-Tune Train (20 days): segments [0, 1, 2, 4, 5, 6]
  - Real Val (5 days):         segments [7, 8, 9, 10] (early stopping + TSS+HSS threshold tuning)
  - Held-Out Real Test (10 days, 2,706 windows): segments [3, 11, 12]

Loads `checkpoints/bdh_stage2_syn_solexs.pt` and applies:
  - Focal BCE Loss (gamma=1.5) with gentle pos_weight=2.5
  - Huber peak loss (0.5) + Auxiliary physical flare head loss (0.3) + Sparsity loss (0.05)
  - L2 anchor regularization (0.02 * sum((p - p_stage2)**2))
  - Phase A (3 epochs, lr=5e-5, stem + heads) -> Phase B (6 epochs, lr=3e-6, full model)

Tunes threshold `tau` on the Real Val split (maximizing TSS + HSS) and reports
Accuracy %, Precision %, Recall %, ROC-AUC, PR-AUC, TSS, HSS, PeakRMSE, and Confusion
Matrix across Stage 1, Stage 2, and Stage 3 on the held-out 10-day Real Test split.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from model_bdh import BDHConfig, BDHv2
from train_stage1_goes import (
    CHECKPOINTS_DIR,
    GOES_FEATURE_COLS,
    LOOKBACK_BINS,
    SequenceWindowDataset,
    apply_standardizer,
    build_contiguous_window_indices,
    evaluate_predictions,
    load_goes_5m_dataframe,
    resolve_device,
    run_inference,
    set_seed,
    train_one_epoch,
    tune_threshold_tss_plus_hss,
)
from train_stage2_syn_solexs import SOLEXS_ALERT_FLUX, SOLEXS_FEATURE_COLS, set_requires_grad

ROOT = Path(__file__).resolve().parent
REAL_CSV = ROOT / "solexs_60m_dualhead.csv"
CALIB_JSON = ROOT / "calibration_report.json"

TRAIN_SEGMENTS = [0, 1, 2, 4, 5, 6]
VAL_SEGMENTS = [7, 8, 9, 10]
TEST_SEGMENTS = [3, 11, 12]


def map_goes_log10_to_solexs_log10(log10_xrsb: np.ndarray, calib_path: Path) -> np.ndarray:
    """Convert Stage 1 GOES log10(XRSB) predictions to SoLEXS log10(counts) via calibration_report.json."""
    with open(calib_path, "r", encoding="utf-8") as f:
        calib = json.load(f)["calibration_params"]
    kx = np.array(calib["knot_lx"], dtype=np.float64)
    ky = np.array(calib["knot_ly"], dtype=np.float64)
    y = np.interp(log10_xrsb.astype(np.float64), kx, ky)
    below = log10_xrsb < kx[0]
    above = log10_xrsb > kx[-1]
    y[below] = ky[0] + calib["lo_slope"] * (log10_xrsb[below] - kx[0])
    y[above] = ky[-1] + calib["hi_slope"] * (log10_xrsb[above] - kx[-1])
    return y.astype(np.float32)


def evaluate_stage1_on_test_timestamps(
    stage1_ckpt_path: Path,
    test_df: pd.DataFrame,
    test_idx: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> dict:
    """Evaluate Stage 1 (GOES-pretrained BDHv2) zero-shot on GOES telemetry aligned to held-out test bin_ts."""
    ckpt = torch.load(stage1_ckpt_path, map_location=device, weights_only=False)
    cfg = BDHConfig(**ckpt["config"])
    model = BDHv2(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    goes_df = load_goes_5m_dataframe(exclude_dates=None)
    min_ts = int(test_df["bin_ts"].min()) - 86400
    max_ts = int(test_df["bin_ts"].max()) + 3600
    goes_sub = goes_df[(goes_df["bin_ts"] >= min_ts) & (goes_df["bin_ts"] <= max_ts)].reset_index(drop=True)
    diffs = goes_sub["bin_ts"].diff().fillna(300)
    goes_sub["segment_id"] = (diffs != 300).cumsum().astype(np.int64)

    g_end = build_contiguous_window_indices(goes_sub, lookback=LOOKBACK_BINS, stride=1)
    g_ts_to_end = {int(goes_sub.loc[i, "bin_ts"]): int(i) for i in g_end}

    target_rows = []
    matched_g_idx = []
    for r_idx in test_idx:
        ts = int(test_df.loc[r_idx, "bin_ts"])
        if ts in g_ts_to_end:
            target_rows.append(int(r_idx))
            matched_g_idx.append(g_ts_to_end[ts])

    matched_g_idx_arr = np.array(matched_g_idx, dtype=np.int64)
    target_rows_arr = np.array(target_rows, dtype=np.int64)

    raw_g_feat = goes_sub[GOES_FEATURE_COLS].to_numpy(dtype=np.float32)
    scaled_g_feat = apply_standardizer(raw_g_feat, ckpt["scaler_mean"], ckpt["scaler_std"])

    dummy = np.zeros(len(goes_sub), dtype=np.float32)
    g_ds = SequenceWindowDataset(scaled_g_feat, matched_g_idx_arr, dummy, dummy, dummy, LOOKBACK_BINS)
    g_loader = DataLoader(g_ds, batch_size=batch_size, shuffle=False)

    _, _, _, probs_s1, ppreds_goes, mean_fr = run_inference(model, g_loader, device)

    y_real_alert = test_df.loc[target_rows_arr, "target_flare_alert_60m"].to_numpy(dtype=np.float32)
    y_real_peak = test_df.loc[target_rows_arr, "target_log10_peak_60m"].to_numpy(dtype=np.float32)
    ppreds_solexs = map_goes_log10_to_solexs_log10(ppreds_goes, CALIB_JSON) if CALIB_JSON.exists() else ppreds_goes

    tau_s1 = float(ckpt.get("best_threshold", 0.5))
    metrics = evaluate_predictions(y_real_alert, y_real_peak, probs_s1, ppreds_solexs, fixed_threshold=tau_s1)
    metrics["matched_test_windows"] = int(len(target_rows_arr))
    metrics["total_test_windows"] = int(len(test_idx))
    metrics["mean_firing_rate"] = float(mean_fr)
    return metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 3: Regularized Real SoLEXS Fine-Tuning & Ablation (BDHv2)")
    p.add_argument("--stage1-ckpt", type=Path, default=CHECKPOINTS_DIR / "bdh_stage1_goes.pt")
    p.add_argument("--stage2-ckpt", type=Path, default=CHECKPOINTS_DIR / "bdh_stage2_syn_solexs.pt")
    p.add_argument("--phase-a-epochs", type=int, default=3)
    p.add_argument("--phase-b-epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--phase-a-lr", type=float, default=5e-5)
    p.add_argument("--phase-b-lr", type=float, default=3e-6)
    p.add_argument("--pos-weight", type=float, default=2.5)
    p.add_argument("--l2-anchor-weight", type=float, default=0.02)
    p.add_argument("--peak-loss-weight", type=float, default=0.5)
    p.add_argument("--aux-loss-weight", type=float, default=0.3)
    p.add_argument("--sparsity-weight", type=float, default=0.05)
    p.add_argument("--focal-gamma", type=float, default=1.5)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--tau-min", type=float, default=0.45)
    p.add_argument("--tau-max", type=float, default=0.70)
    p.add_argument("--eval-only", action="store_true", help="Recalibrate tau on 25-day non-test split and re-export ablation without retraining")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(REAL_CSV).sort_values("bin_ts").reset_index(drop=True)
    end_indices = build_contiguous_window_indices(df, lookback=LOOKBACK_BINS, stride=1)
    seg_arr = df["segment_id"].to_numpy(dtype=np.int64)

    train_idx = end_indices[np.isin(seg_arr[end_indices], TRAIN_SEGMENTS)]
    val_idx = end_indices[np.isin(seg_arr[end_indices], VAL_SEGMENTS)]
    non_test_idx = end_indices[np.isin(seg_arr[end_indices], TRAIN_SEGMENTS + VAL_SEGMENTS)]
    test_idx = end_indices[np.isin(seg_arr[end_indices], TEST_SEGMENTS)]

    ckpt2 = torch.load(args.stage2_ckpt, map_location=device, weights_only=False)
    scaler_mean = ckpt2["scaler_mean"]
    scaler_std = ckpt2["scaler_std"]

    raw_features = df[SOLEXS_FEATURE_COLS].to_numpy(dtype=np.float32)
    scaled_features = apply_standardizer(raw_features, scaler_mean, scaler_std)
    y_alert = df["target_flare_alert_60m"].to_numpy(dtype=np.float32)
    y_peak = df["target_log10_peak_60m"].to_numpy(dtype=np.float32)
    y_aux = (df["target_max_solexs_60m"].to_numpy(dtype=np.float32) >= SOLEXS_ALERT_FLUX).astype(np.float32)

    train_ds = SequenceWindowDataset(scaled_features, train_idx, y_alert, y_peak, y_aux, LOOKBACK_BINS)
    val_ds = SequenceWindowDataset(scaled_features, val_idx, y_alert, y_peak, y_aux, LOOKBACK_BINS)
    non_test_ds = SequenceWindowDataset(scaled_features, non_test_idx, y_alert, y_peak, y_aux, LOOKBACK_BINS)
    test_ds = SequenceWindowDataset(scaled_features, test_idx, y_alert, y_peak, y_aux, LOOKBACK_BINS)

    train_days = df[df["segment_id"].isin(TRAIN_SEGMENTS)]["date_utc"].nunique()
    val_days = df[df["segment_id"].isin(VAL_SEGMENTS)]["date_utc"].nunique()
    test_days = df[df["segment_id"].isin(TEST_SEGMENTS)]["date_utc"].nunique()

    aux_pos_rate = float(y_aux[train_idx].mean())
    aux_pos_weight = min(10.0, (1.0 - aux_pos_rate) / max(aux_pos_rate, 1e-4))

    print(
        f"[Stage 3] Fine-Tune Train: {train_days} days, {len(train_ds):,} windows (pos={100*float(y_alert[train_idx].mean()):.2f}%) | pos_weight={args.pos_weight}\n"
        f"[Stage 3] Real Val:       {val_days} days, {len(val_ds):,} windows (pos={100*float(y_alert[val_idx].mean()):.2f}%) | l2_anchor={args.l2_anchor_weight}\n"
        f"[Stage 3] Held-Out Test:  {test_days} days, {len(test_ds):,} windows (pos={100*float(y_alert[test_idx].mean()):.2f}%) | Device: {device}"
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    non_test_loader = DataLoader(non_test_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    cfg = BDHConfig(**ckpt2["config"])
    model = BDHv2(cfg).to(device)
    model.load_state_dict(ckpt2["model_state_dict"])
    stage2_anchor = {name: p.detach().clone() for name, p in model.named_parameters()}

    # Stage 2 Zero-Shot evaluation (tau calibrated on 25-day non-test real split in [0.45, 0.70])
    _, ya_nt2, _, probs_nt2, _, _ = run_inference(
        model, non_test_loader, device, args.pos_weight, aux_pos_weight,
        args.peak_loss_weight, args.aux_loss_weight, args.sparsity_weight, args.focal_gamma
    )
    tau_s2_cal = tune_threshold_tss_plus_hss(ya_nt2, probs_nt2, tau_min=args.tau_min, tau_max=args.tau_max)

    _, ya_t2, yp_t2, probs_s2, ppreds_s2, fr_s2 = run_inference(
        model, test_loader, device, args.pos_weight, aux_pos_weight,
        args.peak_loss_weight, args.aux_loss_weight, args.sparsity_weight, args.focal_gamma
    )
    stage2_test_metrics = evaluate_predictions(ya_t2, yp_t2, probs_s2, ppreds_s2, fixed_threshold=tau_s2_cal)
    stage2_test_metrics["mean_firing_rate"] = float(fr_s2)

    out_ckpt = CHECKPOINTS_DIR / "bdh_stage3_real_solexs.pt"
    ablation_path = CHECKPOINTS_DIR / "ablation_results.json"

    if args.eval_only:
        print(f"\n[Stage 3 --eval-only] Loading saved {out_ckpt} without retraining...")
        ckpt3 = torch.load(out_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt3["model_state_dict"])
        best_val_loss = float(ckpt3.get("test_metrics", {}).get("best_val_loss", float("nan")))
        history = []
        if ablation_path.exists():
            with open(ablation_path, "r", encoding="utf-8") as f:
                history = json.load(f).get("training_history", [])
    else:
        init_val_loss, ya_v0, yp_v0, probs_v0, ppreds_v0, _ = run_inference(
            model, val_loader, device, args.pos_weight, aux_pos_weight,
            args.peak_loss_weight, args.aux_loss_weight, args.sparsity_weight, args.focal_gamma
        )
        init_val_m = evaluate_predictions(ya_v0, yp_v0, probs_v0, ppreds_v0)
        print(
            f"[Stage 3] Pre-Tune Real Val baseline: ValLoss={init_val_loss:.4f} "
            f"ROC={init_val_m['roc_auc']:.4f} PR={init_val_m['pr_auc']:.4f} PeakRMSE={init_val_m['peak_rmse']:.4f}"
        )

        best_val_loss = float(init_val_loss)
        best_state = copy.deepcopy(model.state_dict())
        history = []

        # --- Phase A: Freeze Core BDH Brain, Train Stem + Physics-Coupled Heads ---
        print(f"\n[Stage 3 - Phase A] Freezing BDH blocks; training stem + heads for {args.phase_a_epochs} epochs at lr={args.phase_a_lr}")
        set_requires_grad(model.blocks, False)
        set_requires_grad(model.ln_final, False)
        set_requires_grad(model.input_stem, True)
        set_requires_grad(model.peak_head, True)
        set_requires_grad(model.alert_head, True)
        set_requires_grad(model.aux_phys_head, True)

        opt_a = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.phase_a_lr,
            weight_decay=args.weight_decay,
        )
        for ep in range(1, args.phase_a_epochs + 1):
            t0 = time.time()
            tr_loss = train_one_epoch(
                model, train_loader, opt_a, device,
                pos_weight_val=args.pos_weight,
                aux_pos_weight_val=aux_pos_weight,
                peak_loss_weight=args.peak_loss_weight,
                aux_loss_weight=args.aux_loss_weight,
                sparsity_weight=args.sparsity_weight,
                focal_gamma=args.focal_gamma,
                noise_std=0.02,
                anchor_params=stage2_anchor,
                l2_anchor_weight=args.l2_anchor_weight,
            )
            val_loss, ya_v, yp_v, probs_v, ppreds_v, fr_v = run_inference(
                model, val_loader, device, args.pos_weight, aux_pos_weight,
                args.peak_loss_weight, args.aux_loss_weight, args.sparsity_weight, args.focal_gamma
            )
            vm = evaluate_predictions(ya_v, yp_v, probs_v, ppreds_v)
            elapsed = time.time() - t0
            row = {
                "phase": "phase_a_stem_heads",
                "epoch": ep,
                "lr": float(args.phase_a_lr),
                "train_loss": float(tr_loss),
                "val_loss": float(val_loss),
                "val_roc_auc": vm["roc_auc"],
                "val_pr_auc": vm["pr_auc"],
                "val_tss": vm["tss"],
                "val_hss": vm["hss"],
                "val_peak_rmse": vm["peak_rmse"],
                "mean_firing_rate": float(fr_v),
                "seconds": float(elapsed),
            }
            history.append(row)
            print(
                f"Phase A {ep:02d}/{args.phase_a_epochs:02d} ({elapsed:.1f}s) | "
                f"TrainLoss={tr_loss:.4f} ValLoss={val_loss:.4f} | "
                f"ValROC={vm['roc_auc']:.4f} ValPR={vm['pr_auc']:.4f} ValTSS={vm['tss']:.4f} ValHSS={vm['hss']:.4f} ValRMSE={vm['peak_rmse']:.4f}"
            )
            if val_loss < best_val_loss:
                best_val_loss = float(val_loss)
                best_state = copy.deepcopy(model.state_dict())

        # --- Phase B: Unfreeze Full Model with L2 Anchor & Real Val Early Stopping ---
        print(f"\n[Stage 3 - Phase B] Unfreezing full BDHv2 for up to {args.phase_b_epochs} epochs at lr={args.phase_b_lr} (patience={args.patience})")
        set_requires_grad(model, True)
        opt_b = torch.optim.AdamW(model.parameters(), lr=args.phase_b_lr, weight_decay=args.weight_decay)
        sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt_b, T_max=max(1, args.phase_b_epochs), eta_min=args.phase_b_lr * 0.1
        )

        no_improve = 0
        for ep in range(1, args.phase_b_epochs + 1):
            t0 = time.time()
            tr_loss = train_one_epoch(
                model, train_loader, opt_b, device,
                pos_weight_val=args.pos_weight,
                aux_pos_weight_val=aux_pos_weight,
                peak_loss_weight=args.peak_loss_weight,
                aux_loss_weight=args.aux_loss_weight,
                sparsity_weight=args.sparsity_weight,
                focal_gamma=args.focal_gamma,
                noise_std=0.01,
                anchor_params=stage2_anchor,
                l2_anchor_weight=args.l2_anchor_weight,
            )
            sched_b.step()
            val_loss, ya_v, yp_v, probs_v, ppreds_v, fr_v = run_inference(
                model, val_loader, device, args.pos_weight, aux_pos_weight,
                args.peak_loss_weight, args.aux_loss_weight, args.sparsity_weight, args.focal_gamma
            )
            vm = evaluate_predictions(ya_v, yp_v, probs_v, ppreds_v)
            elapsed = time.time() - t0
            row = {
                "phase": "phase_b_full_finetune",
                "epoch": ep,
                "lr": float(opt_b.param_groups[0]["lr"]),
                "train_loss": float(tr_loss),
                "val_loss": float(val_loss),
                "val_roc_auc": vm["roc_auc"],
                "val_pr_auc": vm["pr_auc"],
                "val_tss": vm["tss"],
                "val_hss": vm["hss"],
                "val_peak_rmse": vm["peak_rmse"],
                "mean_firing_rate": float(fr_v),
                "seconds": float(elapsed),
            }
            history.append(row)
            print(
                f"Phase B {ep:02d}/{args.phase_b_epochs:02d} ({elapsed:.1f}s) | "
                f"TrainLoss={tr_loss:.4f} ValLoss={val_loss:.4f} | "
                f"ValROC={vm['roc_auc']:.4f} ValPR={vm['pr_auc']:.4f} ValTSS={vm['tss']:.4f} ValHSS={vm['hss']:.4f} "
                f"ValRMSE={vm['peak_rmse']:.4f} Firing={100*fr_v:.1f}%"
            )
            if val_loss < best_val_loss:
                best_val_loss = float(val_loss)
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= args.patience:
                    print(f"[Stage 3] Early stopping triggered at Phase B epoch {ep} (best ValLoss={best_val_loss:.4f})")
                    break

        model.load_state_dict(best_state)

    # Calibrate tau on full 25-day non-test real split in [0.45, 0.70] and evaluate on 10-day test
    _, ya_nt3, _, probs_nt3, _, _ = run_inference(
        model, non_test_loader, device, args.pos_weight, aux_pos_weight,
        args.peak_loss_weight, args.aux_loss_weight, args.sparsity_weight, args.focal_gamma
    )
    tau_s3_cal = tune_threshold_tss_plus_hss(ya_nt3, probs_nt3, tau_min=args.tau_min, tau_max=args.tau_max)

    _, ya_t3, yp_t3, probs_s3, ppreds_s3, fr_s3 = run_inference(
        model, test_loader, device, args.pos_weight, aux_pos_weight,
        args.peak_loss_weight, args.aux_loss_weight, args.sparsity_weight, args.focal_gamma
    )
    stage3_test_metrics = evaluate_predictions(ya_t3, yp_t3, probs_s3, ppreds_s3, fixed_threshold=tau_s3_cal)
    stage3_test_metrics["best_val_loss"] = best_val_loss
    stage3_test_metrics["mean_firing_rate"] = float(fr_s3)

    torch.save(
        {
            "stage": 3,
            "config": dataclasses.asdict(model.config),
            "feature_cols": SOLEXS_FEATURE_COLS,
            "scaler_mean": scaler_mean,
            "scaler_std": scaler_std,
            "train_segments": TRAIN_SEGMENTS,
            "val_segments": VAL_SEGMENTS,
            "test_segments": TEST_SEGMENTS,
            "best_threshold": tau_s3_cal,
            "test_metrics": stage3_test_metrics,
            "model_state_dict": model.state_dict(),
        },
        out_ckpt,
    )

    if args.stage1_ckpt.exists():
        stage1_test_metrics = evaluate_stage1_on_test_timestamps(
            args.stage1_ckpt, df, test_idx, args.batch_size, device
        )
    else:
        stage1_test_metrics = {"error": f"Stage 1 checkpoint not found at {args.stage1_ckpt}"}

    ablation = {
        "train_segments": TRAIN_SEGMENTS,
        "val_segments": VAL_SEGMENTS,
        "held_out_test_segments": TEST_SEGMENTS,
        "held_out_test_days": int(test_days),
        "held_out_test_windows": int(len(test_ds)),
        "held_out_test_positive_rate": float(y_alert[test_idx].mean()),
        "stage1_goes_zeroshot": stage1_test_metrics,
        "stage2_syn_solexs_zeroshot": stage2_test_metrics,
        "stage3_real_solexs_finetuned": stage3_test_metrics,
        "training_history": history,
    }
    ablation_path = CHECKPOINTS_DIR / "ablation_results.json"
    with open(ablation_path, "w", encoding="utf-8") as f:
        json.dump(ablation, f, indent=2)

    print("\n=== SIDE-BY-SIDE ABLATION ON HELD-OUT 10-DAY REAL SOLEXS TEST SPLIT ===")
    header = (
        f"{'Stage':30s} | {'tau':>5s} | {'Acc%':>6s} | {'Prec%':>6s} | {'Rec%':>6s} | "
        f"{'ROC-AUC':>7s} | {'PR-AUC':>7s} | {'TSS':>7s} | {'HSS':>7s} | {'RMSE':>6s} | {'CM (TN/FP/FN/TP)':>18s}"
    )
    print(header)
    print("-" * len(header))
    for name, m in [
        ("Stage 1 (GOES Zero-Shot)", stage1_test_metrics),
        ("Stage 2 (Syn-SoLEXS Zero-Shot)", stage2_test_metrics),
        ("Stage 3 (Real-SoLEXS Tuned)", stage3_test_metrics),
    ]:
        if "error" in m:
            print(f"{name:30s} | {m['error']}")
        else:
            cm_str = f"{m['tn']}/{m['fp']}/{m['fn']}/{m['tp']}"
            print(
                f"{name:30s} | {m['threshold']:5.2f} | {100*m['accuracy']:6.2f} | {100*m['precision']:6.2f} | "
                f"{100*m['recall']:6.2f} | {m['roc_auc']:7.4f} | {m['pr_auc']:7.4f} | "
                f"{m['tss']:7.4f} | {m['hss']:7.4f} | {m['peak_rmse']:6.4f} | {cm_str:>18s}"
            )

    print(f"\n[Stage 3] Saved fine-tuned checkpoint to {out_ckpt}")
    print(f"[Stage 3] Saved ablation report to     {ablation_path}")


if __name__ == "__main__":
    main()
