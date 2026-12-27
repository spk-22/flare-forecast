"""
train_xgboost.py -- Dual-objective XGBoost benchmark on saved PRADAN SoLEXS splits.

Extracts causal step-t features + 24-bin summary lag statistics (147 features total,
zero target leakage), trains XGBClassifier (`target_flare_alert_60m`) and XGBRegressor
(`target_log10_peak_60m`) with early_stopping_rounds=50, max_depth=6, subsample=0.8,
colsample_bytree=0.8, logs Train/Val/Test metrics, and saves checkpoints + predictions.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import xgboost as xgb

from common import (
    ARTIFACTS_DIR,
    LOOKBACK_BINS,
    SOLEXS_FEATURE_COLS,
    compute_all_metrics,
    format_metrics_line,
    load_saved_splits,
    save_predictions_bundle,
    set_seed,
    tune_threshold_on_val,
)


def build_tabular_window_features(
    X_scaled: np.ndarray,
    end_indices: np.ndarray,
    lookback: int = LOOKBACK_BINS,
) -> np.ndarray:
    """
    Build causal tabular features per 24-bin window `[end-23 .. end]`:
      - step-t features (21)
      - window mean, std, min, max (4 x 21 = 84)
      - trend delta: step[t] - step[t-23] (21)
      - recent 30m mean - prior 90m mean (21)
    Total = 147 leak-free features.
    """
    n = len(end_indices)
    f = X_scaled.shape[1]
    out = np.empty((n, f * 7), dtype=np.float32)

    # Process in slices to stay memory-efficient on 130k+ rows
    chunk = 16384
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        idx_c = end_indices[s:e]
        offsets = np.arange(-(lookback - 1), 1, dtype=np.int64)[None, :]
        win = X_scaled[idx_c[:, None] + offsets]  # (chunk, 24, 21)

        cur = win[:, -1, :]
        w_mean = win.mean(axis=1)
        w_std = win.std(axis=1)
        w_min = win.min(axis=1)
        w_max = win.max(axis=1)
        w_delta = win[:, -1, :] - win[:, 0, :]
        w_shift = win[:, -6:, :].mean(axis=1) - win[:, :-6, :].mean(axis=1)

        out[s:e] = np.concatenate([cur, w_mean, w_std, w_min, w_max, w_delta, w_shift], axis=1)
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Dual-Head XGBoost on PRADAN SoLEXS splits")
    p.add_argument("--n-estimators", type=int, default=2000)
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument("--max-depth", type=int, default=6)
    p.add_argument("--subsample", type=float, default=0.8)
    p.add_argument("--colsample-bytree", type=float, default=0.8)
    p.add_argument("--early-stopping", type=int, default=50)
    p.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    splits = load_saved_splits()
    X_scaled = splits["X_scaled"]
    y_alert = splits["y_alert"]
    y_peak = splits["y_peak"]
    tr_idx, va_idx, te_idx = splits["train_idx"], splits["val_idx"], splits["test_idx"]

    print(f"[XGBoost] Building 147 causal window features (Train={len(tr_idx):,}, Val={len(va_idx):,}, Test={len(te_idx):,})...")
    X_tr = build_tabular_window_features(X_scaled, tr_idx)
    X_va = build_tabular_window_features(X_scaled, va_idx)
    X_te = build_tabular_window_features(X_scaled, te_idx)

    ya_tr, ya_va, ya_te = y_alert[tr_idx].astype(int), y_alert[va_idx].astype(int), y_alert[te_idx].astype(int)
    yp_tr, yp_va, yp_te = y_peak[tr_idx], y_peak[va_idx], y_peak[te_idx]

    pos_rate = float(ya_tr.mean())
    spw = min(5.0, (1.0 - pos_rate) / max(pos_rate, 1e-4))
    print(f"[XGBoost] Train pos={100*pos_rate:.2f}%, scale_pos_weight={spw:.2f}, device={args.device}")

    t0 = time.time()
    clf = xgb.XGBClassifier(
        n_estimators=args.n_estimators,
        learning_rate=args.lr,
        max_depth=args.max_depth,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        min_child_weight=10,
        reg_lambda=5.0,
        reg_alpha=1.0,
        scale_pos_weight=spw,
        early_stopping_rounds=args.early_stopping,
        eval_metric=["aucpr", "logloss"],
        tree_method="hist",
        device=args.device,
        random_state=args.seed,
    )
    print("\n--- Training XGBClassifier (target_flare_alert_60m) ---")
    clf.fit(X_tr, ya_tr, eval_set=[(X_tr, ya_tr), (X_va, ya_va)], verbose=50)

    reg = xgb.XGBRegressor(
        n_estimators=args.n_estimators,
        learning_rate=args.lr,
        max_depth=args.max_depth,
        subsample=args.subsample,
        colsample_bytree=args.colsample_bytree,
        min_child_weight=10,
        reg_lambda=5.0,
        reg_alpha=1.0,
        early_stopping_rounds=args.early_stopping,
        eval_metric="rmse",
        tree_method="hist",
        device=args.device,
        random_state=args.seed,
    )
    print("\n--- Training XGBRegressor (target_log10_peak_60m) ---")
    reg.fit(X_tr, yp_tr, eval_set=[(X_tr, yp_tr), (X_va, yp_va)], verbose=50)

    tr_probs = clf.predict_proba(X_tr)[:, 1]
    va_probs = clf.predict_proba(X_va)[:, 1]
    te_probs = clf.predict_proba(X_te)[:, 1]

    tr_peaks = reg.predict(X_tr)
    va_peaks = reg.predict(X_va)
    te_peaks = reg.predict(X_te)

    tau = tune_threshold_on_val(ya_va, va_probs)

    m_tr = compute_all_metrics(ya_tr, yp_tr, tr_probs, tr_peaks, tau)
    m_va = compute_all_metrics(ya_va, yp_va, va_probs, va_peaks, tau)
    m_te = compute_all_metrics(ya_te, yp_te, te_probs, te_peaks, tau)

    s12_mask = np.isin(te_idx, splits["test_idx_stride12"])
    m_te_s12 = compute_all_metrics(ya_te[s12_mask], yp_te[s12_mask], te_probs[s12_mask], te_peaks[s12_mask], tau)

    print(f"\n[XGBoost] Finished in {time.time()-t0:.1f}s | Best Clf iter={clf.best_iteration}, Best Reg iter={reg.best_iteration}")
    print(format_metrics_line("Train", m_tr))
    print(format_metrics_line("Val", m_va))
    print(format_metrics_line("Test s=1", m_te))
    print(format_metrics_line("Test s12", m_te_s12))

    clf.save_model(ARTIFACTS_DIR / "xgb_classifier.json")
    reg.save_model(ARTIFACTS_DIR / "xgb_regressor.json")

    save_predictions_bundle(
        "xgboost",
        splits,
        tr_probs,
        tr_peaks,
        va_probs,
        va_peaks,
        te_probs,
        te_peaks,
        tau,
        {"model": "XGBoost", "train": m_tr, "val": m_va, "test_stride1": m_te, "test_stride12": m_te_s12},
    )
    print(f"[XGBoost] Saved checkpoints and predictions to {ARTIFACTS_DIR}")


if __name__ == "__main__":
    main()
