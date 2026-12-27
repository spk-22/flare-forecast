"""
prepare_splits.py -- Strict leak-free chronological data preparation & scaling.

Reads `data_dsolexs_processed/pradan_solexs_60m_dualhead.csv`:
  1. Filters strictly to rows where `goes_catalog_covered == 1` (excludes Nov 28-30, 2026).
  2. Extracts ONLY the 21 causal features (`SOLEXS_FEATURE_COLS`).
  3. Builds (24, 21) window end-indices strictly inside contiguous `segment_id` blocks
     (diff(bin_ts) == 300s across all 24 bins) so no window ever crosses a gap.
  4. Chronological split by `date_utc`:
       - Train:      2024-02-03 .. 2026-01-31
       - Validation: 2026-02-01 .. 2026-06-30
       - Test:       2026-07-01 .. 2026-11-27
  5. Fits StandardScaler strictly on Train rows, standardizes Train/Val/Test, clips to
     [-20.0, 20.0], and saves `artifacts/prepared_splits.npz` + `artifacts/scaler_metadata.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import (
    ARTIFACTS_DIR,
    BIN_SEC,
    LOOKBACK_BINS,
    ROOT_DIR,
    SOLEXS_ALERT_FLUX,
    SOLEXS_FEATURE_COLS,
    SPLITS_NPZ,
)

INPUT_CSV = ROOT_DIR / "data_dsolexs_processed" / "pradan_solexs_60m_dualhead.csv"


def build_strict_window_indices(
    df: pd.DataFrame,
    lookback: int = LOOKBACK_BINS,
    stride: int = 1,
) -> np.ndarray:
    """
    Return end-indices `end` where `[end - lookback + 1 .. end]` are strictly contiguous
    300s bins inside the same `segment_id`.
    """
    bin_ts = df["bin_ts"].to_numpy(dtype=np.int64)
    seg_id = df["segment_id"].to_numpy(dtype=np.int64)
    n = len(df)
    if n < lookback:
        return np.empty(0, dtype=np.int64)

    end_c = np.arange(lookback - 1, n, stride, dtype=np.int64)
    start_c = end_c - (lookback - 1)
    same_seg = seg_id[end_c] == seg_id[start_c]
    exact_span = (bin_ts[end_c] - bin_ts[start_c]) == ((lookback - 1) * BIN_SEC)
    return end_c[same_seg & exact_span]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare leak-free chronological splits for SoLEXS benchmark")
    p.add_argument("--input-csv", type=Path, default=INPUT_CSV)
    p.add_argument("--stride", type=int, default=1, help="Window stride in 5-min bins (default=1)")
    p.add_argument("--train-end", type=str, default="2026-01-31")
    p.add_argument("--val-start", type=str, default="2026-02-01")
    p.add_argument("--val-end", type=str, default="2026-06-30")
    p.add_argument("--test-start", type=str, default="2026-07-01")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input_csv)
    raw_total = len(df)
    df = df[df["goes_catalog_covered"] == 1].sort_values("bin_ts").reset_index(drop=True)

    print(f"Loaded {args.input_csv.name}: {raw_total:,} total rows -> {len(df):,} rows where goes_catalog_covered == 1")
    vc = df["target_flare_alert_60m"].value_counts().sort_index()
    print(
        f"Filtered Class Balance (target_flare_alert_60m): "
        f"0 (Quiet)={vc.get(0, 0):,} ({100*vc.get(0, 0)/len(df):.2f}%) | "
        f"1 (Alert)={vc.get(1, 0):,} ({100*vc.get(1, 0)/len(df):.2f}%)"
    )

    # Verify zero forbidden columns enter X
    assert len(SOLEXS_FEATURE_COLS) == 21
    for col in SOLEXS_FEATURE_COLS:
        assert not col.startswith("target_"), f"Leakage column detected: {col}"
        assert col in df.columns, f"Missing feature column: {col}"

    end_idx = build_strict_window_indices(df, lookback=LOOKBACK_BINS, stride=args.stride)
    end_idx_s12 = build_strict_window_indices(df, lookback=LOOKBACK_BINS, stride=12)

    dates = df["date_utc"].to_numpy()
    train_mask = dates[end_idx] <= args.train_end
    val_mask = (dates[end_idx] >= args.val_start) & (dates[end_idx] <= args.val_end)
    test_mask = dates[end_idx] >= args.test_start

    train_idx = end_idx[train_mask]
    val_idx = end_idx[val_mask]
    test_idx = end_idx[test_mask]
    test_idx_stride12 = end_idx_s12[dates[end_idx_s12] >= args.test_start]

    # Fit StandardScaler strictly on Train rows (covering all bins inside train windows)
    train_row_mask = dates <= args.train_end
    X_raw = df[SOLEXS_FEATURE_COLS].to_numpy(dtype=np.float32)
    mean = np.mean(X_raw[train_row_mask], axis=0, dtype=np.float64)
    std = np.std(X_raw[train_row_mask], axis=0, dtype=np.float64)
    std = np.where(std < 1e-6, 1.0, std)
    X_scaled = np.clip((X_raw - mean) / std, -20.0, 20.0).astype(np.float32)

    y_alert = df["target_flare_alert_60m"].to_numpy(dtype=np.float32)
    y_peak = df["target_log10_peak_60m"].to_numpy(dtype=np.float32)
    y_aux_phys = (df["target_max_solexs_60m"].to_numpy(dtype=np.float32) >= SOLEXS_ALERT_FLUX).astype(np.float32)
    bin_ts = df["bin_ts"].to_numpy(dtype=np.int64)
    segment_id = df["segment_id"].to_numpy(dtype=np.int64)

    np.savez(
        SPLITS_NPZ,
        X_scaled=X_scaled,
        y_alert=y_alert,
        y_peak=y_peak,
        y_aux_phys=y_aux_phys,
        bin_ts=bin_ts,
        segment_id=segment_id,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        test_idx_stride12=test_idx_stride12,
        scaler_mean=mean.astype(np.float32),
        scaler_std=std.astype(np.float32),
    )

    meta = {
        "input_csv": str(args.input_csv),
        "filtered_rows": int(len(df)),
        "stride": int(args.stride),
        "lookback_bins": LOOKBACK_BINS,
        "feature_cols": SOLEXS_FEATURE_COLS,
        "splits": {
            "train": {"dates": f"<= {args.train_end}", "windows": int(len(train_idx)), "pos_rate": float(y_alert[train_idx].mean())},
            "val": {"dates": f"{args.val_start} .. {args.val_end}", "windows": int(len(val_idx)), "pos_rate": float(y_alert[val_idx].mean())},
            "test": {"dates": f">= {args.test_start}", "windows": int(len(test_idx)), "windows_stride12": int(len(test_idx_stride12)), "pos_rate": float(y_alert[test_idx].mean())},
        },
        "scaler_mean": mean.tolist(),
        "scaler_std": std.tolist(),
    }
    with open(ARTIFACTS_DIR / "scaler_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("\nSaved leak-free chronological splits:")
    print(f"  Train: {len(train_idx):7,d} windows (pos={100*y_alert[train_idx].mean():.2f}%)")
    print(f"  Val:   {len(val_idx):7,d} windows (pos={100*y_alert[val_idx].mean():.2f}%)")
    print(f"  Test:  {len(test_idx):7,d} windows (pos={100*y_alert[test_idx].mean():.2f}%) | stride=12 independent: {len(test_idx_stride12):,d}")
    print(f"  Artifact: {SPLITS_NPZ}")


if __name__ == "__main__":
    main()
