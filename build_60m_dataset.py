"""
build_60m_dataset.py -- Merge real 1-second Aditya-L1 SoLEXS light-curve files,
resample into causal 5-minute bins, compute 2-hour (24-bin) rolling features
without crossing day/outage gaps, and generate strictly forward-shifted
60-minute (next 12 bins) dual-head regression and flare-alert targets.

Included real 1-second SoLEXS sources:
  1. data_solexs_hel1os/AL1_SOLEXS_20241025_SDD2_L1.lc/AL1_SOLEXS_20241025_SDD2_L1.lc
  2. data_solexs_hel1os/AL1_SLX_L1_202503*_v1.0/*/SDD2/AL1_SOLEXS_*_SDD2_L1.lc.gz (8 days)
  3. data_solexs_hel1os/SoLEXS_dataset.parquet (25 days)
  4. data_solexs_hel1os/sample_solexs.npz (1 day)

Explicitly excluded:
  - demo_stream.csv
  - helios_20240915_level1.json / solexs_20240915_level2.json
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data_solexs_hel1os"
OUT_CSV = ROOT / "solexs_60m_dualhead.csv"

BIN_SEC = 300            # 5-minute bin width
MIN_SAMPLES_PER_BIN = 30 # require >= 30 valid 1s samples (10% of 300s) per 5-min bin
LOOKBACK_BINS = 24       # 2-hour lookback window (24 * 5m = 120m)
HORIZON_BINS = 12        # 60-minute forward window (12 * 5m = 60m)
C_CLASS_THRESHOLD = 750.0


def classify_solexs_peak(val: float) -> tuple[str, int]:
    """Map SoLEXS peak counts to GOES-equivalent flare class (README_2 thresholds)."""
    if val < 150.0:
        return "A", 0
    if val < 750.0:
        return "B", 1
    if val < 3500.0:
        return "C", 2
    if val < 18000.0:
        return "M", 3
    return "X", 4


def read_fits_lc(path: Path) -> pd.DataFrame:
    """Read HDU 1 RATE binary table (TIME, COUNTS as big-endian float64) from .lc or .lc.gz."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        # Skip Primary HDU header (no data in Primary HDU for SoLEXS L1 .lc)
        while True:
            block = f.read(2880)
            if not block:
                raise ValueError(f"Unexpected EOF in primary HDU of {path}")
            if any(
                block[i : i + 80].decode("ascii", errors="replace").startswith("END     ")
                for i in range(0, 2880, 80)
            ):
                break

        # Read Extension HDU (RATE) header
        cards: list[str] = []
        while True:
            block = f.read(2880)
            if not block:
                raise ValueError(f"Unexpected EOF in RATE HDU of {path}")
            for i in range(0, 2880, 80):
                cards.append(block[i : i + 80].decode("ascii", errors="replace"))
            if any(c.startswith("END     ") for c in cards[-36:]):
                break

        hdr: dict[str, str] = {}
        for c in cards:
            if "=" in c[:10]:
                k = c[:8].strip()
                v = c[10:].split("/")[0].strip().strip("'")
                hdr[k] = v

        naxis1 = int(hdr["NAXIS1"])
        naxis2 = int(hdr["NAXIS2"])
        tfields = int(hdr["TFIELDS"])
        cols = [(hdr[f"TTYPE{i}"].strip(), hdr[f"TFORM{i}"].strip()) for i in range(1, tfields + 1)]
        if cols != [("TIME", "D"), ("COUNTS", "D")]:
            raise ValueError(f"Unexpected FITS columns in {path}: {cols}")

        raw = f.read(naxis1 * naxis2)

    arr = np.frombuffer(raw, dtype=">f8").reshape(naxis2, 2)
    return pd.DataFrame(
        {
            "TIME": arr[:, 0].astype(np.float64),
            "COUNTS": arr[:, 1].astype(np.float64),
            "source": path.name,
        }
    )


def load_real_1s_solexs() -> pd.DataFrame:
    """Load and merge ONLY the real 1-second SoLEXS datasets."""
    parts: list[pd.DataFrame] = []

    # 1. 2024-10-25 uncompressed SDD2 .lc
    lc_2024 = DATA_DIR / "AL1_SOLEXS_20241025_SDD2_L1.lc" / "AL1_SOLEXS_20241025_SDD2_L1.lc"
    if not lc_2024.exists():
        raise FileNotFoundError(lc_2024)
    parts.append(read_fits_lc(lc_2024))

    # 2. 8 SDD2 .lc.gz files from 202503*
    lc_2025_files = sorted(DATA_DIR.glob("AL1_SLX_L1_202503*_v1.0/*/SDD2/AL1_SOLEXS_*_SDD2_L1.lc.gz"))
    if len(lc_2025_files) != 8:
        raise RuntimeError(f"Expected 8 SDD2 .lc.gz files in 202503*, found {len(lc_2025_files)}")
    for p in lc_2025_files:
        parts.append(read_fits_lc(p))

    # 3. SoLEXS_dataset.parquet
    pq_path = DATA_DIR / "SoLEXS_dataset.parquet"
    df_pq = pd.read_parquet(pq_path, columns=["TIME", "COUNTS"])
    df_pq["TIME"] = df_pq["TIME"].astype(np.float64)
    df_pq["COUNTS"] = df_pq["COUNTS"].astype(np.float64)
    df_pq["source"] = pq_path.name
    parts.append(df_pq)

    # 4. sample_solexs.npz
    npz_path = DATA_DIR / "sample_solexs.npz"
    npz = np.load(npz_path)
    df_npz = pd.DataFrame(
        {
            "TIME": npz["times"].astype(np.float64),
            "COUNTS": npz["counts"].astype(np.float64),
            "source": npz_path.name,
        }
    )
    parts.append(df_npz)

    raw = pd.concat(parts, ignore_index=True)
    raw = raw.dropna(subset=["TIME", "COUNTS"]).copy()
    raw = raw.sort_values("TIME").drop_duplicates(subset=["TIME"], keep="first").reset_index(drop=True)
    return raw


def load_flare_event_bins() -> set[int]:
    """Load flare_events.json timestamps and return unique 5-min bin timestamps containing an event."""
    fe_path = DATA_DIR / "flare_events.json"
    with open(fe_path, "r", encoding="utf-8") as f:
        events = json.load(f)

    fe_df = pd.DataFrame(events)
    dt = pd.to_datetime(
        fe_df["Date"].astype(str) + " " + fe_df["Time"].astype(str).str.replace(" UTC", "", regex=False),
        utc=True,
    )
    unix_sec = (
        (dt - pd.Timestamp("1970-01-01 00:00:00", tz="UTC"))
        .dt.total_seconds()
        .to_numpy(dtype=np.int64)
    )
    return set(((unix_sec // BIN_SEC) * BIN_SEC).tolist())


def rolling_ols_slope(arr: np.ndarray, window: int) -> np.ndarray:
    """Vectorized OLS linear slope over trailing `window` points (units: value per 5-min bin)."""
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < window:
        return out
    x = np.arange(window, dtype=np.float64)
    x_centered = x - x.mean()
    denom = float(np.sum(x_centered ** 2))
    windows = np.lib.stride_tricks.sliding_window_view(arr, window)
    out[window - 1 :] = (windows @ x_centered) / denom
    return out


def resample_5m(raw: pd.DataFrame, event_bins: set[int]) -> pd.DataFrame:
    """Aggregate 1s SoLEXS counts into 5-minute bins."""
    raw["bin_ts"] = (raw["TIME"].to_numpy(dtype=np.int64) // BIN_SEC) * BIN_SEC

    grp = raw.groupby("bin_ts", sort=True)
    df = pd.DataFrame(
        {
            "bin_ts": grp["COUNTS"].mean().index.to_numpy(dtype=np.int64),
            "sample_count": grp["COUNTS"].count().to_numpy(dtype=np.int64),
            "solexs_mean": grp["COUNTS"].mean().to_numpy(dtype=np.float64),
            "solexs_max": grp["COUNTS"].max().to_numpy(dtype=np.float64),
            "solexs_std": grp["COUNTS"].std(ddof=1).to_numpy(dtype=np.float64),
            "solexs_median": grp["COUNTS"].median().to_numpy(dtype=np.float64),
            "solexs_p95": grp["COUNTS"].quantile(0.95).to_numpy(dtype=np.float64),
            "source": grp["source"].first().to_numpy(),
        }
    )

    # Drop fragmented bins inside data outages (< 30 valid samples out of 300)
    df = df[df["sample_count"] >= MIN_SAMPLES_PER_BIN].sort_values("bin_ts").reset_index(drop=True)
    df["timestamp_utc"] = pd.to_datetime(df["bin_ts"], unit="s", utc=True).dt.strftime("%Y-%m-%d %H:%M:%S")
    df["date_utc"] = pd.to_datetime(df["bin_ts"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
    df["has_flare_event_bin"] = df["bin_ts"].isin(event_bins).astype(np.int64)

    # Identify contiguous 5-minute segments so lookback & forward windows never cross day/outage gaps
    diffs = df["bin_ts"].diff().fillna(BIN_SEC)
    df["segment_id"] = (diffs != BIN_SEC).cumsum().astype(np.int64)
    return df


def build_features_and_targets(df_5m: pd.DataFrame) -> pd.DataFrame:
    """Compute 2-hour lookback features and strictly forward 60-min dual-head targets per segment."""
    eps = 1e-6
    chunks: list[pd.DataFrame] = []

    for seg_id, g in df_5m.groupby("segment_id", sort=True):
        if len(g) < LOOKBACK_BINS + HORIZON_BINS:
            continue
        g = g.sort_values("bin_ts").reset_index(drop=True)

        mean_arr = g["solexs_mean"].to_numpy(dtype=np.float64)
        max_arr = g["solexs_max"].to_numpy(dtype=np.float64)
        med_arr = g["solexs_median"].to_numpy(dtype=np.float64)
        p95_arr = g["solexs_p95"].to_numpy(dtype=np.float64)
        log_max_arr = np.log10(np.maximum(max_arr, 1.0))

        # 2-hour (24-bin) causal lookback features
        s_mean = pd.Series(mean_arr)
        s_max = pd.Series(max_arr)
        s_med = pd.Series(med_arr)

        bg_mean_2h = s_mean.rolling(LOOKBACK_BINS, min_periods=LOOKBACK_BINS).mean().to_numpy()
        bg_median_2h = s_med.rolling(LOOKBACK_BINS, min_periods=LOOKBACK_BINS).median().to_numpy()
        roll_max_2h = s_max.rolling(LOOKBACK_BINS, min_periods=LOOKBACK_BINS).max().to_numpy()
        roll_std_2h = s_mean.rolling(LOOKBACK_BINS, min_periods=LOOKBACK_BINS).std(ddof=1).to_numpy()

        g["log10_solexs_mean"] = np.log10(np.maximum(mean_arr, 1.0))
        g["log10_solexs_max"] = log_max_arr
        g["bg_mean_2h"] = bg_mean_2h
        g["bg_median_2h"] = bg_median_2h
        g["roll_max_2h"] = roll_max_2h
        g["roll_std_2h"] = roll_std_2h

        g["mean_to_bg_ratio_2h"] = mean_arr / np.maximum(bg_mean_2h, eps)
        g["peak_to_bg_ratio_2h"] = max_arr / np.maximum(bg_median_2h, eps)
        g["p95_to_bg_ratio_2h"] = p95_arr / np.maximum(bg_median_2h, eps)
        g["zscore_2h"] = (mean_arr - bg_mean_2h) / np.maximum(roll_std_2h, eps)

        g["slope_mean_2h"] = rolling_ols_slope(mean_arr, LOOKBACK_BINS)
        g["slope_max_2h"] = rolling_ols_slope(max_arr, LOOKBACK_BINS)
        g["slope_log10_max_2h"] = rolling_ols_slope(log_max_arr, LOOKBACK_BINS)

        # Strictly forward-shifted 60-minute window: next 12 bins [t+1 .. t+12]
        n = len(g)
        fut_max = np.full(n, np.nan, dtype=np.float64)
        fut_evt = np.full(n, np.nan, dtype=np.float64)

        max_win = np.lib.stride_tricks.sliding_window_view(max_arr, HORIZON_BINS)
        evt_win = np.lib.stride_tricks.sliding_window_view(
            g["has_flare_event_bin"].to_numpy(dtype=np.int64), HORIZON_BINS
        )
        # For row i, future window starts at i + 1 -> max_win[i + 1] covers [i+1 .. i+12]
        valid_fut = n - HORIZON_BINS
        fut_max[:valid_fut] = max_win[1:].max(axis=1)
        fut_evt[:valid_fut] = (evt_win[1:].sum(axis=1) > 0).astype(np.float64)

        g["target_max_solexs_60m"] = fut_max
        g["target_log10_peak_60m"] = np.log10(np.maximum(fut_max, 1.0))
        g["target_flare_event_60m"] = fut_evt
        g["target_flare_alert_60m"] = np.where(
            np.isnan(fut_max),
            np.nan,
            ((fut_max >= C_CLASS_THRESHOLD) | (fut_evt == 1.0)).astype(np.float64),
        )

        chunks.append(g)

    if not chunks:
        raise RuntimeError("No contiguous segments had enough bins for lookback + horizon!")

    out = pd.concat(chunks, ignore_index=True)

    # Drop edge rows without complete 2h lookback or complete 60m forward target
    out = out.dropna(
        subset=[
            "bg_mean_2h",
            "slope_mean_2h",
            "target_log10_peak_60m",
            "target_flare_alert_60m",
        ]
    ).reset_index(drop=True)

    out["target_flare_event_60m"] = out["target_flare_event_60m"].astype(np.int64)
    out["target_flare_alert_60m"] = out["target_flare_alert_60m"].astype(np.int64)

    # Current-bin and future-60m flare class labels (A/B/C/M/X)
    cur_cls = [classify_solexs_peak(v) for v in out["solexs_max"]]
    out["current_flare_class"] = [c[0] for c in cur_cls]
    out["current_flare_class_num"] = [c[1] for c in cur_cls]

    fut_cls = [classify_solexs_peak(v) for v in out["target_max_solexs_60m"]]
    out["target_flare_class_60m"] = [c[0] for c in fut_cls]
    out["target_flare_class_num_60m"] = [c[1] for c in fut_cls]

    return out


def main() -> None:
    raw = load_real_1s_solexs()
    event_bins = load_flare_event_bins()
    df_5m = resample_5m(raw, event_bins)
    df_final = build_features_and_targets(df_5m)

    df_final.to_csv(OUT_CSV, index=False)

    print(f"Saved clean dataset to: {OUT_CSV}")
    print(f"Raw 1-second valid samples loaded: {len(raw):,}")
    print(f"5-minute bins (>= {MIN_SAMPLES_PER_BIN} samples): {len(df_5m):,} across {df_5m['segment_id'].nunique()} contiguous segments")
    print(f"Final dataset shape: {df_final.shape[0]:,} rows x {df_final.shape[1]} columns")
    print(f"Unique UTC days covered: {df_final['date_utc'].nunique()} (raw days loaded: {pd.to_datetime(raw['TIME'], unit='s', utc=True).dt.strftime('%Y-%m-%d').nunique()})")
    print(f"Time span: {df_final['timestamp_utc'].iloc[0]} UTC -> {df_final['timestamp_utc'].iloc[-1]} UTC")

    print("\n--- Binary Class Balance: target_flare_alert_60m ---")
    vc = df_final["target_flare_alert_60m"].value_counts().sort_index()
    for k, cnt in vc.items():
        pct = 100.0 * cnt / len(df_final)
        label = "Alert (C+ or event)" if k == 1 else "Quiet (No alert)"
        print(f"  {k} ({label}): {cnt:,} ({pct:.2f}%)")

    flux_only = int((df_final["target_max_solexs_60m"] >= C_CLASS_THRESHOLD).sum())
    evt_only = int((df_final["target_flare_event_60m"] == 1).sum())
    both = int(((df_final["target_max_solexs_60m"] >= C_CLASS_THRESHOLD) & (df_final["target_flare_event_60m"] == 1)).sum())
    print(f"  Breakdown -> flux>=750: {flux_only:,}, flare_events_60m==1: {evt_only:,}, overlap: {both:,}")

    print("\n--- Current-Bin Flare Class Distribution (solexs_max) ---")
    for cls in ["A", "B", "C", "M", "X"]:
        cnt = int((df_final["current_flare_class"] == cls).sum())
        print(f"  Class {cls}: {cnt:,} ({100.0 * cnt / len(df_final):.2f}%)")

    print("\n--- Forward-60m Flare Class Distribution (target_max_solexs_60m) ---")
    for cls in ["A", "B", "C", "M", "X"]:
        cnt = int((df_final["target_flare_class_60m"] == cls).sum())
        print(f"  Class {cls}: {cnt:,} ({100.0 * cnt / len(df_final):.2f}%)")

    print("\n--- Target Regression Summary (target_log10_peak_60m) ---")
    print(df_final["target_log10_peak_60m"].describe().to_string())


if __name__ == "__main__":
    main()
