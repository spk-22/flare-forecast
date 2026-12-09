"""
data_pipeline.py -- GOES-R XRSF Ingestion, Active Region Grouping,
5-Minute Causal Resampling (T=144 for 12h), Multi-Scale Rolling Physics Features,
and Chronological Splits (2017-2023 Train / 2024 Val / 2025-2026 Test).

Outputs written to `data_goes_processed/` so earlier SUIT results stay untouched.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_GOES = ROOT / "data_goes"
OUT_DIR = ROOT / "data_goes_processed"

GOES_EPOCH = pd.Timestamp("2000-01-01 12:00:00")
UNIX_EPOCH = pd.Timestamp("1970-01-01 00:00:00")
GOES_TO_UNIX_MIN = int((GOES_EPOCH - UNIX_EPOCH).total_seconds() // 60)

START_MIN = int((pd.Timestamp("2017-01-01 00:00:00") - UNIX_EPOCH).total_seconds() // 60)
END_MIN = int((pd.Timestamp("2026-12-01 00:00:00") - UNIX_EPOCH).total_seconds() // 60)
VAL_START_MIN = int((pd.Timestamp("2024-01-01 00:00:00") - UNIX_EPOCH).total_seconds() // 60)
TEST_START_MIN = int((pd.Timestamp("2025-01-01 00:00:00") - UNIX_EPOCH).total_seconds() // 60)

BAR_MINS = 5
LOOKBACK_BARS = 144     # 12 hours at 5-minute bars (144 * 5 = 720 mins)
HORIZON_BARS = 72       # 6 hours at 5-minute bars (72 * 5 = 360 mins)
STRIDE_BARS = 6         # 30 minutes stride (6 * 5 = 30 mins)
FFILL_LIMIT = 5         # max 5 mins short forward-fill for bad quality flags
MIN_VALID_IN_BAR = 3    # require at least 3 valid 1-min samples per 5-min bar
AR_EPISODE_GAP_MIN = 20 * 1440
AR_PRE_BUFFER_MIN = 720
MAX_MINS_SINCE_FLARE = 10080.0

FEATURE_NAMES = [
    "log_xrsb_mean",
    "log_xrsb_max",
    "log_xrsa_mean",
    "log_xrsa_max",
    "d_log_xrsb",
    "d2_log_xrsb",
    "temp_ratio_mean",
    "temp_ratio_max",
    "roll_max_xrsb_1h",
    "roll_max_xrsb_3h",
    "roll_max_xrsb_6h",
    "roll_max_xrsb_12h",
    "roll_std_xrsb_3h",
    "roll_mean_temp_3h",
    "cum_C_12h",
    "cum_M_12h",
    "cum_X_12h",
    "log_mins_since_last_flare",
    "sin_lat",
    "cos_lon",
    "is_ar_present",
]


def ts_to_min(series: pd.Series) -> np.ndarray:
    return ((series - UNIX_EPOCH).dt.total_seconds() // 60).to_numpy(dtype=np.int64)


def load_satellite_streams() -> dict[int, dict[str, np.ndarray]]:
    """Load GOES-R XRSF 1-min avg .nc streams and resample cleanly onto 5-min bars."""
    nc_files = sorted(DATA_GOES.glob("sci_xrsf-l2-avg1m_g*_y*.nc"))
    if not nc_files:
        raise FileNotFoundError(f"No sci_xrsf-l2-avg1m_g*_y*.nc files found in {DATA_GOES}")

    by_sat: dict[int, list[Path]] = {}
    for f in nc_files:
        m = re.search(r"_g(\d+)_", f.name)
        if m:
            by_sat.setdefault(int(m.group(1)), []).append(f)

    streams: dict[int, dict[str, np.ndarray]] = {}
    for sat_id, files in sorted(by_sat.items()):
        t_list, xa_list, xb_list, af_list, bf_list = [], [], [], [], []
        for f in sorted(files):
            with nc.Dataset(f) as ds:
                t_sec = np.asarray(ds.variables["time"][:], dtype=np.float64)
                t_min = np.round(t_sec / 60.0).astype(np.int64) + GOES_TO_UNIX_MIN
                xa = np.ma.filled(ds.variables["xrsa_flux"][:], np.nan).astype(np.float32)
                xb = np.ma.filled(ds.variables["xrsb_flux"][:], np.nan).astype(np.float32)
                af = np.ma.filled(ds.variables["xrsa_flag"][:], 255).astype(np.uint16)
                bf = np.ma.filled(ds.variables["xrsb_flag"][:], 255).astype(np.uint16)
                t_list.append(t_min)
                xa_list.append(xa)
                xb_list.append(xb)
                af_list.append(af)
                bf_list.append(bf)

        t_all = np.concatenate(t_list)
        xa_all = np.concatenate(xa_list)
        xb_all = np.concatenate(xb_list)
        af_all = np.concatenate(af_list)
        bf_all = np.concatenate(bf_list)

        mask_range = (t_all >= START_MIN) & (t_all <= END_MIN)
        t_all = t_all[mask_range]
        xa_all = xa_all[mask_range]
        xb_all = xb_all[mask_range]
        af_all = af_all[mask_range]
        bf_all = bf_all[mask_range]

        order = np.argsort(t_all, kind="mergesort")
        t_all, xa_all, xb_all = t_all[order], xa_all[order], xb_all[order]
        af_all, bf_all = af_all[order], bf_all[order]

        xa_all[(af_all != 0) | (~np.isfinite(xa_all))] = np.nan
        xb_all[(bf_all != 0) | (~np.isfinite(xb_all))] = np.nan

        xa_clean = pd.Series(xa_all).ffill(limit=FFILL_LIMIT).to_numpy(dtype=np.float32)
        xb_clean = pd.Series(xb_all).ffill(limit=FFILL_LIMIT).to_numpy(dtype=np.float32)

        # Resample onto strict 5-minute UTC bars aligned to bar_id = t_min // 5
        bar_ids = t_all // BAR_MINS
        # Trim partial leading/trailing edge if needed so every bar has 5 consecutive 1-min rows
        first_full = int(np.argmax((t_all % BAR_MINS) == 0))
        usable = ((len(t_all) - first_full) // BAR_MINS) * BAR_MINS
        sl = slice(first_full, first_full + usable)

        t_mat = t_all[sl].reshape(-1, BAR_MINS)
        xa_mat = xa_clean[sl].reshape(-1, BAR_MINS)
        xb_mat = xb_clean[sl].reshape(-1, BAR_MINS)

        bar_id_arr = t_mat[:, 0] // BAR_MINS
        bar_end_min = t_mat[:, -1]

        valid_cnt = np.sum(np.isfinite(xa_mat) & np.isfinite(xb_mat), axis=1)
        bar_valid = valid_cnt >= MIN_VALID_IN_BAR

        # Safe reductions over valid rows inside each 5-min bar
        with np.errstate(all="ignore"):
            xb_mean = np.nanmean(xb_mat, axis=1).astype(np.float32)
            xb_max = np.nanmax(xb_mat, axis=1).astype(np.float32)
            xa_mean = np.nanmean(xa_mat, axis=1).astype(np.float32)
            xa_max = np.nanmax(xa_mat, axis=1).astype(np.float32)

        xb_mean[~bar_valid] = np.nan
        xb_max[~bar_valid] = np.nan
        xa_mean[~bar_valid] = np.nan
        xa_max[~bar_valid] = np.nan

        assert np.all(np.diff(bar_id_arr) == 1), f"Sat {sat_id} bar_id not contiguous!"

        streams[sat_id] = {
            "bar_id": bar_id_arr,
            "bar_end_min": bar_end_min,
            "xrsb_mean": xb_mean,
            "xrsb_max": xb_max,
            "xrsa_mean": xa_mean,
            "xrsa_max": xa_max,
            "valid": bar_valid,
        }
        print(
            f"[NC 5m] GOES-{sat_id}: {len(bar_id_arr):,} bars | "
            f"{pd.to_datetime(bar_end_min[0], unit='m')} -> {pd.to_datetime(bar_end_min[-1], unit='m')} | "
            f"valid={100.0 * bar_valid.mean():.2f}%"
        )

    return streams


def load_flare_catalog() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    csv_files = sorted(DATA_GOES.glob("sci_xrsf-l2-flrpt_geo_s*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No merged flare catalog sci_xrsf-l2-flrpt_geo_s*.csv found in {DATA_GOES}")

    df = pd.read_csv(csv_files[0], low_memory=False)
    df["start_time"] = pd.to_datetime(df["start_time"])
    df["end_time"] = pd.to_datetime(df["end_time"]).fillna(df["start_time"])
    df = df[(df["start_time"] >= "2017-01-01") & (df["start_time"] <= "2026-12-01")].copy()

    df["start_min"] = ts_to_min(df["start_time"])
    df["end_min"] = ts_to_min(df["end_time"])
    df["cls_letter"] = df["flare_class"].astype(str).str.strip().str[0].str.upper()
    df["is_C"] = (df["cls_letter"] == "C").astype(np.int8)
    df["is_M"] = (df["cls_letter"] == "M").astype(np.int8)
    df["is_X"] = (df["cls_letter"] == "X").astype(np.int8)
    df["is_Cplus"] = df["cls_letter"].isin(["C", "M", "X"]).astype(np.int8)

    df["ar_lat"] = df["flare_loc_swpc_hgs_lat"].fillna(df["flare_loc_xrs_hgs_lat"])
    df["ar_lon"] = df["flare_loc_swpc_hgs_lon"].fillna(df["flare_loc_xrs_hgs_lon"])

    ar_flares = df.dropna(subset=["active_region"]).copy()
    ar_flares["noaa_ar"] = ar_flares["active_region"].astype(np.int64)
    ar_flares = ar_flares.sort_values(["noaa_ar", "start_min"]).reset_index(drop=True)
    ar_flares["gap"] = ar_flares.groupby("noaa_ar")["start_min"].diff().fillna(0)
    ar_flares["ep_id"] = (ar_flares["gap"] > AR_EPISODE_GAP_MIN).groupby(ar_flares["noaa_ar"]).cumsum()

    episodes = (
        ar_flares.groupby(["noaa_ar", "ep_id"], as_index=False)
        .agg(t_min=("start_min", "min"), t_max=("end_min", "max"), n_flares=("flare_id", "count"))
    )
    episodes["w_start_bar"] = (episodes["t_min"] - AR_PRE_BUFFER_MIN) // BAR_MINS
    episodes["w_end_bar"] = episodes["t_max"] // BAR_MINS

    quiet_flares = df[df["active_region"].isna()].sort_values("start_min").reset_index(drop=True)
    print(
        f"[CSV] Flares >=2017: {len(df):,} total | "
        f"{len(ar_flares):,} AR-associated across {len(episodes):,} episodes | "
        f"{len(quiet_flares):,} unassociated (AR=0)"
    )
    return episodes, ar_flares, quiet_flares


def compute_causal_flare_features(
    bar_end_min: np.ndarray,
    flare_starts: np.ndarray,
    is_c: np.ndarray,
    is_m: np.ndarray,
    is_x: np.ndarray,
    is_cplus: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal trailing 12h C/M/X counts and log1p(mins_since_last_C_plus) at bar end."""
    n = len(bar_end_min)
    if len(flare_starts) == 0:
        zeros = np.zeros(n, dtype=np.float32)
        return (
            zeros,
            zeros.copy(),
            zeros.copy(),
            np.full(n, np.log1p(MAX_MINS_SINCE_FLARE), dtype=np.float32),
        )

    pref_c = np.concatenate([[0], np.cumsum(is_c, dtype=np.int32)])
    pref_m = np.concatenate([[0], np.cumsum(is_m, dtype=np.int32)])
    pref_x = np.concatenate([[0], np.cumsum(is_x, dtype=np.int32)])

    # Strictly causal: flares starting at or before bar_end_min (side='right' gives <= bar_end_min,
    # Wait: bar_end_min is t_end of the bar; target starts at bar_end_min + 1, so <= bar_end_min is strictly causal)
    hi = np.searchsorted(flare_starts, bar_end_min, side="right")
    lo = np.searchsorted(flare_starts, bar_end_min - 720, side="right")
    cum_c = (pref_c[hi] - pref_c[lo]).astype(np.float32)
    cum_m = (pref_m[hi] - pref_m[lo]).astype(np.float32)
    cum_x = (pref_x[hi] - pref_x[lo]).astype(np.float32)

    c_starts = flare_starts[is_cplus == 1]
    if len(c_starts) == 0:
        log_mins = np.full(n, np.log1p(MAX_MINS_SINCE_FLARE), dtype=np.float32)
    else:
        idx_c = np.searchsorted(c_starts, bar_end_min, side="right") - 1
        elapsed = np.where(
            idx_c >= 0,
            (bar_end_min - c_starts[np.maximum(idx_c, 0)]).astype(np.float32),
            MAX_MINS_SINCE_FLARE,
        )
        log_mins = np.log1p(np.clip(elapsed, 0.0, MAX_MINS_SINCE_FLARE)).astype(np.float32)

    return cum_c, cum_m, cum_x, log_mins


def compute_group_features(
    bar_id: np.ndarray,
    bar_end_min: np.ndarray,
    xb_mean: np.ndarray,
    xb_max: np.ndarray,
    xa_mean: np.ndarray,
    xa_max: np.ndarray,
    valid: np.ndarray,
    noaa_ar: int,
    flare_starts: np.ndarray,
    is_c: np.ndarray,
    is_m: np.ndarray,
    is_x: np.ndarray,
    is_cplus: np.ndarray,
    loc_starts: np.ndarray,
    loc_lats: np.ndarray,
    loc_lons: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(bar_id)

    xb_mean_s = np.clip(np.where(valid, xb_mean, 1e-9), 1e-9, None)
    xb_max_s = np.clip(np.where(valid, xb_max, 1e-9), 1e-9, None)
    xa_mean_s = np.clip(np.where(valid, xa_mean, 1e-9), 1e-9, None)
    xa_max_s = np.clip(np.where(valid, xa_max, 1e-9), 1e-9, None)

    log_xb_mean = np.where(valid, np.log10(xb_mean_s), np.nan).astype(np.float32)
    log_xb_max = np.where(valid, np.log10(xb_max_s), np.nan).astype(np.float32)
    log_xa_mean = np.where(valid, np.log10(xa_mean_s), np.nan).astype(np.float32)
    log_xa_max = np.where(valid, np.log10(xa_max_s), np.nan).astype(np.float32)

    d_log_xrsb = np.zeros(n, dtype=np.float32)
    d2_log_xrsb = np.zeros(n, dtype=np.float32)
    if n > 1:
        dt1 = (bar_id[1:] - bar_id[:-1]) == 1
        v1 = valid[1:] & valid[:-1] & dt1
        d_log_xrsb[1:] = np.where(v1, log_xb_mean[1:] - log_xb_mean[:-1], 0.0)
    if n > 2:
        dt2 = (bar_id[2:] - bar_id[1:-1] == 1) & (bar_id[1:-1] - bar_id[:-2] == 1)
        v2 = valid[2:] & valid[1:-1] & valid[:-2] & dt2
        d2_log_xrsb[2:] = np.where(v2, d_log_xrsb[2:] - d_log_xrsb[1:-1], 0.0)

    temp_mean = np.where(valid, np.clip(xa_mean_s / xb_mean_s, 0.0, 5.0), np.nan).astype(np.float32)
    temp_max = np.where(valid, np.clip(xa_max_s / xb_max_s, 0.0, 5.0), np.nan).astype(np.float32)

    # Strictly causal rolling physics features via pandas rolling (min_periods=1)
    s_xb_max = pd.Series(log_xb_max)
    s_xb_mean = pd.Series(log_xb_mean)
    s_temp = pd.Series(temp_mean)

    roll_max_1h = s_xb_max.rolling(12, min_periods=1).max().to_numpy(dtype=np.float32)
    roll_max_3h = s_xb_max.rolling(36, min_periods=1).max().to_numpy(dtype=np.float32)
    roll_max_6h = s_xb_max.rolling(72, min_periods=1).max().to_numpy(dtype=np.float32)
    roll_max_12h = s_xb_max.rolling(144, min_periods=1).max().to_numpy(dtype=np.float32)
    roll_std_3h = s_xb_mean.rolling(36, min_periods=1).std(ddof=0).fillna(0.0).to_numpy(dtype=np.float32)
    roll_temp_3h = s_temp.rolling(36, min_periods=1).mean().to_numpy(dtype=np.float32)

    cum_c, cum_m, cum_x, log_mins = compute_causal_flare_features(
        bar_end_min, flare_starts, is_c, is_m, is_x, is_cplus
    )

    if noaa_ar > 0 and len(loc_starts) > 0:
        loc_idx = np.searchsorted(loc_starts, bar_end_min, side="right") - 1
        has_loc = loc_idx >= 0
        lat_arr = np.where(has_loc, loc_lats[np.maximum(loc_idx, 0)], 0.0)
        lon_arr = np.where(has_loc, loc_lons[np.maximum(loc_idx, 0)], 0.0)
    else:
        lat_arr = np.zeros(n, dtype=np.float32)
        lon_arr = np.zeros(n, dtype=np.float32)

    sin_lat = np.sin(np.deg2rad(lat_arr)).astype(np.float32)
    cos_lon = np.cos(np.deg2rad(lon_arr)).astype(np.float32)
    is_ar = np.full(n, 1.0 if noaa_ar > 0 else 0.0, dtype=np.float32)

    feats = np.stack(
        [
            log_xb_mean,
            log_xb_max,
            log_xa_mean,
            log_xa_max,
            d_log_xrsb,
            d2_log_xrsb,
            temp_mean,
            temp_max,
            roll_max_1h,
            roll_max_3h,
            roll_max_6h,
            roll_max_12h,
            roll_std_3h,
            roll_temp_3h,
            cum_c,
            cum_m,
            cum_x,
            log_mins,
            sin_lat,
            cos_lon,
            is_ar,
        ],
        axis=1,
    ).astype(np.float32)

    return feats, log_xb_max


def slice_contiguous_windows(
    feats: np.ndarray,
    log_xb_max: np.ndarray,
    valid: np.ndarray,
    bar_id: np.ndarray,
    bar_end_min: np.ndarray,
    base_offset: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(bar_id)
    need = LOOKBACK_BARS + HORIZON_BARS
    if n < need:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float32)
        empty_b = np.empty(0, dtype=np.uint8)
        return empty_i, empty_i, empty_f, empty_b, empty_b

    all_fin = valid & np.all(np.isfinite(feats), axis=1)
    pref_fin = np.concatenate([[0], np.cumsum(all_fin.astype(np.int32))])
    pref_val_y = np.concatenate([[0], np.cumsum(valid.astype(np.int32))])

    starts = np.arange(0, n - need + 1, STRIDE_BARS, dtype=np.int64)
    contig_ok = (bar_id[starts + need - 1] - bar_id[starts]) == (need - 1)
    # All 144 lookback bars have finite features AND all 72 horizon bars have valid flux
    in_ok = (pref_fin[starts + LOOKBACK_BARS] - pref_fin[starts]) == LOOKBACK_BARS
    out_ok = (pref_val_y[starts + need] - pref_val_y[starts + LOOKBACK_BARS]) == HORIZON_BARS
    ok_starts = starts[contig_ok & in_ok & out_ok]

    if len(ok_starts) == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float32)
        empty_b = np.empty(0, dtype=np.uint8)
        return empty_i, empty_i, empty_f, empty_b, empty_b

    h_offsets = np.arange(LOOKBACK_BARS, need, dtype=np.int64)
    y_flux = log_xb_max[ok_starts[:, None] + h_offsets[None, :]].max(axis=1).astype(np.float32)
    y_flare = (y_flux >= -5.0).astype(np.uint8)
    y_xflare = (y_flux >= -4.0).astype(np.uint8)
    t_end = bar_end_min[ok_starts + LOOKBACK_BARS - 1]
    global_starts = ok_starts + base_offset

    return global_starts, t_end, y_flux, y_flare, y_xflare


def contiguous_false_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    quiet = ~mask
    if not quiet.any():
        return []
    padded = np.concatenate([[False], quiet, [False]])
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


def run_pipeline() -> dict:
    t0_wall = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    streams = load_satellite_streams()
    episodes, ar_flares, quiet_flares = load_flare_catalog()

    ar_groups: dict[tuple[int, int], dict[str, np.ndarray]] = {}
    for (ar, ep), g in ar_flares.groupby(["noaa_ar", "ep_id"]):
        g_sorted = g.sort_values("start_min")
        g_loc = g_sorted.dropna(subset=["ar_lat", "ar_lon"])
        ar_groups[(int(ar), int(ep))] = {
            "starts": g_sorted["start_min"].to_numpy(dtype=np.int64),
            "is_c": g_sorted["is_C"].to_numpy(dtype=np.int8),
            "is_m": g_sorted["is_M"].to_numpy(dtype=np.int8),
            "is_x": g_sorted["is_X"].to_numpy(dtype=np.int8),
            "is_cplus": g_sorted["is_Cplus"].to_numpy(dtype=np.int8),
            "loc_starts": g_loc["start_min"].to_numpy(dtype=np.int64),
            "loc_lats": g_loc["ar_lat"].to_numpy(dtype=np.float32),
            "loc_lons": g_loc["ar_lon"].to_numpy(dtype=np.float32),
        }

    q_starts = quiet_flares["start_min"].to_numpy(dtype=np.int64)
    q_c = quiet_flares["is_C"].to_numpy(dtype=np.int8)
    q_m = quiet_flares["is_M"].to_numpy(dtype=np.int8)
    q_x = quiet_flares["is_X"].to_numpy(dtype=np.int8)
    q_cplus = quiet_flares["is_Cplus"].to_numpy(dtype=np.int8)
    empty_loc_t = np.empty(0, dtype=np.int64)
    empty_loc_f = np.empty(0, dtype=np.float32)

    feat_chunks, time_chunks = [], []
    win_starts, win_t_end, win_y_flux, win_y_flare, win_y_xflare = [], [], [], [], []
    win_sat_id, win_ar = [], []

    total_bars, total_ar_bars, total_quiet_bars = 0, 0, 0

    for sat_id, sdata in streams.items():
        bar_all = sdata["bar_id"]
        end_all = sdata["bar_end_min"]
        xb_mean_all = sdata["xrsb_mean"]
        xb_max_all = sdata["xrsb_max"]
        xa_mean_all = sdata["xrsa_mean"]
        xa_max_all = sdata["xrsa_max"]
        val_all = sdata["valid"]

        sat_b0 = int(bar_all[0])
        n_sat = len(bar_all)
        covered = np.zeros(n_sat, dtype=bool)

        for ep in episodes.itertuples():
            i0 = max(0, int(ep.w_start_bar) - sat_b0)
            i1 = min(n_sat, int(ep.w_end_bar) - sat_b0 + 1)
            if i1 <= i0:
                continue
            covered[i0:i1] = True
            total_ar_bars += (i1 - i0)

            gdata = ar_groups[(int(ep.noaa_ar), int(ep.ep_id))]
            b_seg = bar_all[i0:i1]
            e_seg = end_all[i0:i1]
            v_seg = val_all[i0:i1]

            feats, log_xb_max = compute_group_features(
                b_seg,
                e_seg,
                xb_mean_all[i0:i1],
                xb_max_all[i0:i1],
                xa_mean_all[i0:i1],
                xa_max_all[i0:i1],
                v_seg,
                int(ep.noaa_ar),
                gdata["starts"],
                gdata["is_c"],
                gdata["is_m"],
                gdata["is_x"],
                gdata["is_cplus"],
                gdata["loc_starts"],
                gdata["loc_lats"],
                gdata["loc_lons"],
            )
            ws, te, yf, yfl, yxf = slice_contiguous_windows(
                feats, log_xb_max, v_seg, b_seg, e_seg, total_bars
            )
            feat_chunks.append(feats)
            time_chunks.append(e_seg)
            total_bars += len(b_seg)

            if len(ws) > 0:
                win_starts.append(ws)
                win_t_end.append(te)
                win_y_flux.append(yf)
                win_y_flare.append(yfl)
                win_y_xflare.append(yxf)
                win_sat_id.append(np.full(len(ws), sat_id, dtype=np.uint8))
                win_ar.append(np.full(len(ws), int(ep.noaa_ar), dtype=np.int32))

        for i0, i1 in contiguous_false_runs(covered):
            total_quiet_bars += (i1 - i0)
            b_seg = bar_all[i0:i1]
            e_seg = end_all[i0:i1]
            v_seg = val_all[i0:i1]

            feats, log_xb_max = compute_group_features(
                b_seg,
                e_seg,
                xb_mean_all[i0:i1],
                xb_max_all[i0:i1],
                xa_mean_all[i0:i1],
                xa_max_all[i0:i1],
                v_seg,
                0,
                q_starts,
                q_c,
                q_m,
                q_x,
                q_cplus,
                empty_loc_t,
                empty_loc_f,
                empty_loc_f,
            )
            ws, te, yf, yfl, yxf = slice_contiguous_windows(
                feats, log_xb_max, v_seg, b_seg, e_seg, total_bars
            )
            feat_chunks.append(feats)
            time_chunks.append(e_seg)
            total_bars += len(b_seg)

            if len(ws) > 0:
                win_starts.append(ws)
                win_t_end.append(te)
                win_y_flux.append(yf)
                win_y_flare.append(yfl)
                win_y_xflare.append(yxf)
                win_sat_id.append(np.full(len(ws), sat_id, dtype=np.uint8))
                win_ar.append(np.full(len(ws), 0, dtype=np.int32))

    features = np.concatenate(feat_chunks, axis=0)
    row_times = np.concatenate(time_chunks, axis=0)
    del feat_chunks, time_chunks

    all_starts = np.concatenate(win_starts)
    all_t_end = np.concatenate(win_t_end)
    all_y_flux = np.concatenate(win_y_flux)
    all_y_flare = np.concatenate(win_y_flare)
    all_y_xflare = np.concatenate(win_y_xflare)
    all_sat_id = np.concatenate(win_sat_id)
    all_ar = np.concatenate(win_ar)

    horizon_mins = HORIZON_BARS * BAR_MINS
    train_mask = (all_t_end + horizon_mins) < VAL_START_MIN
    val_mask = (all_t_end >= VAL_START_MIN) & ((all_t_end + horizon_mins) < TEST_START_MIN)
    test_mask = all_t_end >= TEST_START_MIN

    # StandardScaler fit strictly on finite training rows (< 2024-01-01)
    fit_row_mask = (row_times < VAL_START_MIN) & np.all(np.isfinite(features), axis=1)
    scaler = StandardScaler()
    scaler.fit(features[fit_row_mask])

    mean = scaler.mean_.astype(np.float32)
    scale = np.where(scaler.scale_ < 1e-6, 1.0, scaler.scale_).astype(np.float32)
    chunk = 500_000
    for s in range(0, len(features), chunk):
        e = min(s + chunk, len(features))
        features[s:e] = (features[s:e] - mean) / scale

    np.save(OUT_DIR / "features.npy", features)
    np.savez(OUT_DIR / "scaler_params.npz", mean=mean, scale=scale, feature_names=np.array(FEATURE_NAMES))

    def pack_split(mask: np.ndarray) -> dict[str, np.ndarray]:
        idx = np.where(mask)[0]
        order = np.argsort(all_t_end[idx], kind="mergesort")
        idx = idx[order]
        return {
            "starts": all_starts[idx],
            "t_end": all_t_end[idx],
            "y_flux": all_y_flux[idx],
            "y_flare": all_y_flare[idx],
            "y_xflare": all_y_xflare[idx],
            "sat_id": all_sat_id[idx],
            "noaa_ar": all_ar[idx],
        }

    tr = pack_split(train_mask)
    va = pack_split(val_mask)
    te = pack_split(test_mask)

    np.savez(
        OUT_DIR / "windows.npz",
        train_starts=tr["starts"],
        train_t_end=tr["t_end"],
        train_y_flux=tr["y_flux"],
        train_y_flare=tr["y_flare"],
        train_y_xflare=tr["y_xflare"],
        train_sat_id=tr["sat_id"],
        train_noaa_ar=tr["noaa_ar"],
        val_starts=va["starts"],
        val_t_end=va["t_end"],
        val_y_flux=va["y_flux"],
        val_y_flare=va["y_flare"],
        val_y_xflare=va["y_xflare"],
        val_sat_id=va["sat_id"],
        val_noaa_ar=va["noaa_ar"],
        test_starts=te["starts"],
        test_t_end=te["t_end"],
        test_y_flux=te["y_flux"],
        test_y_flare=te["y_flare"],
        test_y_xflare=te["y_xflare"],
        test_sat_id=te["sat_id"],
        test_noaa_ar=te["noaa_ar"],
    )

    def split_stats(d: dict[str, np.ndarray]) -> dict:
        n_w = int(len(d["starts"]))
        n_pos = int(d["y_flare"].sum())
        n_x = int(d["y_xflare"].sum())
        return {
            "windows": n_w,
            "positives_M_plus": n_pos,
            "negatives": n_w - n_pos,
            "positive_rate_pct": round(100.0 * n_pos / max(1, n_w), 3),
            "positives_X_class": n_x,
            "ar_windows": int((d["noaa_ar"] > 0).sum()),
            "quiet_windows": int((d["noaa_ar"] == 0).sum()),
            "date_start": str(pd.to_datetime(int(d["t_end"][0]), unit="m")) if n_w else None,
            "date_end": str(pd.to_datetime(int(d["t_end"][-1]), unit="m")) if n_w else None,
        }

    summary = {
        "bar_mins": BAR_MINS,
        "total_stacked_bars": int(total_bars),
        "total_ar_bars": int(total_ar_bars),
        "total_quiet_bars": int(total_quiet_bars),
        "lookback_bars": LOOKBACK_BARS,
        "horizon_bars": HORIZON_BARS,
        "stride_bars": STRIDE_BARS,
        "num_features": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "train_2017_2023": split_stats(tr),
        "val_2024": split_stats(va),
        "test_2025_2026": split_stats(te),
        "elapsed_seconds": round(time.time() - t0_wall, 1),
    }

    with open(OUT_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== GOES SOLAR BDH v2 (5-MIN BARS) DATASET SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_pipeline()
