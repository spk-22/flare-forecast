"""
pretrain_goes_solexs21.py -- Clean Stage-1 Pre-Training of BDHv2 on 2017-2026 GOES
converted deterministically into the exact 21 SoLEXS photon-count features.

Key design choices (requested 2-stage GOES -> SoLEXS workflow, NO noisy synthetic 1s stage):
  1. Loads GOES-18 & GOES-16 1-minute XRSB flux (`data_goes/`, 2017 -> 2026-01-31).
  2. Excludes ALL UTC dates present in `data_dsolexs_processed/pradan_solexs_60m_dualhead.csv`
     (plus everything >= 2026-02-01) so there is ZERO leakage into PRADAN Val or Held-Out Test.
  3. Maps GOES XRSB flux (W/m^2) deterministically to SoLEXS-equivalent photon counts/s
     via the calibrated isotonic piecewise log-linear transfer curve (`calibration_report.json`)
     with ZERO artificial Fano/Poisson noise injection.
  4. Resamples to 5-minute bins and computes the EXACT same 21 `SOLEXS_FEATURE_COLS` and
     60-minute forward targets (`target_flare_alert_60m`, `target_log10_peak_60m`).
  5. Pre-trains `BDHv2(num_features=21)` on GPU and saves:
       `src/solexs_benchmark/artifacts/bdhv2_goes_21f_pretrained.pt`
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import time
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from common import (
    ARTIFACTS_DIR,
    BIN_SEC,
    LOOKBACK_BINS,
    ROOT_DIR,
    SOLEXS_ALERT_FLUX,
    SOLEXS_FEATURE_COLS,
    SequenceWindowDataset,
    compute_all_metrics,
    format_metrics_line,
    resolve_device,
    set_seed,
    tune_threshold_on_val,
)
from model_bdh import BDHConfig, BDHv2

DATA_GOES = ROOT_DIR / "data_goes"
CALIB_JSON = ROOT_DIR / "calibration_report.json"
PRADAN_CSV = ROOT_DIR / "data_dsolexs_processed" / "pradan_solexs_60m_dualhead.csv"
FLARE_CATALOG = DATA_GOES / "sci_xrsf-l2-flrpt_geo_s19950103_e20261127_v1-0-1.csv"

GOES_EPOCH = pd.Timestamp("2000-01-01 12:00:00", tz="UTC")
UNIX_EPOCH = pd.Timestamp("1970-01-01 00:00:00", tz="UTC")
GOES_TO_UNIX_SEC = int((GOES_EPOCH - UNIX_EPOCH).total_seconds())
HORIZON_BINS = 12
MIN_GOES_SAMPLES_5M = 3


def classify_solexs_num(val: float) -> int:
    if val < 150.0:
        return 0
    if val < 750.0:
        return 1
    if val < 3500.0:
        return 2
    if val < 18000.0:
        return 3
    return 4


def rolling_ols_slope(arr: np.ndarray, window: int) -> np.ndarray:
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < window:
        return out
    x = np.arange(window, dtype=np.float64)
    xc = x - x.mean()
    denom = float(np.sum(xc ** 2))
    windows = np.lib.stride_tricks.sliding_window_view(arr, window)
    out[window - 1 :] = (windows @ xc) / denom
    return out


def apply_calibrated_transfer(xrsb_arr: np.ndarray, calib: dict) -> np.ndarray:
    """Deterministic GOES XRSB (W/m^2) -> SoLEXS photon counts/s (no added Fano jitter)."""
    knot_lx = np.array(calib["knot_lx"], dtype=np.float64)
    knot_ly = np.array(calib["knot_ly"], dtype=np.float64)
    log_x = np.log10(np.maximum(xrsb_arr, 1e-12))
    y = np.interp(log_x, knot_lx, knot_ly)
    below = log_x < knot_lx[0]
    above = log_x > knot_lx[-1]
    y[below] = knot_ly[0] + float(calib["lo_slope"]) * (log_x[below] - knot_lx[0])
    y[above] = knot_ly[-1] + float(calib["hi_slope"]) * (log_x[above] - knot_lx[-1])
    return np.power(10.0, y)


def load_goes_as_solexs21(max_date: str = "2026-01-31") -> pd.DataFrame:
    with open(CALIB_JSON, "r", encoding="utf-8") as f:
        calib = json.load(f)["calibration_params"]

    # Exclude all PRADAN SoLEXS UTC dates so zero overlap exists with Stage 2
    pradan_dates = set(
        pd.read_csv(PRADAN_CSV, usecols=["date_utc"])["date_utc"].dropna().astype(str).unique().tolist()
    )

    def _read_sat(pattern: str, prefix: str) -> pd.DataFrame:
        parts: list[pd.DataFrame] = []
        for nc_path in sorted(DATA_GOES.glob(pattern)):
            with nc.Dataset(nc_path) as ds:
                t_sec = np.round(
                    np.asarray(ds.variables["time"][:], dtype=np.float64) + GOES_TO_UNIX_SEC
                ).astype(np.int64)
                xb = np.ma.filled(ds.variables["xrsb_flux"][:], np.nan).astype(np.float64)
                bf = np.ma.filled(ds.variables["xrsb_flag"][:], 255).astype(np.int64)
                parts.append(pd.DataFrame({"min_ts": (t_sec // 60) * 60, f"xrsb_{prefix}": xb, f"bf_{prefix}": bf}))
        df = pd.concat(parts, ignore_index=True)
        bad = (df[f"bf_{prefix}"] != 0) | (~np.isfinite(df[f"xrsb_{prefix}"])) | (df[f"xrsb_{prefix}"] <= 0.0)
        df.loc[bad, f"xrsb_{prefix}"] = np.nan
        return df.drop_duplicates(subset=["min_ts"], keep="first")[["min_ts", f"xrsb_{prefix}"]]

    g16 = _read_sat("sci_xrsf-l2-avg1m_g16_y*_v2-2-2.nc", "g16")
    g18 = _read_sat("sci_xrsf-l2-avg1m_g18_y*_v2-2-2.nc", "g18")
    g = g16.merge(g18, on="min_ts", how="outer").sort_values("min_ts").reset_index(drop=True)
    g["xrsb"] = g["xrsb_g18"].fillna(g["xrsb_g16"])
    g = g.dropna(subset=["xrsb"]).copy()

    # Despike isolated 1-minute magnetospheric outliers (>5x both neighbors & >1e-5)
    xb = g["xrsb"].to_numpy()
    prev_x, next_x = np.roll(xb, 1), np.roll(xb, -1)
    spike = (xb > 5.0 * prev_x) & (xb > 5.0 * next_x) & (xb > 1e-5)
    spike[0] = spike[-1] = False
    if spike.any():
        g = g[~spike].copy()

    g["date_utc"] = pd.to_datetime(g["min_ts"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
    g = g[(g["date_utc"] <= max_date) & (~g["date_utc"].isin(pradan_dates))].copy()
    print(f"[GOES->SoLEXS21] Clean 1m minutes={len(g):,} across {g['date_utc'].nunique():,} non-PRADAN days (<= {max_date})")

    # Deterministic GOES XRSB -> SoLEXS photon counts/s
    g["solexs_cnt"] = apply_calibrated_transfer(g["xrsb"].to_numpy(dtype=np.float64), calib)

    # GOES C/M/X event catalog (matches build_pradan_solexs_datasets.py bin mapping)
    fl = pd.read_csv(FLARE_CATALOG, low_memory=False)
    fl["t_start"] = pd.to_datetime(fl["start_time"], utc=True)
    fl["t_peak"] = pd.to_datetime(fl["time"], utc=True)
    fl = fl[fl["t_peak"] >= "2017-01-01"].copy()
    fl["cls"] = fl["flare_class"].astype(str).str.strip().str[0].str.upper()
    fl_c = fl[fl["cls"].isin(["C", "M", "X"])]
    sb = ((fl_c["t_start"] - UNIX_EPOCH).dt.total_seconds().to_numpy(dtype=np.int64) // BIN_SEC) * BIN_SEC
    pb = ((fl_c["t_peak"] - UNIX_EPOCH).dt.total_seconds().to_numpy(dtype=np.int64) // BIN_SEC) * BIN_SEC
    event_bins = set(sb.tolist()) | set(pb.tolist())

    g["bin_ts"] = (g["min_ts"].to_numpy(dtype=np.int64) // BIN_SEC) * BIN_SEC
    grp = g.groupby("bin_ts", sort=True)["solexs_cnt"]
    df_5m = pd.DataFrame(
        {
            "bin_ts": grp.count().index.to_numpy(dtype=np.int64),
            # Scale 1-min sample count (up to 5) x 60 -> 300s-equivalent cadence
            "sample_count": (grp.count().to_numpy(dtype=np.int64) * 60),
            "solexs_mean": grp.mean().to_numpy(dtype=np.float64),
            "solexs_max": grp.max().to_numpy(dtype=np.float64),
            "solexs_std": grp.std(ddof=1).fillna(0.0).to_numpy(dtype=np.float64),
            "solexs_median": grp.median().to_numpy(dtype=np.float64),
            "solexs_p95": grp.quantile(0.95).to_numpy(dtype=np.float64),
        }
    )
    df_5m = df_5m[df_5m["sample_count"] >= MIN_GOES_SAMPLES_5M * 60].sort_values("bin_ts").reset_index(drop=True)
    df_5m["date_utc"] = pd.to_datetime(df_5m["bin_ts"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
    df_5m["has_flare_event_bin"] = df_5m["bin_ts"].isin(event_bins).astype(np.int64)

    diffs = df_5m["bin_ts"].diff().fillna(BIN_SEC)
    df_5m["segment_id"] = (diffs != BIN_SEC).cumsum().astype(np.int64)

    eps = 1e-6
    chunks: list[pd.DataFrame] = []
    for _, seg in df_5m.groupby("segment_id", sort=True):
        if len(seg) < LOOKBACK_BINS + HORIZON_BINS:
            continue
        seg = seg.sort_values("bin_ts").reset_index(drop=True)

        mean_arr = seg["solexs_mean"].to_numpy(dtype=np.float64)
        max_arr = seg["solexs_max"].to_numpy(dtype=np.float64)
        med_arr = seg["solexs_median"].to_numpy(dtype=np.float64)
        p95_arr = seg["solexs_p95"].to_numpy(dtype=np.float64)
        log_max = np.log10(np.maximum(max_arr, 1.0))

        s_mean, s_max, s_med = pd.Series(mean_arr), pd.Series(max_arr), pd.Series(med_arr)
        bg_mean_2h = s_mean.rolling(LOOKBACK_BINS, min_periods=LOOKBACK_BINS).mean().to_numpy()
        bg_median_2h = s_med.rolling(LOOKBACK_BINS, min_periods=LOOKBACK_BINS).median().to_numpy()
        roll_max_2h = s_max.rolling(LOOKBACK_BINS, min_periods=LOOKBACK_BINS).max().to_numpy()
        roll_std_2h = s_mean.rolling(LOOKBACK_BINS, min_periods=LOOKBACK_BINS).std(ddof=1).to_numpy()

        seg["log10_solexs_mean"] = np.log10(np.maximum(mean_arr, 1.0))
        seg["log10_solexs_max"] = log_max
        seg["bg_mean_2h"] = bg_mean_2h
        seg["bg_median_2h"] = bg_median_2h
        seg["roll_max_2h"] = roll_max_2h
        seg["roll_std_2h"] = roll_std_2h
        seg["mean_to_bg_ratio_2h"] = mean_arr / np.maximum(bg_mean_2h, eps)
        seg["peak_to_bg_ratio_2h"] = max_arr / np.maximum(bg_median_2h, eps)
        seg["p95_to_bg_ratio_2h"] = p95_arr / np.maximum(bg_median_2h, eps)
        seg["zscore_2h"] = (mean_arr - bg_mean_2h) / np.maximum(roll_std_2h, eps)
        seg["slope_mean_2h"] = rolling_ols_slope(mean_arr, LOOKBACK_BINS)
        seg["slope_max_2h"] = rolling_ols_slope(max_arr, LOOKBACK_BINS)
        seg["slope_log10_max_2h"] = rolling_ols_slope(log_max, LOOKBACK_BINS)
        seg["current_flare_class_num"] = np.array([classify_solexs_num(v) for v in max_arr], dtype=np.int64)

        n = len(seg)
        fut_max = np.full(n, np.nan, dtype=np.float64)
        fut_evt = np.full(n, np.nan, dtype=np.float64)
        max_win = np.lib.stride_tricks.sliding_window_view(max_arr, HORIZON_BINS)
        evt_win = np.lib.stride_tricks.sliding_window_view(seg["has_flare_event_bin"].to_numpy(dtype=np.int64), HORIZON_BINS)
        vf = n - HORIZON_BINS
        fut_max[:vf] = max_win[1:].max(axis=1)
        fut_evt[:vf] = (evt_win[1:].sum(axis=1) > 0).astype(np.float64)

        seg["target_max_solexs_60m"] = fut_max
        seg["target_log10_peak_60m"] = np.log10(np.maximum(fut_max, 1.0))
        seg["target_flare_alert_60m"] = np.where(
            np.isnan(fut_max), np.nan, ((fut_max >= SOLEXS_ALERT_FLUX) | (fut_evt == 1.0)).astype(np.float64)
        )
        chunks.append(seg)

    out = pd.concat(chunks, ignore_index=True)
    out = out.dropna(subset=SOLEXS_FEATURE_COLS + ["target_log10_peak_60m", "target_flare_alert_60m"]).reset_index(drop=True)
    out["target_flare_alert_60m"] = out["target_flare_alert_60m"].astype(np.int64)
    diffs_out = out["bin_ts"].diff().fillna(BIN_SEC)
    out["segment_id"] = (diffs_out != BIN_SEC).cumsum().astype(np.int64)
    return out


@torch.no_grad()
def eval_goes(model: BDHv2, loader: DataLoader, device: torch.device, pos_weight: float, aux_pw: float, args: argparse.Namespace):
    model.eval()
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    bce_aux = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([aux_pw], device=device))
    huber = nn.HuberLoss(delta=0.25)
    loss_sum, n_tot, fr_sum = 0.0, 0, 0.0
    probs_l, peaks_l = [], []
    for xb, ya, yp, yx in loader:
        xb, ya, yp, yx = xb.to(device, non_blocking=True), ya.to(device, non_blocking=True), yp.to(device, non_blocking=True), yx.to(device, non_blocking=True)
        out = model.forward_with_internals(xb)
        loss = bce(out["alert_logit"], ya) + 0.5 * huber(out["peak_pred"], yp) + 0.3 * bce_aux(out["aux_phys_logit"], yx) + args.sparsity_weight * out["sparsity_loss"]
        bs = xb.size(0)
        loss_sum += float(loss.item()) * bs
        n_tot += bs
        fr_sum += float(torch.stack(out["layer_firing_rates"], dim=0).mean().item()) * bs
        probs_l.append(torch.sigmoid(out["alert_logit"]).cpu().numpy())
        peaks_l.append(out["peak_pred"].cpu().numpy())
    return loss_sum / max(1, n_tot), np.concatenate(probs_l), np.concatenate(peaks_l), fr_sum / max(1, n_tot)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1 Clean Pre-Training of BDHv2 on Calibrated 21-Feature GOES")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--dropout", type=float, default=0.20)
    p.add_argument("--sparsity-weight", type=float, default=0.06)
    p.add_argument("--max-date", type=str, default="2026-01-31")
    p.add_argument("--val-start", type=str, default="2023-07-01")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_goes_as_solexs21(max_date=args.max_date)
    bin_ts = df["bin_ts"].to_numpy(dtype=np.int64)
    seg_id = df["segment_id"].to_numpy(dtype=np.int64)
    dates = df["date_utc"].to_numpy()

    end_c = np.arange(LOOKBACK_BINS - 1, len(df), args.stride, dtype=np.int64)
    start_c = end_c - (LOOKBACK_BINS - 1)
    valid = (seg_id[end_c] == seg_id[start_c]) & ((bin_ts[end_c] - bin_ts[start_c]) == (LOOKBACK_BINS - 1) * BIN_SEC)
    end_idx = end_c[valid]

    tr_mask = dates[end_idx] < args.val_start
    va_mask = dates[end_idx] >= args.val_start
    tr_idx, va_idx = end_idx[tr_mask], end_idx[va_mask]

    X_raw = df[SOLEXS_FEATURE_COLS].to_numpy(dtype=np.float32)
    tr_row_mask = dates < args.val_start
    mean = np.mean(X_raw[tr_row_mask], axis=0, dtype=np.float64)
    std = np.std(X_raw[tr_row_mask], axis=0, dtype=np.float64)
    std = np.where(std < 1e-6, 1.0, std)
    X_scaled = np.clip((X_raw - mean) / std, -20.0, 20.0).astype(np.float32)

    ya = df["target_flare_alert_60m"].to_numpy(dtype=np.float32)
    yp = df["target_log10_peak_60m"].to_numpy(dtype=np.float32)
    yx = (df["target_max_solexs_60m"].to_numpy(dtype=np.float32) >= SOLEXS_ALERT_FLUX).astype(np.float32)

    tr_ds = SequenceWindowDataset(X_scaled, tr_idx, ya, yp, yx, LOOKBACK_BINS)
    va_ds = SequenceWindowDataset(X_scaled, va_idx, ya, yp, yx, LOOKBACK_BINS)
    pin = device.type == "cuda"
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, pin_memory=pin)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, pin_memory=pin)

    pos_rate = float(ya[tr_idx].mean())
    aux_rate = float(yx[tr_idx].mean())
    pos_weight = min(5.0, (1.0 - pos_rate) / max(pos_rate, 1e-4))
    aux_pw = min(8.0, (1.0 - aux_rate) / max(aux_rate, 1e-4))

    cfg = BDHConfig(
        num_features=len(SOLEXS_FEATURE_COLS),
        d_model=96,
        n_neurons=1536,
        n_heads=4,
        n_layers=2,
        max_seq_len=LOOKBACK_BINS,
        dropout=args.dropout,
        alert_threshold_log10=math.log10(SOLEXS_ALERT_FLUX),
    )
    model = BDHv2(cfg).to(device)
    print(f"[GOES-21f Pretrain] Rows={len(df):,} | Train={len(tr_ds):,} (pos={100*pos_rate:.2f}%) | Val={len(va_ds):,} (pos={100*ya[va_idx].mean():.2f}%) | device={device}")

    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    bce_aux = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([aux_pw], device=device))
    huber = nn.HuberLoss(delta=0.25)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    best_pr, best_state, best_tau = -1.0, copy.deepcopy(model.state_dict()), 0.5
    history = []
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss_s, tr_n = 0.0, 0
        for xb, yab, ypb, yxb in tr_loader:
            xb, yab, ypb, yxb = xb.to(device, non_blocking=True), yab.to(device, non_blocking=True), ypb.to(device, non_blocking=True), yxb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            al, pp, ax, sp = model(xb)
            loss = bce(al, yab) + 0.5 * huber(pp, ypb) + 0.3 * bce_aux(ax, yxb) + args.sparsity_weight * sp
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            bs = xb.size(0)
            tr_loss_s += float(loss.item()) * bs
            tr_n += bs
        sched.step()
        tr_loss = tr_loss_s / max(1, tr_n)
        va_loss, va_p, va_pk, mfr = eval_goes(model, va_loader, device, pos_weight, aux_pw, args)
        tau_ep = tune_threshold_on_val(ya[va_idx], va_p)
        m = compute_all_metrics(ya[va_idx], yp[va_idx], va_p, va_pk, tau_ep)
        m["mean_firing_rate"] = float(mfr)
        history.append({"epoch": ep, "train_loss": tr_loss, "val_loss": va_loss, **m})
        print(
            f"Epoch {ep:02d}/{args.epochs:02d} ({time.time()-t0:.1f}s) | Loss={tr_loss:.4f}/{va_loss:.4f} | "
            f"Val Acc={100*m['accuracy']:.2f}% Prec={100*m['precision']:.2f}% Rec={100*m['recall']:.2f}% | "
            f"PR={m['pr_auc']:.4f} TSS={m['tss']:.4f} HSS={m['hss']:.4f} RMSE={m['peak_rmse']:.4f} Fire={100*mfr:.1f}%"
        )
        if m["pr_auc"] > best_pr:
            best_pr = m["pr_auc"]
            best_state = copy.deepcopy(model.state_dict())
            best_tau = tau_ep

    out_ckpt = ARTIFACTS_DIR / "bdhv2_goes_21f_pretrained.pt"
    torch.save(
        {
            "config": dataclasses.asdict(cfg),
            "feature_cols": SOLEXS_FEATURE_COLS,
            "model_state_dict": best_state,
            "scaler_mean": mean.astype(np.float32),
            "scaler_std": std.astype(np.float32),
            "threshold": best_tau,
            "history": history,
        },
        out_ckpt,
    )
    print(f"\n[GOES-21f Pretrain] Saved clean GOES-pretrained checkpoint: {out_ckpt} (Best Val PR-AUC={best_pr:.4f})")


if __name__ == "__main__":
    main()
