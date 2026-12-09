"""
train_stage1_goes.py -- Stage 1: 10-Year GOES Pre-Training for BDHv2.

Loads 1-minute GOES-16 & GOES-18 XRSF NetCDF archives (2017-2026) from `data_goes/`,
merges them cleanly (excluding the 35 real SoLEXS UTC dates to prevent leakage into
Stage 3), resamples into 5-minute bins, computes 2-hour causal physics features and
60-minute forward targets per contiguous segment, and trains BDHv2 from scratch
on chronological 2017-2024 Train / 2025-2026 Val splits using:
  - Focal BCE Loss (gamma=1.5) on primary alert_head
  - Huber Loss on peak_head (weighted 0.5)
  - Focal BCE Loss (gamma=1.5) on auxiliary physical flare head (weighted 0.3)
  - L1 Sparsity regularization (weighted 0.05)

Outputs:
  - checkpoints/bdh_stage1_goes.pt
  - checkpoints/stage1_metrics.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import random
import time
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

from model_bdh import BDHConfig, BDHv2

ROOT = Path(__file__).resolve().parent
DATA_GOES = ROOT / "data_goes"
REAL_SOLEXS_CSV = ROOT / "solexs_60m_dualhead.csv"
CHECKPOINTS_DIR = ROOT / "checkpoints"

GOES_EPOCH = pd.Timestamp("2000-01-01 12:00:00", tz="UTC")
UNIX_EPOCH = pd.Timestamp("1970-01-01 00:00:00", tz="UTC")
GOES_TO_UNIX_SEC = int((GOES_EPOCH - UNIX_EPOCH).total_seconds())

BIN_SEC = 300
MIN_SAMPLES_PER_5M = 3
LOOKBACK_BINS = 24
HORIZON_BINS = 12
M_CLASS_FLUX = 1e-5

GOES_FEATURE_COLS = [
    "sample_count",
    "xrsb_mean",
    "xrsb_max",
    "xrsb_std",
    "xrsb_median",
    "xrsb_p95",
    "xrsa_mean",
    "xrsa_max",
    "temp_ratio",
    "has_flare_event_bin",
    "log10_xrsb_mean",
    "log10_xrsb_max",
    "log10_xrsa_mean",
    "log10_xrsa_max",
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
]

DEFAULT_REAL_SOLEXS_DATES = {
    "2024-10-25",
    "2025-03-20", "2025-03-22", "2025-03-23", "2025-03-27",
    "2025-03-28", "2025-03-29", "2025-03-30", "2025-03-31",
    "2025-09-01", "2025-09-02", "2025-09-03", "2025-09-04", "2025-09-05",
    "2025-09-06", "2025-09-07", "2025-09-08", "2025-09-09", "2025-09-10",
    "2025-09-11", "2025-09-12", "2025-09-13", "2025-09-15", "2025-09-16",
    "2025-09-17", "2025-09-18", "2025-09-19", "2025-09-20", "2025-09-23",
    "2025-09-25", "2025-09-30", "2025-10-01", "2025-10-02", "2025-10-03",
    "2026-06-20",
}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def get_real_solexs_dates() -> set[str]:
    if REAL_SOLEXS_CSV.exists():
        dates = pd.read_csv(REAL_SOLEXS_CSV, usecols=["date_utc"])["date_utc"].unique().tolist()
        return set(str(d) for d in dates)
    return set(DEFAULT_REAL_SOLEXS_DATES)


def rolling_ols_slope(arr: np.ndarray, window: int) -> np.ndarray:
    """Vectorized OLS linear slope over trailing `window` bins."""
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


class SequenceWindowDataset(Dataset):
    """
    Zero-copy causal window dataset slicing (T=24, F) windows from a contiguous
    2D feature matrix (N_rows, F), returning (x, y_alert, y_peak, y_aux_phys).
    """

    def __init__(
        self,
        features: np.ndarray,
        end_indices: np.ndarray,
        y_alert: np.ndarray,
        y_peak: np.ndarray,
        y_aux_phys: np.ndarray | None = None,
        lookback: int = LOOKBACK_BINS,
    ):
        self.features = features
        self.end_indices = end_indices.astype(np.int64)
        self.y_alert = y_alert.astype(np.float32)
        self.y_peak = y_peak.astype(np.float32)
        self.y_aux_phys = (
            y_aux_phys.astype(np.float32) if y_aux_phys is not None else self.y_alert
        )
        self.lookback = int(lookback)

    def __len__(self) -> int:
        return len(self.end_indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        end = int(self.end_indices[idx])
        start = end - self.lookback + 1
        x = torch.from_numpy(self.features[start : end + 1].copy())
        ya = torch.tensor(self.y_alert[end], dtype=torch.float32)
        yp = torch.tensor(self.y_peak[end], dtype=torch.float32)
        yx = torch.tensor(self.y_aux_phys[end], dtype=torch.float32)
        return x, ya, yp, yx


def build_contiguous_window_indices(
    df: pd.DataFrame,
    lookback: int = LOOKBACK_BINS,
    stride: int = 1,
) -> np.ndarray:
    """Return end indices where [end - lookback + 1 .. end] is strictly contiguous in one segment_id."""
    bin_ts = df["bin_ts"].to_numpy(dtype=np.int64)
    seg_id = df["segment_id"].to_numpy(dtype=np.int64)
    n = len(df)
    if n < lookback:
        return np.empty(0, dtype=np.int64)

    end_candidates = np.arange(lookback - 1, n, stride, dtype=np.int64)
    start_candidates = end_candidates - (lookback - 1)
    same_seg = seg_id[end_candidates] == seg_id[start_candidates]
    exact_span = (bin_ts[end_candidates] - bin_ts[start_candidates]) == ((lookback - 1) * BIN_SEC)
    return end_candidates[same_seg & exact_span]


def fit_standardizer(features: np.ndarray, train_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    train_slice = features[train_indices]
    mean = np.mean(train_slice, axis=0, dtype=np.float64)
    std = np.std(train_slice, axis=0, dtype=np.float64)
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_standardizer(features: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    scaled = (features - mean) / std
    return np.clip(scaled, -20.0, 20.0).astype(np.float32)


def focal_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: float = 1.0,
    gamma: float = 1.5,
) -> torch.Tensor:
    """Focal binary cross-entropy loss with positive class weighting."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    pt = targets * probs + (1.0 - targets) * (1.0 - probs)
    focal_weight = (1.0 - pt).clamp(min=1e-6).pow(gamma)
    alpha_weight = torch.where(targets > 0.5, pos_weight, 1.0)
    return (alpha_weight * focal_weight * bce).mean()


def compute_tss_hss(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    tpr = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    tss = tpr - fpr
    denom = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    hss = (2.0 * (tp * tn - fn * fp) / denom) if denom > 0 else 0.0
    return float(tss), float(hss)


def tune_threshold_tss_plus_hss(
    y_true: np.ndarray,
    probs: np.ndarray,
    tau_min: float = 0.05,
    tau_max: float = 0.95,
) -> float:
    """Find decision threshold tau in [tau_min, tau_max] maximizing (TSS + HSS)."""
    y_int = y_true.astype(np.int32)
    n_steps = max(11, int(round((tau_max - tau_min) / 0.005)) + 1)
    best_tau, best_score = 0.5 * (tau_min + tau_max), -2.0
    for tau in np.linspace(tau_min, tau_max, n_steps):
        pred = (probs >= tau).astype(np.int32)
        tss, hss = compute_tss_hss(y_int, pred)
        if (tss + hss) > best_score:
            best_score = tss + hss
            best_tau = float(tau)
    return best_tau


def evaluate_predictions(
    y_alert: np.ndarray,
    y_peak: np.ndarray,
    probs: np.ndarray,
    peak_preds: np.ndarray,
    fixed_threshold: float | None = None,
) -> dict[str, float | int]:
    """Compute ROC-AUC, PR-AUC, Accuracy, Precision, Recall, TSS, HSS, Peak RMSE, and CM."""
    y_true = y_alert.astype(np.int32)
    roc_auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else float("nan")
    pr_auc = float(average_precision_score(y_true, probs)) if len(np.unique(y_true)) > 1 else float("nan")
    peak_rmse = float(math.sqrt(mean_squared_error(y_peak, peak_preds)))

    tau = float(fixed_threshold) if fixed_threshold is not None else tune_threshold_tss_plus_hss(y_true, probs)
    pred_bin = (probs >= tau).astype(np.int32)
    tss, hss = compute_tss_hss(y_true, pred_bin)
    tn, fp, fn, tp = confusion_matrix(y_true, pred_bin, labels=[0, 1]).ravel()
    acc = float(accuracy_score(y_true, pred_bin))
    prec = float(precision_score(y_true, pred_bin, zero_division=0))
    rec = float(recall_score(y_true, pred_bin, zero_division=0))

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "tss": float(tss),
        "hss": float(hss),
        "threshold": tau,
        "peak_rmse": peak_rmse,
        "positive_rate": float(y_true.mean()),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


@torch.no_grad()
def run_inference(
    model: BDHv2,
    loader: DataLoader,
    device: torch.device,
    pos_weight_val: float = 1.0,
    aux_pos_weight_val: float = 1.0,
    peak_loss_weight: float = 0.5,
    aux_loss_weight: float = 0.3,
    sparsity_weight: float = 0.05,
    focal_gamma: float = 1.5,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Run evaluation loop returning (loss, y_alert, y_peak, probs, peak_preds, mean_firing_rate)."""
    model.eval()
    huber_fn = nn.HuberLoss(delta=0.25)

    total_loss = 0.0
    total_n = 0
    firing_sum = 0.0
    ya_all, yp_all, prob_all, pp_all = [], [], [], []

    for x, ya, yp, yx in loader:
        x = x.to(device, non_blocking=True)
        ya = ya.to(device, non_blocking=True)
        yp = yp.to(device, non_blocking=True)
        yx = yx.to(device, non_blocking=True)

        out = model.forward_with_internals(x)
        alert_logit = out["alert_logit"]
        peak_pred = out["peak_pred"]
        aux_logit = out["aux_phys_logit"]
        sparsity_loss = out["sparsity_loss"]

        loss = (
            focal_bce_with_logits(alert_logit, ya, pos_weight=pos_weight_val, gamma=focal_gamma)
            + peak_loss_weight * huber_fn(peak_pred, yp)
            + aux_loss_weight * focal_bce_with_logits(aux_logit, yx, pos_weight=aux_pos_weight_val, gamma=focal_gamma)
            + sparsity_weight * sparsity_loss
        )
        bs = x.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs

        mean_fr = torch.stack(out["layer_firing_rates"], dim=0).mean()
        firing_sum += float(mean_fr.item()) * bs

        ya_all.append(ya.cpu().numpy())
        yp_all.append(yp.cpu().numpy())
        prob_all.append(torch.sigmoid(alert_logit).cpu().numpy())
        pp_all.append(peak_pred.cpu().numpy())

    return (
        total_loss / max(1, total_n),
        np.concatenate(ya_all),
        np.concatenate(yp_all),
        np.concatenate(prob_all),
        np.concatenate(pp_all),
        firing_sum / max(1, total_n),
    )


def train_one_epoch(
    model: BDHv2,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    pos_weight_val: float,
    aux_pos_weight_val: float = 1.0,
    peak_loss_weight: float = 0.5,
    aux_loss_weight: float = 0.3,
    sparsity_weight: float = 0.05,
    focal_gamma: float = 1.5,
    grad_clip: float = 1.0,
    noise_std: float = 0.02,
    anchor_params: dict[str, torch.Tensor] | None = None,
    l2_anchor_weight: float = 0.0,
) -> float:
    """Train one epoch with Focal BCE + Huber + Auxiliary Physical Head + Sparsity (+ L2 anchor)."""
    model.train()
    huber_fn = nn.HuberLoss(delta=0.25)

    total_loss = 0.0
    total_n = 0
    for x, ya, yp, yx in loader:
        x = x.to(device, non_blocking=True)
        if noise_std > 0.0:
            x = x + noise_std * torch.randn_like(x)
        ya = ya.to(device, non_blocking=True)
        yp = yp.to(device, non_blocking=True)
        yx = yx.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        alert_logit, peak_pred, aux_logit, sparsity_loss = model(x)
        loss = (
            focal_bce_with_logits(alert_logit, ya, pos_weight=pos_weight_val, gamma=focal_gamma)
            + peak_loss_weight * huber_fn(peak_pred, yp)
            + aux_loss_weight * focal_bce_with_logits(aux_logit, yx, pos_weight=aux_pos_weight_val, gamma=focal_gamma)
            + sparsity_weight * sparsity_loss
        )
        if anchor_params is not None and l2_anchor_weight > 0.0:
            anchor_pen = sum(
                ((p - anchor_params[name]) ** 2).sum()
                for name, p in model.named_parameters()
                if p.requires_grad and name in anchor_params
            )
            loss = loss + l2_anchor_weight * anchor_pen

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        bs = x.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs

    return total_loss / max(1, total_n)


def load_goes_5m_dataframe(exclude_dates: set[str] | None = None) -> pd.DataFrame:
    """Build 10-year (2017-2026) 5-minute GOES XRSF DataFrame from `data_goes/`."""
    def _read_sat(pattern: str, prefix: str) -> pd.DataFrame:
        parts: list[pd.DataFrame] = []
        for nc_path in sorted(DATA_GOES.glob(pattern)):
            with nc.Dataset(nc_path) as ds:
                t_sec = np.round(
                    np.asarray(ds.variables["time"][:], dtype=np.float64) + GOES_TO_UNIX_SEC
                ).astype(np.int64)
                xa = np.ma.filled(ds.variables["xrsa_flux"][:], np.nan).astype(np.float64)
                xb = np.ma.filled(ds.variables["xrsb_flux"][:], np.nan).astype(np.float64)
                af = np.ma.filled(ds.variables["xrsa_flag"][:], 255).astype(np.int64)
                bf = np.ma.filled(ds.variables["xrsb_flag"][:], 255).astype(np.int64)
                parts.append(
                    pd.DataFrame(
                        {
                            "min_ts": (t_sec // 60) * 60,
                            f"xrsa_{prefix}": xa,
                            f"xrsb_{prefix}": xb,
                            f"af_{prefix}": af,
                            f"bf_{prefix}": bf,
                        }
                    )
                )
        df = pd.concat(parts, ignore_index=True)
        bad = (
            (df[f"af_{prefix}"] != 0)
            | (df[f"bf_{prefix}"] != 0)
            | (~np.isfinite(df[f"xrsa_{prefix}"]))
            | (~np.isfinite(df[f"xrsb_{prefix}"]))
            | (df[f"xrsa_{prefix}"] <= 0.0)
            | (df[f"xrsb_{prefix}"] <= 0.0)
        )
        df.loc[bad, [f"xrsa_{prefix}", f"xrsb_{prefix}"]] = np.nan
        return df.drop_duplicates(subset=["min_ts"], keep="first")[
            ["min_ts", f"xrsa_{prefix}", f"xrsb_{prefix}"]
        ]

    g16 = _read_sat("sci_xrsf-l2-avg1m_g16_y*_v2-2-2.nc", "g16")
    g18 = _read_sat("sci_xrsf-l2-avg1m_g18_y*_v2-2-2.nc", "g18")

    g = g16.merge(g18, on="min_ts", how="outer").sort_values("min_ts").reset_index(drop=True)
    g["xrsb"] = g["xrsb_g18"].fillna(g["xrsb_g16"])
    g["xrsa"] = g["xrsa_g18"].fillna(g["xrsa_g16"])
    g = g.dropna(subset=["xrsb", "xrsa"]).copy()

    if exclude_dates:
        date_str = pd.to_datetime(g["min_ts"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
        g = g[~date_str.isin(exclude_dates)].copy()

    fl_path = DATA_GOES / "sci_xrsf-l2-flrpt_geo_s19950103_e20261127_v1-0-1.csv"
    fl = pd.read_csv(fl_path, low_memory=False)
    fl["t_peak"] = pd.to_datetime(fl["time"], utc=True)
    fl = fl[fl["t_peak"] >= "2017-01-01"].copy()
    fl["cls"] = fl["flare_class"].astype(str).str.strip().str[0].str.upper()
    fl_cplus = fl[fl["cls"].isin(["C", "M", "X"])]
    fl_unix = (fl_cplus["t_peak"] - UNIX_EPOCH).dt.total_seconds().to_numpy(dtype=np.int64)
    event_bins = set(((fl_unix // BIN_SEC) * BIN_SEC).tolist())

    g["bin_ts"] = (g["min_ts"].to_numpy(dtype=np.int64) // BIN_SEC) * BIN_SEC
    grp = g.groupby("bin_ts", sort=True)
    df_5m = pd.DataFrame(
        {
            "bin_ts": grp["xrsb"].count().index.to_numpy(dtype=np.int64),
            "sample_count": grp["xrsb"].count().to_numpy(dtype=np.int64),
            "xrsb_mean": grp["xrsb"].mean().to_numpy(dtype=np.float64),
            "xrsb_max": grp["xrsb"].max().to_numpy(dtype=np.float64),
            "xrsb_std": grp["xrsb"].std(ddof=1).to_numpy(dtype=np.float64),
            "xrsb_median": grp["xrsb"].median().to_numpy(dtype=np.float64),
            "xrsb_p95": grp["xrsb"].quantile(0.95).to_numpy(dtype=np.float64),
            "xrsa_mean": grp["xrsa"].mean().to_numpy(dtype=np.float64),
            "xrsa_max": grp["xrsa"].max().to_numpy(dtype=np.float64),
        }
    )
    df_5m = df_5m[df_5m["sample_count"] >= MIN_SAMPLES_PER_5M].sort_values("bin_ts").reset_index(drop=True)
    df_5m["temp_ratio"] = df_5m["xrsa_mean"] / np.maximum(df_5m["xrsb_mean"], 1e-12)
    df_5m["has_flare_event_bin"] = df_5m["bin_ts"].isin(event_bins).astype(np.int64)
    df_5m["date_utc"] = pd.to_datetime(df_5m["bin_ts"], unit="s", utc=True).dt.strftime("%Y-%m-%d")

    diffs = df_5m["bin_ts"].diff().fillna(BIN_SEC)
    df_5m["segment_id"] = (diffs != BIN_SEC).cumsum().astype(np.int64)

    eps = 1e-12
    chunks: list[pd.DataFrame] = []
    for _, seg in df_5m.groupby("segment_id", sort=True):
        if len(seg) < LOOKBACK_BINS + HORIZON_BINS:
            continue
        seg = seg.sort_values("bin_ts").reset_index(drop=True)

        xb_mean = seg["xrsb_mean"].to_numpy(dtype=np.float64)
        xb_max = seg["xrsb_max"].to_numpy(dtype=np.float64)
        xb_med = seg["xrsb_median"].to_numpy(dtype=np.float64)
        xb_p95 = seg["xrsb_p95"].to_numpy(dtype=np.float64)
        log_xb_max = np.log10(np.maximum(xb_max, eps))

        s_mean = pd.Series(xb_mean)
        s_max = pd.Series(xb_max)
        s_med = pd.Series(xb_med)

        bg_mean_2h = s_mean.rolling(LOOKBACK_BINS, min_periods=LOOKBACK_BINS).mean().to_numpy()
        bg_median_2h = s_med.rolling(LOOKBACK_BINS, min_periods=LOOKBACK_BINS).median().to_numpy()
        roll_max_2h = s_max.rolling(LOOKBACK_BINS, min_periods=LOOKBACK_BINS).max().to_numpy()
        roll_std_2h = s_mean.rolling(LOOKBACK_BINS, min_periods=LOOKBACK_BINS).std(ddof=1).to_numpy()

        seg["log10_xrsb_mean"] = np.log10(np.maximum(xb_mean, eps))
        seg["log10_xrsb_max"] = log_xb_max
        seg["log10_xrsa_mean"] = np.log10(np.maximum(seg["xrsa_mean"].to_numpy(), eps))
        seg["log10_xrsa_max"] = np.log10(np.maximum(seg["xrsa_max"].to_numpy(), eps))
        seg["bg_mean_2h"] = bg_mean_2h
        seg["bg_median_2h"] = bg_median_2h
        seg["roll_max_2h"] = roll_max_2h
        seg["roll_std_2h"] = roll_std_2h
        seg["mean_to_bg_ratio_2h"] = xb_mean / np.maximum(bg_mean_2h, eps)
        seg["peak_to_bg_ratio_2h"] = xb_max / np.maximum(bg_median_2h, eps)
        seg["p95_to_bg_ratio_2h"] = xb_p95 / np.maximum(bg_median_2h, eps)
        seg["zscore_2h"] = (xb_mean - bg_mean_2h) / np.maximum(roll_std_2h, eps)
        seg["slope_mean_2h"] = rolling_ols_slope(xb_mean, LOOKBACK_BINS)
        seg["slope_max_2h"] = rolling_ols_slope(xb_max, LOOKBACK_BINS)
        seg["slope_log10_max_2h"] = rolling_ols_slope(log_xb_max, LOOKBACK_BINS)

        n = len(seg)
        fut_max = np.full(n, np.nan, dtype=np.float64)
        fut_evt = np.full(n, np.nan, dtype=np.float64)
        max_win = np.lib.stride_tricks.sliding_window_view(xb_max, HORIZON_BINS)
        evt_win = np.lib.stride_tricks.sliding_window_view(
            seg["has_flare_event_bin"].to_numpy(dtype=np.int64), HORIZON_BINS
        )
        valid_fut = n - HORIZON_BINS
        fut_max[:valid_fut] = max_win[1:].max(axis=1)
        fut_evt[:valid_fut] = (evt_win[1:].sum(axis=1) > 0).astype(np.float64)

        seg["target_max_xrsb_60m"] = fut_max
        seg["target_log10_peak_60m"] = np.log10(np.maximum(fut_max, eps))
        seg["target_phys_flare_60m"] = np.where(
            np.isnan(fut_max), np.nan, (fut_max >= M_CLASS_FLUX).astype(np.float64)
        )
        seg["target_flare_alert_60m"] = np.where(
            np.isnan(fut_max),
            np.nan,
            ((fut_max >= M_CLASS_FLUX) | (fut_evt == 1.0)).astype(np.float64),
        )
        chunks.append(seg)

    out = pd.concat(chunks, ignore_index=True)
    out = out.dropna(
        subset=GOES_FEATURE_COLS + ["target_log10_peak_60m", "target_flare_alert_60m", "target_phys_flare_60m"]
    ).reset_index(drop=True)
    out["target_flare_alert_60m"] = out["target_flare_alert_60m"].astype(np.int64)
    out["target_phys_flare_60m"] = out["target_phys_flare_60m"].astype(np.int64)
    diffs_out = out["bin_ts"].diff().fillna(BIN_SEC)
    out["segment_id"] = (diffs_out != BIN_SEC).cumsum().astype(np.int64)
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1: 10-Year GOES Pre-Training for BDHv2")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--peak-loss-weight", type=float, default=0.5)
    p.add_argument("--aux-loss-weight", type=float, default=0.3)
    p.add_argument("--sparsity-weight", type=float, default=0.05)
    p.add_argument("--focal-gamma", type=float, default=1.5)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--d-model", type=int, default=96)
    p.add_argument("--n-neurons", type=int, default=1536)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.20)
    p.add_argument("--val-start", type=str, default="2025-01-01")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    real_dates = get_real_solexs_dates()
    print(f"[Stage 1] Loading 10-year GOES (2017-2026), excluding {len(real_dates)} real SoLEXS days...")
    df = load_goes_5m_dataframe(exclude_dates=real_dates)
    print(f"[Stage 1] Clean 5m GOES dataframe: {len(df):,} rows x {len(GOES_FEATURE_COLS)} features across {df['segment_id'].nunique()} segments")

    val_ts = int(pd.Timestamp(args.val_start, tz="UTC").timestamp())
    end_indices = build_contiguous_window_indices(df, lookback=LOOKBACK_BINS, stride=args.stride)
    bin_ts = df["bin_ts"].to_numpy(dtype=np.int64)
    train_idx = end_indices[bin_ts[end_indices] < val_ts]
    val_idx = end_indices[bin_ts[end_indices] >= val_ts]

    raw_features = df[GOES_FEATURE_COLS].to_numpy(dtype=np.float32)
    scaler_mean, scaler_std = fit_standardizer(raw_features, train_idx)
    scaled_features = apply_standardizer(raw_features, scaler_mean, scaler_std)

    y_alert = df["target_flare_alert_60m"].to_numpy(dtype=np.float32)
    y_peak = df["target_log10_peak_60m"].to_numpy(dtype=np.float32)
    y_aux = df["target_phys_flare_60m"].to_numpy(dtype=np.float32)

    train_ds = SequenceWindowDataset(scaled_features, train_idx, y_alert, y_peak, y_aux, LOOKBACK_BINS)
    val_ds = SequenceWindowDataset(scaled_features, val_idx, y_alert, y_peak, y_aux, LOOKBACK_BINS)

    train_pos_rate = float(y_alert[train_idx].mean())
    aux_pos_rate = float(y_aux[train_idx].mean())
    pos_weight = min(8.0, (1.0 - train_pos_rate) / max(train_pos_rate, 1e-4))
    aux_pos_weight = min(10.0, (1.0 - aux_pos_rate) / max(aux_pos_rate, 1e-4))
    print(
        f"[Stage 1] Train windows: {len(train_ds):,} (pos={100*train_pos_rate:.2f}%, pos_weight={pos_weight:.2f}) | "
        f"Val windows: {len(val_ds):,} (pos={100*float(y_alert[val_idx].mean()):.2f}%) | Device: {device}"
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    cfg = BDHConfig(
        num_features=len(GOES_FEATURE_COLS),
        d_model=args.d_model,
        n_neurons=args.n_neurons,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        max_seq_len=LOOKBACK_BINS,
        dropout=args.dropout,
        alert_threshold_log10=math.log10(M_CLASS_FLUX),
    )
    model = BDHv2(cfg).to(device)
    print(f"[Stage 1] Initialized BDHv2 ({sum(p.numel() for p in model.parameters()):,} params, D={cfg.d_model}, N={cfg.n_neurons}, layers={cfg.n_layers})")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.05)

    best_score = -1.0
    history: list[dict] = []
    ckpt_path = CHECKPOINTS_DIR / "bdh_stage1_goes.pt"

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, device,
            pos_weight_val=pos_weight,
            aux_pos_weight_val=aux_pos_weight,
            peak_loss_weight=args.peak_loss_weight,
            aux_loss_weight=args.aux_loss_weight,
            sparsity_weight=args.sparsity_weight,
            focal_gamma=args.focal_gamma,
        )
        scheduler.step()

        val_loss, ya_val, yp_val, probs_val, ppreds_val, mean_fr = run_inference(
            model, val_loader, device,
            pos_weight_val=pos_weight,
            aux_pos_weight_val=aux_pos_weight,
            peak_loss_weight=args.peak_loss_weight,
            aux_loss_weight=args.aux_loss_weight,
            sparsity_weight=args.sparsity_weight,
            focal_gamma=args.focal_gamma,
        )
        metrics = evaluate_predictions(ya_val, yp_val, probs_val, ppreds_val)
        elapsed = time.time() - t0

        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "val_roc_auc": metrics["roc_auc"],
            "val_pr_auc": metrics["pr_auc"],
            "val_accuracy": metrics["accuracy"],
            "val_precision": metrics["precision"],
            "val_recall": metrics["recall"],
            "val_tss": metrics["tss"],
            "val_hss": metrics["hss"],
            "val_threshold": metrics["threshold"],
            "val_peak_rmse": metrics["peak_rmse"],
            "mean_firing_rate": float(mean_fr),
            "seconds": float(elapsed),
        }
        history.append(row)

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({elapsed:.1f}s) | "
            f"TrainLoss={train_loss:.4f} ValLoss={val_loss:.4f} | "
            f"ROC={metrics['roc_auc']:.4f} PR={metrics['pr_auc']:.4f} "
            f"TSS={metrics['tss']:.4f} HSS={metrics['hss']:.4f} "
            f"Acc={100*metrics['accuracy']:.1f}% P={100*metrics['precision']:.1f}% R={100*metrics['recall']:.1f}% "
            f"RMSE={metrics['peak_rmse']:.4f} Firing={100*mean_fr:.1f}%"
        )

        score = metrics["pr_auc"] if not math.isnan(metrics["pr_auc"]) else -val_loss
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "stage": 1,
                    "epoch": epoch,
                    "config": dataclasses.asdict(cfg),
                    "feature_cols": GOES_FEATURE_COLS,
                    "scaler_mean": scaler_mean,
                    "scaler_std": scaler_std,
                    "best_threshold": metrics["threshold"],
                    "val_metrics": row,
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )

    summary = {
        "stage": "Stage 1: 10-Year GOES Pre-Training (BDHv2)",
        "checkpoint": str(ckpt_path),
        "best_val_pr_auc": best_score,
        "train_windows": int(len(train_ds)),
        "val_windows": int(len(val_ds)),
        "history": history,
    }
    with open(CHECKPOINTS_DIR / "stage1_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[Stage 1] Saved best checkpoint to {ckpt_path} and metrics to {CHECKPOINTS_DIR / 'stage1_metrics.json'}")


if __name__ == "__main__":
    main()
