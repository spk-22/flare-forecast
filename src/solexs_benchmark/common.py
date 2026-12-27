"""
common.py -- Shared dataset loader, metric suite, threshold tuning, and PyTorch
train/eval helpers for `src/solexs_benchmark/`.
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

BENCHMARK_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCHMARK_DIR.parent.parent
ARTIFACTS_DIR = BENCHMARK_DIR / "artifacts"
SPLITS_NPZ = ARTIFACTS_DIR / "prepared_splits.npz"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

LOOKBACK_BINS = 24
BIN_SEC = 300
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


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


class SequenceWindowDataset(Dataset):
    """Zero-copy causal (T=24, F=21) sequence slicer over standardized rows."""

    def __init__(
        self,
        X_scaled: np.ndarray,
        end_indices: np.ndarray,
        y_alert: np.ndarray,
        y_peak: np.ndarray,
        y_aux_phys: np.ndarray,
        lookback: int = LOOKBACK_BINS,
    ):
        self.X = X_scaled
        self.end_indices = end_indices.astype(np.int64)
        self.y_alert = y_alert.astype(np.float32)
        self.y_peak = y_peak.astype(np.float32)
        self.y_aux = y_aux_phys.astype(np.float32)
        self.lookback = int(lookback)

    def __len__(self) -> int:
        return len(self.end_indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        end = int(self.end_indices[idx])
        start = end - self.lookback + 1
        x = torch.from_numpy(self.X[start : end + 1].copy())
        return (
            x,
            torch.tensor(self.y_alert[end], dtype=torch.float32),
            torch.tensor(self.y_peak[end], dtype=torch.float32),
            torch.tensor(self.y_aux[end], dtype=torch.float32),
        )


def load_saved_splits(splits_path: Path = SPLITS_NPZ) -> dict[str, np.ndarray]:
    if not splits_path.exists():
        raise FileNotFoundError(
            f"Prepared splits not found at {splits_path}. Run prepare_splits.py first."
        )
    data = np.load(splits_path, allow_pickle=False)
    return {k: data[k] for k in data.files}


def compute_tss_hss(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    tpr = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    tss = tpr - fpr
    denom = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
    hss = (2.0 * (tp * tn - fn * fp) / denom) if denom > 0 else 0.0
    return float(tss), float(hss)


def tune_threshold_on_val(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Tune binary decision threshold tau strictly on Validation maximizing TSS + HSS."""
    y_int = y_true.astype(np.int32)
    best_tau, best_score = 0.5, -2.0
    for tau in np.linspace(0.10, 0.90, 161):
        pred = (probs >= tau).astype(np.int32)
        tss, hss = compute_tss_hss(y_int, pred)
        if (tss + hss) > best_score:
            best_score = tss + hss
            best_tau = float(tau)
    return best_tau


def compute_all_metrics(
    y_alert: np.ndarray,
    y_peak: np.ndarray,
    probs: np.ndarray,
    peak_preds: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    """Compute complete classification + regression + confusion-matrix metrics."""
    y_true = y_alert.astype(np.int32)
    pred = (probs >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    tss, hss = compute_tss_hss(y_true, pred)

    roc_auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else float("nan")
    pr_auc = float(average_precision_score(y_true, probs)) if len(np.unique(y_true)) > 1 else float("nan")

    return {
        "threshold": float(threshold),
        "tss": float(tss),
        "hss": float(hss),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": float(brier_score_loss(y_true, np.clip(probs, 0.0, 1.0))),
        "peak_rmse": float(math.sqrt(mean_squared_error(y_peak, peak_preds))),
        "peak_mae": float(mean_absolute_error(y_peak, peak_preds)),
        "peak_r2": float(r2_score(y_peak, peak_preds)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n": int(len(y_true)),
        "pos_rate": float(y_true.mean()),
    }


def format_metrics_line(split_name: str, m: dict[str, Any]) -> str:
    cm = f"{m['tn']}/{m['fp']}/{m['fn']}/{m['tp']}"
    return (
        f"  [{split_name:8s}] tau={m['threshold']:.2f} | "
        f"TSS={m['tss']:.4f} HSS={m['hss']:.4f} | "
        f"Acc={100*m['accuracy']:.2f}% Prec={100*m['precision']:.2f}% Rec={100*m['recall']:.2f}% F1={m['f1']:.4f} | "
        f"ROC={m['roc_auc']:.4f} PR={m['pr_auc']:.4f} Brier={m['brier']:.4f} | "
        f"RMSE={m['peak_rmse']:.4f} MAE={m['peak_mae']:.4f} R2={m['peak_r2']:.4f} | CM={cm}"
    )


def save_predictions_bundle(
    model_name: str,
    splits: dict[str, np.ndarray],
    train_probs: np.ndarray,
    train_peaks: np.ndarray,
    val_probs: np.ndarray,
    val_peaks: np.ndarray,
    test_probs: np.ndarray,
    test_peaks: np.ndarray,
    threshold: float,
    metrics_dict: dict[str, Any],
) -> Path:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    test_idx = splits["test_idx"]
    test_idx_s12 = splits["test_idx_stride12"]
    s12_mask = np.isin(test_idx, test_idx_s12)

    out_npz = ARTIFACTS_DIR / f"preds_{model_name}.npz"
    np.savez(
        out_npz,
        threshold=np.array([threshold], dtype=np.float32),
        train_y_alert=splits["y_alert"][splits["train_idx"]],
        train_y_peak=splits["y_peak"][splits["train_idx"]],
        train_probs=train_probs.astype(np.float32),
        train_peaks=train_peaks.astype(np.float32),
        val_y_alert=splits["y_alert"][splits["val_idx"]],
        val_y_peak=splits["y_peak"][splits["val_idx"]],
        val_probs=val_probs.astype(np.float32),
        val_peaks=val_peaks.astype(np.float32),
        test_y_alert=splits["y_alert"][test_idx],
        test_y_peak=splits["y_peak"][test_idx],
        test_probs=test_probs.astype(np.float32),
        test_peaks=test_peaks.astype(np.float32),
        test_s12_mask=s12_mask,
    )
    out_json = ARTIFACTS_DIR / f"metrics_{model_name}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics_dict, f, indent=2)
    return out_npz
