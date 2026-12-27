"""
evaluate_models.py -- Unified Statistical Evaluation & Overfitting Audit.

Loads saved predictions from `artifacts/preds_{xgboost,lstm,tft,bdhv2}.npz` and prints:
  1. Test Classification & Regression Table with 95% Bootstrap CIs (1,000 resamples)
     at both stride=1 (5-min operational) and stride=12 (independent 60-min windows):
       - TSS, HSS, Accuracy, Precision, Recall, F1, PR-AUC, ROC-AUC, Brier Score
       - Peak Regression: RMSE, MAE, R2
  2. Overfitting Audit: side-by-side Train vs. Val vs. Test TSS & PR-AUC
  3. Pairwise McNemar's Test p-values comparing BDHv2 vs. XGBoost, LSTM, and TFT

Saves `artifacts/benchmark_evaluation.json`.
"""

from __future__ import annotations

import argparse
import json
import math
from typing import Any

import numpy as np
from scipy.stats import binomtest, chi2

from common import ARTIFACTS_DIR, compute_all_metrics


MODELS = ["xgboost", "lstm", "tft", "bdhv2"]


def bootstrap_ci(
    y_alert: np.ndarray,
    y_peak: np.ndarray,
    probs: np.ndarray,
    peaks: np.ndarray,
    tau: float,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute point estimates and 95% percentile bootstrap CIs across 1,000 resamples."""
    point = compute_all_metrics(y_alert, y_peak, probs, peaks, tau)
    rng = np.random.default_rng(seed)
    n = len(y_alert)

    keys = [
        "tss", "hss", "accuracy", "precision", "recall", "f1",
        "pr_auc", "roc_auc", "brier", "peak_rmse", "peak_mae", "peak_r2",
    ]
    samples: dict[str, list[float]] = {k: [] for k in keys}

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ya_b = y_alert[idx]
        if len(np.unique(ya_b)) < 2:
            continue
        m_b = compute_all_metrics(ya_b, y_peak[idx], probs[idx], peaks[idx], tau)
        for k in keys:
            samples[k].append(float(m_b[k]))

    ci_out: dict[str, dict[str, float]] = {}
    for k in keys:
        arr = np.array(samples[k], dtype=np.float64)
        ci_out[k] = {
            "point": float(point[k]),
            "ci_low": float(np.nanpercentile(arr, 2.5)),
            "ci_high": float(np.nanpercentile(arr, 97.5)),
        }
    ci_out["cm"] = {"tn": point["tn"], "fp": point["fp"], "fn": point["fn"], "tp": point["tp"], "n": point["n"]}
    ci_out["threshold"] = float(tau)
    return ci_out


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, float | int]:
    """Compare binary correctness of Model A vs. Model B via McNemar's test."""
    correct_a = (pred_a == y_true)
    correct_b = (pred_b == y_true)
    n01 = int(np.sum(correct_a & (~correct_b)))  # A right, B wrong
    n10 = int(np.sum((~correct_a) & correct_b))  # A wrong, B right
    disc = n01 + n10
    if disc == 0:
        return {"n_a_only": 0, "n_b_only": 0, "stat": 0.0, "p_value": 1.0}
    if disc < 25:
        pval = float(binomtest(min(n01, n10), n=disc, p=0.5, alternative="two-sided").pvalue)
        stat = float(abs(n01 - n10))
    else:
        stat = float(((abs(n01 - n10) - 1.0) ** 2) / disc)
        pval = float(chi2.sf(stat, df=1))
    return {"n_a_only": n01, "n_b_only": n10, "stat": stat, "p_value": pval}


def fmt_ci(d: dict[str, float], pct: bool = False) -> str:
    mult = 100.0 if pct else 1.0
    return f"{d['point']*mult:.2f} [{d['ci_low']*mult:.2f}, {d['ci_high']*mult:.2f}]" if pct else f"{d['point']:.4f} [{d['ci_low']:.4f}, {d['ci_high']:.4f}]"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Unified Statistical Evaluation & Bootstrap CIs")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    loaded: dict[str, dict[str, np.ndarray]] = {}
    for m in MODELS:
        p = ARTIFACTS_DIR / f"preds_{m}.npz"
        if not p.exists():
            raise FileNotFoundError(f"Missing predictions for {m} at {p}")
        npz = np.load(p, allow_pickle=False)
        loaded[m] = {k: npz[k] for k in npz.files}

    summary: dict[str, Any] = {"stride1": {}, "stride12": {}, "overfitting_audit": {}, "mcnemar": {}}

    for stride_tag, use_s12 in [("stride1", False), ("stride12", True)]:
        print(f"\n================ TEST METRICS ({stride_tag.upper()}, 95% CI, n_boot={args.n_boot}) ================")
        for m in MODELS:
            d = loaded[m]
            tau = float(d["threshold"][0])
            mask = d["test_s12_mask"] if use_s12 else np.ones(len(d["test_y_alert"]), dtype=bool)
            ci = bootstrap_ci(
                d["test_y_alert"][mask],
                d["test_y_peak"][mask],
                d["test_probs"][mask],
                d["test_peaks"][mask],
                tau,
                n_boot=args.n_boot,
                seed=args.seed,
            )
            summary[stride_tag][m] = ci
            cm = ci["cm"]
            print(
                f"\n{m.upper():8s} (tau={tau:.2f}, n={cm['n']:,}, CM={cm['tn']}/{cm['fp']}/{cm['fn']}/{cm['tp']}):\n"
                f"  TSS={fmt_ci(ci['tss'])} | HSS={fmt_ci(ci['hss'])} | PR-AUC={fmt_ci(ci['pr_auc'])} | ROC-AUC={fmt_ci(ci['roc_auc'])}\n"
                f"  Acc%={fmt_ci(ci['accuracy'], True)} | Prec%={fmt_ci(ci['precision'], True)} | Rec%={fmt_ci(ci['recall'], True)} | F1={fmt_ci(ci['f1'])} | Brier={fmt_ci(ci['brier'])}\n"
                f"  Peak RMSE={fmt_ci(ci['peak_rmse'])} | MAE={fmt_ci(ci['peak_mae'])} | R2={fmt_ci(ci['peak_r2'])}"
            )

    print("\n================ OVERFITTING AUDIT (TRAIN vs. VAL vs. TEST) ================")
    hdr = f"{'Model':8s} | {'Tr TSS':>7s} | {'Va TSS':>7s} | {'Te TSS':>7s} | {'Tr PR':>7s} | {'Va PR':>7s} | {'Te PR':>7s} | {'Gap(Tr-Te TSS)':>14s}"
    print(hdr)
    print("-" * len(hdr))
    for m in MODELS:
        d = loaded[m]
        tau = float(d["threshold"][0])
        m_tr = compute_all_metrics(d["train_y_alert"], d["train_y_peak"], d["train_probs"], d["train_peaks"], tau)
        m_va = compute_all_metrics(d["val_y_alert"], d["val_y_peak"], d["val_probs"], d["val_peaks"], tau)
        m_te = compute_all_metrics(d["test_y_alert"], d["test_y_peak"], d["test_probs"], d["test_peaks"], tau)
        gap = m_tr["tss"] - m_te["tss"]
        summary["overfitting_audit"][m] = {"train": m_tr, "val": m_va, "test": m_te, "tss_gap_train_minus_test": float(gap)}
        print(
            f"{m.upper():8s} | {m_tr['tss']:7.4f} | {m_va['tss']:7.4f} | {m_te['tss']:7.4f} | "
            f"{m_tr['pr_auc']:7.4f} | {m_va['pr_auc']:7.4f} | {m_te['pr_auc']:7.4f} | {gap:+14.4f}"
        )

    print("\n================ MCNEMAR SIGNIFICANCE TESTS (BDHv2 vs. BASELINES) ================")
    for stride_tag, use_s12 in [("stride1", False), ("stride12", True)]:
        d_b = loaded["bdhv2"]
        mask = d_b["test_s12_mask"] if use_s12 else np.ones(len(d_b["test_y_alert"]), dtype=bool)
        y_t = d_b["test_y_alert"][mask].astype(int)
        pred_b = (d_b["test_probs"][mask] >= float(d_b["threshold"][0])).astype(int)

        summary["mcnemar"][stride_tag] = {}
        for base in ("xgboost", "lstm", "tft"):
            d_o = loaded[base]
            pred_o = (d_o["test_probs"][mask] >= float(d_o["threshold"][0])).astype(int)
            res = mcnemar_test(y_t, pred_b, pred_o)
            summary["mcnemar"][stride_tag][f"bdhv2_vs_{base}"] = res
            sig = "SIGNIFICANT (p<0.05)" if res["p_value"] < 0.05 else "n.s."
            print(
                f"  [{stride_tag:8s}] BDHv2 vs {base.upper():7s}: "
                f"BDH_only={res['n_a_only']:4d}, {base.upper()}_only={res['n_b_only']:4d}, "
                f"stat={res['stat']:8.2f}, p={res['p_value']:.3e} ({sig})"
            )

    out_json = ARTIFACTS_DIR / "benchmark_evaluation.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved full evaluation report to {out_json}")


if __name__ == "__main__":
    main()
