"""
evaluate.py -- Evaluate SolarBDH v2 on 5-min GOES-R bars (2025-2026 holdout test set),
compare against Persistence and Logistic Regression on the same 21 features,
report both TSS-optimal and HSS-optimal operating points, run a shuffled-label
sanity check, and plot predicted vs. actual max_flux_next_6h curves.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", os.path.join(os.environ.get("TEMP", "C:/Temp"), "matplotlib_goes"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    plt = None
    HAS_MPL = False

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from solar_bdh import SolarBDH, SolarBDHConfig
from train import GOESBarWindowDataset, compute_tss_hss, tune_thresholds

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data_goes_processed"
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "documentation"
LOOKBACK = 144


def eval_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray | None = None) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    tss, hss = compute_tss_hss(y_true, y_pred)
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    out = {
        "tss": round(tss, 4),
        "hss": round(hss, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }
    if scores is not None:
        out["roc_auc"] = round(float(roc_auc_score(y_true, scores)), 4)
        out["pr_auc"] = round(float(average_precision_score(y_true, scores)), 4)
    return out


@torch.no_grad()
def predict_dataset(
    model: SolarBDH,
    features: np.ndarray,
    starts: np.ndarray,
    y_flux: np.ndarray,
    y_flare: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    ds = GOESBarWindowDataset(features, starts, y_flux, y_flare)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    use_amp = device.type == "cuda"
    flux_preds, prob_alerts, prob_fluxes, hybrids = [], [], [], []
    model.eval()
    for xb, _, _ in loader:
        xb = xb.to(device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            fp, logit = model(xb)
        fp_f = fp.float()
        pa = torch.sigmoid(logit.float())
        pf = torch.sigmoid((fp_f - (-5.0)) * 4.0)
        hyb = 0.6 * pa + 0.4 * pf
        flux_preds.append(fp_f.cpu().numpy())
        prob_alerts.append(pa.cpu().numpy())
        prob_fluxes.append(pf.cpu().numpy())
        hybrids.append(hyb.cpu().numpy())
    return {
        "flux_pred": np.concatenate(flux_preds),
        "prob_alert": np.concatenate(prob_alerts),
        "prob_flux": np.concatenate(prob_fluxes),
        "hybrid_score": np.concatenate(hybrids),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SolarBDH v2 on 2025-2026 GOES test set.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--val-stride", type=int, default=5,
                        help="Stride over 2024 val windows (1 = all 94,203)")
    parser.add_argument("--test-stride", type=int, default=5,
                        help="Stride over 2025-2026 test windows (1 = all 81,244)")
    parser.add_argument("--num-threads", type=int, default=8)
    args = parser.parse_args()

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(args.num_threads)

    ckpt_path = MODELS_DIR / "solar_bdh_v2_best.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = SolarBDHConfig(**ckpt["config"])
    model = SolarBDH(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    features = np.load(DATA_DIR / "features.npy")
    scaler_npz = np.load(DATA_DIR / "scaler_params.npz", allow_pickle=True)
    win = np.load(DATA_DIR / "windows.npz")
    feat_names = scaler_npz["feature_names"].tolist()
    idx_log_xrsb_max = feat_names.index("log_xrsb_max")

    # 1. Tune thresholds on 2024 validation slice
    va_idx = np.arange(0, len(win["val_starts"]), max(1, args.val_stride))
    va_starts = win["val_starts"][va_idx]
    va_yf = win["val_y_flux"][va_idx]
    va_yl = win["val_y_flare"][va_idx].astype(np.int32)

    t0 = time.time()
    va_out = predict_dataset(model, features, va_starts, va_yf, va_yl, args.batch_size, device)
    va_rmse = float(np.sqrt(np.mean((va_out["flux_pred"] - va_yf) ** 2)))
    va_th = tune_thresholds(va_yl, va_out["hybrid_score"])
    print(
        f"[Val 2024] N={len(va_yl):,} ({va_yl.sum():,}+) | RMSE={va_rmse:.4f} | "
        f"ROC={roc_auc_score(va_yl, va_out['hybrid_score']):.4f} | "
        f"PR={average_precision_score(va_yl, va_out['hybrid_score']):.4f} | "
        f"tau_TSS={va_th['tau_tss']:.3f} (TSS={va_th['tss']:.4f}) | "
        f"tau_HSS={va_th['tau_hss']:.3f} (HSS={va_th['hss']:.4f}) [{time.time()-t0:.1f}s]"
    )

    # 2. Evaluate on 2025-2026 Holdout Test Set
    te_idx = np.arange(0, len(win["test_starts"]), max(1, args.test_stride))
    te_starts = win["test_starts"][te_idx]
    te_times = win["test_t_end"][te_idx]
    te_yf = win["test_y_flux"][te_idx]
    te_yl = win["test_y_flare"][te_idx].astype(np.int32)

    t1 = time.time()
    te_out = predict_dataset(model, features, te_starts, te_yf, te_yl, args.batch_size, device)
    te_rmse = float(np.sqrt(np.mean((te_out["flux_pred"] - te_yf) ** 2)))
    print(f"[Test 2025-2026] N={len(te_yl):,} ({te_yl.sum():,}+) evaluated in {time.time()-t1:.1f}s | RMSE={te_rmse:.4f}")

    res_hybrid_tss = eval_binary_metrics(
        te_yl, (te_out["hybrid_score"] >= va_th["tau_tss"]).astype(np.int32), te_out["hybrid_score"]
    )
    res_hybrid_tss["rmse_max_flux"] = round(te_rmse, 4)
    res_hybrid_tss["tau"] = round(va_th["tau_tss"], 3)

    res_hybrid_hss = eval_binary_metrics(
        te_yl, (te_out["hybrid_score"] >= va_th["tau_hss"]).astype(np.int32), te_out["hybrid_score"]
    )
    res_hybrid_hss["rmse_max_flux"] = round(te_rmse, 4)
    res_hybrid_hss["tau"] = round(va_th["tau_hss"], 3)

    res_alert_only = eval_binary_metrics(
        te_yl, (te_out["prob_alert"] >= 0.5).astype(np.int32), te_out["prob_alert"]
    )
    res_flux_rule = eval_binary_metrics(
        te_yl, (te_out["flux_pred"] >= -5.0).astype(np.int32), te_out["flux_pred"]
    )
    res_flux_rule["rmse_max_flux"] = round(te_rmse, 4)

    # 3. Baselines on the exact same test windows
    # 3a. Persistence: max(log_xrsb_max) over 12h lookback >= -5.0
    mean_arr = scaler_npz["mean"]
    scale_arr = scaler_npz["scale"]
    thresh_scaled = (-5.0 - mean_arr[idx_log_xrsb_max]) / scale_arr[idx_log_xrsb_max]
    pers_max_scaled = np.array([features[s : s + LOOKBACK, idx_log_xrsb_max].max() for s in te_starts])
    pers_pred = (pers_max_scaled >= thresh_scaled).astype(np.int32)
    res_persistence = eval_binary_metrics(te_yl, pers_pred, pers_max_scaled)

    # 3b. Logistic Regression on last-step 21 features + 12h max/mean log_xrsb
    tr_sub = np.arange(0, len(win["train_starts"]), 10)
    tr_s = win["train_starts"][tr_sub]
    tr_y = win["train_y_flare"][tr_sub].astype(np.int32)

    def lr_feats(starts_arr: np.ndarray) -> np.ndarray:
        last_step = features[starts_arr + LOOKBACK - 1]
        max_b = np.array([features[s : s + LOOKBACK, idx_log_xrsb_max].max() for s in starts_arr])[:, None]
        mean_b = np.array([features[s : s + LOOKBACK, 0].mean() for s in starts_arr])[:, None]
        return np.hstack([last_step, max_b, mean_b])

    lr = LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)
    lr.fit(lr_feats(tr_s), tr_y)
    lr_va_probs = lr.predict_proba(lr_feats(va_starts))[:, 1]
    lr_th = tune_thresholds(va_yl, lr_va_probs)
    lr_te_probs = lr.predict_proba(lr_feats(te_starts))[:, 1]
    res_logreg_tss = eval_binary_metrics(te_yl, (lr_te_probs >= lr_th["tau_tss"]).astype(np.int32), lr_te_probs)
    res_logreg_hss = eval_binary_metrics(te_yl, (lr_te_probs >= lr_th["tau_hss"]).astype(np.int32), lr_te_probs)

    # 3c. Constant zero baseline
    res_baserate = eval_binary_metrics(te_yl, np.zeros_like(te_yl))

    # 4. Sanity check: Label Shuffle Test
    rng = np.random.default_rng(42)
    y_shuf = rng.permutation(te_yl)
    res_shuffle = eval_binary_metrics(
        y_shuf, (te_out["hybrid_score"] >= va_th["tau_tss"]).astype(np.int32), te_out["hybrid_score"]
    )

    all_results = {
        "checkpoint_epoch": int(ckpt["epoch"]),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "val_2024_samples": int(len(va_yl)),
        "val_2024_positives": int(va_yl.sum()),
        "val_2024_rmse": round(va_rmse, 4),
        "val_2024_roc_auc": round(float(roc_auc_score(va_yl, va_out["hybrid_score"])), 4),
        "val_2024_pr_auc": round(float(average_precision_score(va_yl, va_out["hybrid_score"])), 4),
        "val_2024_thresholds": {k: round(v, 4) for k, v in va_th.items()},
        "test_2025_2026_samples": int(len(te_yl)),
        "test_2025_2026_positives": int(te_yl.sum()),
        "test_positive_rate_pct": round(100.0 * float(te_yl.mean()), 3),
        "solar_bdh_v2_hybrid_tss_opt": res_hybrid_tss,
        "solar_bdh_v2_hybrid_hss_opt": res_hybrid_hss,
        "solar_bdh_v2_alert_only_0.5": res_alert_only,
        "solar_bdh_v2_flux_rule": res_flux_rule,
        "baseline_persistence_12h": res_persistence,
        "baseline_logreg_tss_opt": res_logreg_tss,
        "baseline_logreg_hss_opt": res_logreg_hss,
        "baseline_constant_zero": res_baserate,
        "sanity_check_shuffled_labels": res_shuffle,
    }

    with open(MODELS_DIR / "solar_bdh_v2_test_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print("\n=== SOLARBDH v2 — 2025-2026 HOLDOUT TEST RESULTS ===")
    print(json.dumps(all_results, indent=2))

    # 5. Plot predicted vs actual max_flux_next_6h
    dt_index = pd.to_datetime(te_times, unit="m")
    if HAS_MPL:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        ax = axes[0, 0]
        ax.plot(dt_index, te_yf, label="Actual max_flux_next_6h", color="#1f77b4", alpha=0.6, lw=0.9)
        ax.plot(dt_index, te_out["flux_pred"], label="SolarBDH v2 Predicted", color="#d62728", alpha=0.8, lw=0.9)
        ax.axhline(-5.0, color="black", ls="--", lw=1.0, label="M1.0 (-5.0)")
        ax.set_title(f"2025-2026 Max 6h Flux (RMSE={te_rmse:.3f})")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.25)

        ax = axes[0, 1]
        fpr_b, tpr_b, _ = roc_curve(te_yl, te_out["hybrid_score"])
        fpr_l, tpr_l, _ = roc_curve(te_yl, lr_te_probs)
        ax.plot(fpr_b, tpr_b, label=f"SolarBDH v2 (ROC={res_hybrid_tss['roc_auc']:.3f})", lw=2.0, color="#d62728")
        ax.plot(fpr_l, tpr_l, label=f"LogReg (ROC={res_logreg_tss['roc_auc']:.3f})", lw=1.5, color="#2ca02c")
        ax.plot([0, 1], [0, 1], "k--", lw=1.0)
        ax.set_title("ROC Curve (2025-2026 Test)")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.25)

        plt.tight_layout()
        plot_path = DOCS_DIR / "goes_v2_flux_eval.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"[Saved] {plot_path}")
    else:
        w, h, pad_l, pad_r, pad_t, pad_b = 1100, 420, 70, 30, 40, 50
        pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
        y_min, y_max = -8.5, -3.0
        step_p = max(1, len(te_yf) // 2000)
        yf_p = te_yf[::step_p]
        yp_p = te_out["flux_pred"][::step_p]
        n_pts = len(yf_p)

        def to_poly(vals: np.ndarray, color: str, opacity: float = 0.85) -> str:
            pts = []
            for idx_i in range(n_pts):
                x_px = pad_l + (idx_i / max(1, n_pts - 1)) * pw
                y_clamped = float(np.clip(vals[idx_i], y_min, y_max))
                y_px = pad_t + (1.0 - (y_clamped - y_min) / (y_max - y_min)) * ph
                pts.append(f"{x_px:.1f},{y_px:.1f}")
            return f'<polyline fill="none" stroke="{color}" stroke-width="1.2" stroke-opacity="{opacity}" points="{" ".join(pts)}" />'

        y_m1 = pad_t + (1.0 - (-5.0 - y_min) / (y_max - y_min)) * ph
        svg_lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" style="background:#ffffff;font-family:sans-serif">',
            f'<text x="{w/2}" y="24" text-anchor="middle" font-size="14" font-weight="bold">SolarBDH v2 2025-2026 Test: Actual vs Predicted max_flux_next_6h (RMSE={te_rmse:.3f}, TSS={res_hybrid_tss["tss"]:.3f}, HSS={res_hybrid_hss["hss"]:.3f}, ROC-AUC={res_hybrid_tss["roc_auc"]:.3f})</text>',
            f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="#fafafa" stroke="#cccccc"/>',
            f'<line x1="{pad_l}" y1="{y_m1:.1f}" x2="{pad_l+pw}" y2="{y_m1:.1f}" stroke="#222222" stroke-dasharray="5,4" stroke-width="1.2"/>',
            f'<text x="{pad_l+6}" y="{y_m1-6:.1f}" font-size="11" fill="#222222">M1.0 (-5.0)</text>',
            to_poly(yf_p, "#1f77b4", 0.65),
            to_poly(yp_p, "#d62728", 0.85),
            f'<text x="{pad_l}" y="{h-15}" font-size="11" fill="#333">{dt_index[0].strftime("%Y-%m-%d")}</text>',
            f'<text x="{pad_l+pw}" y="{h-15}" text-anchor="end" font-size="11" fill="#333">{dt_index[-1].strftime("%Y-%m-%d")}</text>',
            f'<text x="{pad_l+15}" y="{pad_t+18}" font-size="12" fill="#1f77b4">Blue: Actual max_flux_next_6h</text>',
            f'<text x="{pad_l+235}" y="{pad_t+18}" font-size="12" fill="#d62728">Red: SolarBDH v2 Predicted</text>',
            "</svg>",
        ]
        plot_path = DOCS_DIR / "goes_v2_flux_eval.svg"
        plot_path.write_text("\n".join(svg_lines), encoding="utf-8")
        print(f"[Saved] {plot_path}")


if __name__ == "__main__":
    main()
