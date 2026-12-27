"""
train_lstm.py -- 2-Layer Causal LSTM Dual-Head benchmark on saved PRADAN SoLEXS splits.

Architecture:
  LayerNorm(21) -> Linear(21, 128) -> GELU -> 2-layer LSTM(128 -> 192, dropout=0.3)
  -> LayerNorm(192) -> Dropout(0.3) -> Dual Heads (alert_head + peak_head).

Training guardrails:
  AdamW(weight_decay=1e-4), CosineAnnealingLR, gradient clipping (1.0),
  early stopping on Validation PR-AUC, Dual-Head loss (BCEWithLogits + Huber).
"""

from __future__ import annotations

import argparse
import copy
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from common import (
    ARTIFACTS_DIR,
    LOOKBACK_BINS,
    SOLEXS_FEATURE_COLS,
    SequenceWindowDataset,
    compute_all_metrics,
    format_metrics_line,
    load_saved_splits,
    resolve_device,
    save_predictions_bundle,
    set_seed,
    tune_threshold_on_val,
)


class DualHeadLSTM(nn.Module):
    """2-layer causal LSTM with LayerNorm, Dropout(0.3), and Dual Forecasting Heads."""

    def __init__(
        self,
        num_features: int = 21,
        embed_dim: int = 128,
        hidden_size: int = 192,
        num_layers: int = 2,
        dropout: float = 0.30,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.LayerNorm(num_features),
            nn.Linear(num_features, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(embed_dim),
        )
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head_norm = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
        )
        self.alert_head = nn.Linear(hidden_size, 1)
        self.peak_head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x)
        seq, _ = self.lstm(h)
        rep = self.head_norm(seq[:, -1, :])
        return self.alert_head(rep).squeeze(-1), self.peak_head(rep).squeeze(-1)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    pos_weight: float,
    peak_w: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    huber = nn.HuberLoss(delta=0.25)
    tot_loss, tot_n = 0.0, 0
    probs_l, peaks_l = [], []

    for x, ya, yp, _ in loader:
        x = x.to(device, non_blocking=True)
        ya = ya.to(device, non_blocking=True)
        yp = yp.to(device, non_blocking=True)
        al, pp = model(x)
        loss = bce(al, ya) + peak_w * huber(pp, yp)
        bs = x.size(0)
        tot_loss += float(loss.item()) * bs
        tot_n += bs
        probs_l.append(torch.sigmoid(al).cpu().numpy())
        peaks_l.append(pp.cpu().numpy())

    return tot_loss / max(1, tot_n), np.concatenate(probs_l), np.concatenate(peaks_l)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train 2-Layer Causal LSTM on PRADAN SoLEXS splits")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.30)
    p.add_argument("--peak-loss-weight", type=float, default=0.5)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    splits = load_saved_splits()
    X, ya, yp, yx = splits["X_scaled"], splits["y_alert"], splits["y_peak"], splits["y_aux_phys"]
    tr_idx, va_idx, te_idx = splits["train_idx"], splits["val_idx"], splits["test_idx"]

    tr_ds = SequenceWindowDataset(X, tr_idx, ya, yp, yx, LOOKBACK_BINS)
    va_ds = SequenceWindowDataset(X, va_idx, ya, yp, yx, LOOKBACK_BINS)
    te_ds = SequenceWindowDataset(X, te_idx, ya, yp, yx, LOOKBACK_BINS)

    pin = device.type == "cuda"
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, pin_memory=pin)
    tr_eval_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=False, pin_memory=pin)
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, pin_memory=pin)
    te_loader = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False, pin_memory=pin)

    pos_rate = float(ya[tr_idx].mean())
    pos_weight = min(5.0, (1.0 - pos_rate) / max(pos_rate, 1e-4))

    model = DualHeadLSTM(len(SOLEXS_FEATURE_COLS), dropout=args.dropout).to(device)
    print(f"[LSTM] Params={sum(p.numel() for p in model.parameters()):,} | Train={len(tr_ds):,} Val={len(va_ds):,} Test={len(te_ds):,} | pos_weight={pos_weight:.2f} | device={device}")

    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    huber = nn.HuberLoss(delta=0.25)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    best_score, best_state, no_imp = -1.0, copy.deepcopy(model.state_dict()), 0
    history = []

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss_sum, tr_n = 0.0, 0
        for x_b, ya_b, yp_b, _ in tr_loader:
            x_b = x_b.to(device, non_blocking=True)
            ya_b = ya_b.to(device, non_blocking=True)
            yp_b = yp_b.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            al, pp = model(x_b)
            loss = bce(al, ya_b) + args.peak_loss_weight * huber(pp, yp_b)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            bs = x_b.size(0)
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs
        sched.step()
        tr_loss = tr_loss_sum / max(1, tr_n)

        va_loss, va_probs, va_peaks = evaluate_loader(model, va_loader, device, pos_weight, args.peak_loss_weight)
        tau_ep = tune_threshold_on_val(ya[va_idx], va_probs)
        m = compute_all_metrics(ya[va_idx], yp[va_idx], va_probs, va_peaks, tau_ep)
        history.append({"epoch": ep, "train_loss": tr_loss, "val_loss": va_loss, **m})

        print(
            f"Epoch {ep:02d}/{args.epochs:02d} ({time.time()-t0:.1f}s) | "
            f"Loss={tr_loss:.4f}/{va_loss:.4f} | "
            f"Val Acc={100*m['accuracy']:.2f}% Prec={100*m['precision']:.2f}% Rec={100*m['recall']:.2f}% | "
            f"PR={m['pr_auc']:.4f} ROC={m['roc_auc']:.4f} TSS={m['tss']:.4f} HSS={m['hss']:.4f} RMSE={m['peak_rmse']:.4f}"
        )

        if m["pr_auc"] > best_score:
            best_score = m["pr_auc"]
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= args.patience:
                print(f"[LSTM] Early stopping at epoch {ep} (best Val PR-AUC={best_score:.4f})")
                break

    model.load_state_dict(best_state)
    _, tr_probs, tr_peaks = evaluate_loader(model, tr_eval_loader, device, pos_weight, args.peak_loss_weight)
    _, va_probs, va_peaks = evaluate_loader(model, va_loader, device, pos_weight, args.peak_loss_weight)
    _, te_probs, te_peaks = evaluate_loader(model, te_loader, device, pos_weight, args.peak_loss_weight)

    tau = tune_threshold_on_val(ya[va_idx], va_probs)
    m_tr = compute_all_metrics(ya[tr_idx], yp[tr_idx], tr_probs, tr_peaks, tau)
    m_va = compute_all_metrics(ya[va_idx], yp[va_idx], va_probs, va_peaks, tau)
    m_te = compute_all_metrics(ya[te_idx], yp[te_idx], te_probs, te_peaks, tau)
    s12_mask = np.isin(te_idx, splits["test_idx_stride12"])
    m_te_s12 = compute_all_metrics(ya[te_idx][s12_mask], yp[te_idx][s12_mask], te_probs[s12_mask], te_peaks[s12_mask], tau)

    print("\n[LSTM] Final Overfitting Audit & Held-Out Test Summary:")
    print(format_metrics_line("Train", m_tr))
    print(format_metrics_line("Val", m_va))
    print(format_metrics_line("Test s=1", m_te))
    print(format_metrics_line("Test s12", m_te_s12))

    torch.save({"model_state_dict": best_state, "threshold": tau, "metrics": m_te}, ARTIFACTS_DIR / "lstm_best.pt")
    save_predictions_bundle(
        "lstm", splits, tr_probs, tr_peaks, va_probs, va_peaks, te_probs, te_peaks, tau,
        {"model": "LSTM", "train": m_tr, "val": m_va, "test_stride1": m_te, "test_stride12": m_te_s12, "history": history},
    )


if __name__ == "__main__":
    main()
