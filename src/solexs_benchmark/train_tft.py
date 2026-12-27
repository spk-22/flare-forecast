"""
train_tft.py -- Temporal Fusion Transformer (TFT) Dual-Head benchmark on saved PRADAN splits.

Architecture:
  - Variable Selection Network (VSN) over the 21 causal SoLEXS features
  - 2-layer LSTM temporal encoder with GLU gating & LayerNorm
  - Gated Residual Networks (GRN) + Causal Multi-Head Interpretable Attention
  - Dropout(0.20), AdamW, CosineAnnealingLR, early stopping on Validation PR-AUC
  - Dual Heads (alert_head + peak_head) trained with BCEWithLogits + HuberLoss
"""

from __future__ import annotations

import argparse
import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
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
from train_lstm import evaluate_loader


class GatedResidualNetwork(nn.Module):
    """TFT Gated Residual Network (GRN) with ELU, GLU gating, and skip LayerNorm."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int | None = None, dropout: float = 0.20):
        super().__init__()
        out_dim = out_dim or in_dim
        self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 2 * out_dim)
        self.drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.elu(self.fc1(x)))
        val, gate = self.fc2(h).chunk(2, dim=-1)
        return self.ln(self.skip(x) + val * torch.sigmoid(gate))


class VariableSelectionNetwork(nn.Module):
    """Selects and weights the 21 causal SoLEXS features per timestep."""

    def __init__(self, num_features: int, d_model: int, dropout: float = 0.20):
        super().__init__()
        self.num_features = num_features
        self.d_model = d_model
        # Per-feature scalar -> d_model linear projection
        self.var_projs = nn.Linear(1, d_model)
        self.weight_grn = GatedResidualNetwork(num_features * d_model, d_model, num_features, dropout=dropout)
        self.comb_grn = GatedResidualNetwork(d_model, d_model * 2, d_model, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) -> (B, T, F, 1) -> (B, T, F, D)
        v_emb = self.var_projs(x.unsqueeze(-1))
        flat = v_emb.reshape(x.size(0), x.size(1), self.num_features * self.d_model)
        weights = torch.softmax(self.weight_grn(flat), dim=-1).unsqueeze(-1)  # (B, T, F, 1)
        weighted = torch.sum(weights * v_emb, dim=2)  # (B, T, D)
        return self.comb_grn(weighted)


class InterpretableMultiHeadAttention(nn.Module):
    """TFT-style Multi-Head Attention with shared Value projection and causal mask."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.20):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_shared = nn.Linear(d_model, self.head_dim)
        self.out_proj = nn.Linear(self.head_dim, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_shared(x).unsqueeze(1)  # (B, 1, T, head_dim) shared across heads

        scores = (q @ k.transpose(-2, -1)) * self.scale
        causal = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = self.drop(torch.softmax(scores, dim=-1))
        ctx = (attn @ v).mean(dim=1)  # (B, T, head_dim) interpretable head-averaged context
        return self.out_proj(ctx)


class DualHeadTFT(nn.Module):
    """Temporal Fusion Transformer adapted for 24-bin continuous solar telemetry."""

    def __init__(
        self,
        num_features: int = 21,
        d_model: int = 96,
        n_heads: int = 4,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.in_norm = nn.LayerNorm(num_features)
        self.vsn = VariableSelectionNetwork(num_features, d_model, dropout=dropout)
        self.enc_lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.enc_gate = nn.Linear(d_model, 2 * d_model)
        self.ln_enc = nn.LayerNorm(d_model)
        self.static_enrich = GatedResidualNetwork(d_model, d_model * 2, d_model, dropout=dropout)
        self.attn = InterpretableMultiHeadAttention(d_model, n_heads, dropout=dropout)
        self.attn_gate = nn.Linear(d_model, 2 * d_model)
        self.ln_attn = nn.LayerNorm(d_model)
        self.pos_grn = GatedResidualNetwork(d_model, d_model * 2, d_model, dropout=dropout)
        self.ln_out = nn.LayerNorm(d_model)

        self.alert_head = nn.Linear(d_model, 1)
        self.peak_head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        v = self.vsn(self.in_norm(x))
        enc, _ = self.enc_lstm(v)
        val, gate = self.enc_gate(enc).chunk(2, dim=-1)
        h = self.ln_enc(v + val * torch.sigmoid(gate))

        enriched = self.static_enrich(h)
        attn_out = self.attn(enriched)
        aval, agate = self.attn_gate(attn_out).chunk(2, dim=-1)
        z = self.ln_attn(enriched + aval * torch.sigmoid(agate))
        out = self.ln_out(h + self.pos_grn(z))

        rep = out[:, -1, :]
        return self.alert_head(rep).squeeze(-1), self.peak_head(rep).squeeze(-1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Dual-Head TFT on PRADAN SoLEXS splits")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--d-model", type=int, default=96)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.20)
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

    model = DualHeadTFT(len(SOLEXS_FEATURE_COLS), d_model=args.d_model, n_heads=args.n_heads, dropout=args.dropout).to(device)
    print(f"[TFT] Params={sum(p.numel() for p in model.parameters()):,} | Train={len(tr_ds):,} Val={len(va_ds):,} Test={len(te_ds):,} | pos_weight={pos_weight:.2f} | device={device}")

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
                print(f"[TFT] Early stopping at epoch {ep} (best Val PR-AUC={best_score:.4f})")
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

    print("\n[TFT] Final Overfitting Audit & Held-Out Test Summary:")
    print(format_metrics_line("Train", m_tr))
    print(format_metrics_line("Val", m_va))
    print(format_metrics_line("Test s=1", m_te))
    print(format_metrics_line("Test s12", m_te_s12))

    torch.save({"model_state_dict": best_state, "threshold": tau, "metrics": m_te}, ARTIFACTS_DIR / "tft_best.pt")
    save_predictions_bundle(
        "tft", splits, tr_probs, tr_peaks, va_probs, va_peaks, te_probs, te_peaks, tau,
        {"model": "TFT", "train": m_tr, "val": m_va, "test_stride1": m_te, "test_stride12": m_te_s12, "history": history},
    )


if __name__ == "__main__":
    main()
