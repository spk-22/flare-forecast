"""
train_bdhv2.py -- Baby Dragon Hatchling v2 (BDHv2) benchmark on saved PRADAN SoLEXS splits.

Uses `BDHv2` from `model_bdh.py` (MultiScaleCausalConvStem + 2x4 Sparse Synaptic Core
+ Physics-Coupled Dual Heads + Auxiliary Physical Flare Head) with:
  - Linear warmup + CosineAnnealingLR, AdamW (weight_decay=1e-2), Dropout(0.20),
    gradient clipping (1.0), early stopping on Validation PR-AUC
  - Loss = BCEWithLogits(alert) + 0.5*Huber(peak) + 0.3*BCEWithLogits(max>=750) + 0.05*sparsity_loss
  - Optional `--stage1-ckpt` warm-start (from GOES Stage 1 pre-training with stem swap)
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from common import (
    ARTIFACTS_DIR,
    LOOKBACK_BINS,
    SOLEXS_ALERT_FLUX,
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
from model_bdh import BDHConfig, BDHv2


@torch.no_grad()
def evaluate_bdhv2(
    model: BDHv2,
    loader: DataLoader,
    device: torch.device,
    pos_weight: float,
    aux_pos_weight: float,
    peak_w: float,
    aux_w: float,
    sparsity_w: float,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    model.eval()
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    bce_aux = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([aux_pos_weight], device=device))
    huber = nn.HuberLoss(delta=0.25)

    tot_loss, tot_n, fr_sum = 0.0, 0, 0.0
    probs_l, peaks_l = [], []
    for x, ya, yp, yx in loader:
        x = x.to(device, non_blocking=True)
        ya = ya.to(device, non_blocking=True)
        yp = yp.to(device, non_blocking=True)
        yx = yx.to(device, non_blocking=True)

        out = model.forward_with_internals(x)
        loss = (
            bce(out["alert_logit"], ya)
            + peak_w * huber(out["peak_pred"], yp)
            + aux_w * bce_aux(out["aux_phys_logit"], yx)
            + sparsity_w * out["sparsity_loss"]
        )
        bs = x.size(0)
        tot_loss += float(loss.item()) * bs
        tot_n += bs
        fr_sum += float(torch.stack(out["layer_firing_rates"], dim=0).mean().item()) * bs
        probs_l.append(torch.sigmoid(out["alert_logit"]).cpu().numpy())
        peaks_l.append(out["peak_pred"].cpu().numpy())

    return tot_loss / max(1, tot_n), np.concatenate(probs_l), np.concatenate(peaks_l), fr_sum / max(1, tot_n)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train BDHv2 on PRADAN SoLEXS splits")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--dropout", type=float, default=0.20)
    p.add_argument("--d-model", type=int, default=96)
    p.add_argument("--n-neurons", type=int, default=1536)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--peak-loss-weight", type=float, default=0.5)
    p.add_argument("--aux-loss-weight", type=float, default=0.3)
    p.add_argument("--sparsity-weight", type=float, default=0.05)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--stage1-ckpt", type=Path, default=None, help="Optional GOES checkpoint for warm-start (preserves stem if F=21 matches)")
    p.add_argument("--align-epochs", type=int, default=2, help="Stem alignment epochs when loading --stage1-ckpt with matching F=21")
    p.add_argument("--noise-aug-std", type=float, default=0.0, help="Gaussian telemetry jitter std for noise-robust training")
    p.add_argument("--consistency-weight", type=float, default=0.0, help="Logit consistency penalty between clean and jittered inputs")
    p.add_argument("--anchor-weight", type=float, default=0.0, help="Optional L2 anchor penalty toward GOES-pretrained weights")
    p.add_argument("--tag", type=str, default="bdhv2", help="Output tag for checkpoint and metrics/preds files")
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
    aux_rate = float(yx[tr_idx].mean())
    pos_weight = min(5.0, (1.0 - pos_rate) / max(pos_rate, 1e-4))
    aux_pos_weight = min(8.0, (1.0 - aux_rate) / max(aux_rate, 1e-4))

    anchor_state: dict[str, torch.Tensor] | None = None
    if args.stage1_ckpt is not None:
        ckpt1 = torch.load(args.stage1_ckpt, map_location=device, weights_only=False)
        cfg = BDHConfig(**ckpt1["config"])
        model = BDHv2(cfg).to(device)
        model.load_state_dict(ckpt1["model_state_dict"])
        if cfg.num_features != len(SOLEXS_FEATURE_COLS):
            model.replace_input_stem(len(SOLEXS_FEATURE_COLS), alert_threshold_log10=math.log10(SOLEXS_ALERT_FLUX))
            print(f"[BDHv2] Warm-started from {args.stage1_ckpt} (stem swapped to F={len(SOLEXS_FEATURE_COLS)})")
        else:
            print(f"[BDHv2] Loaded 21-feature GOES-pretrained checkpoint: {args.stage1_ckpt} (full model kept)")
        if args.anchor_weight > 0.0:
            anchor_state = {n: p.detach().clone() for n, p in model.named_parameters()}
    else:
        cfg = BDHConfig(
            num_features=len(SOLEXS_FEATURE_COLS),
            d_model=args.d_model,
            n_neurons=args.n_neurons,
            n_heads=4,
            n_layers=args.n_layers,
            max_seq_len=LOOKBACK_BINS,
            dropout=args.dropout,
            alert_threshold_log10=math.log10(SOLEXS_ALERT_FLUX),
        )
        model = BDHv2(cfg).to(device)

    print(
        f"[BDHv2:{args.tag}] Params={sum(p.numel() for p in model.parameters()):,} | "
        f"Train={len(tr_ds):,} Val={len(va_ds):,} Test={len(te_ds):,} | pos_weight={pos_weight:.2f} | "
        f"noise_std={args.noise_aug_std:.2f} cons_w={args.consistency_weight:.2f} sparsity_w={args.sparsity_weight:.3f} | device={device}"
    )

    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    bce_aux = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([aux_pos_weight], device=device))
    huber = nn.HuberLoss(delta=0.25)

    # Optional stem-alignment phase when fine-tuning from GOES-21f pretraining
    if args.stage1_ckpt is not None and args.align_epochs > 0:
        for n, p in model.named_parameters():
            p.requires_grad = n.startswith("input_stem.")
        align_opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=args.weight_decay)
        for a_ep in range(1, args.align_epochs + 1):
            t0 = time.time()
            model.train()
            a_loss_s, a_n = 0.0, 0
            for x_b, ya_b, yp_b, yx_b in tr_loader:
                x_b, ya_b, yp_b, yx_b = x_b.to(device, non_blocking=True), ya_b.to(device, non_blocking=True), yp_b.to(device, non_blocking=True), yx_b.to(device, non_blocking=True)
                align_opt.zero_grad(set_to_none=True)
                al, pp, ax, sp = model(x_b)
                loss = bce(al, ya_b) + args.peak_loss_weight * huber(pp, yp_b) + args.aux_loss_weight * bce_aux(ax, yx_b) + args.sparsity_weight * sp
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                align_opt.step()
                a_loss_s += float(loss.item()) * x_b.size(0)
                a_n += x_b.size(0)
            va_l, va_p, va_pk, mfr = evaluate_bdhv2(model, va_loader, device, pos_weight, aux_pos_weight, args.peak_loss_weight, args.aux_loss_weight, args.sparsity_weight)
            tau_a = tune_threshold_on_val(ya[va_idx], va_p)
            ma = compute_all_metrics(ya[va_idx], yp[va_idx], va_p, va_pk, tau_a)
            print(f"Align {a_ep:02d}/{args.align_epochs:02d} ({time.time()-t0:.1f}s) | Loss={a_loss_s/a_n:.4f}/{va_l:.4f} | Val PR={ma['pr_auc']:.4f} TSS={ma['tss']:.4f} HSS={ma['hss']:.4f} Fire={100*mfr:.1f}%")
        for p in model.parameters():
            p.requires_grad = True

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(ep_idx: int) -> float:
        # Linear warmup for `warmup_epochs`, then cosine decay to 0.05 * lr
        if ep_idx < args.warmup_epochs:
            return float(ep_idx + 1) / float(max(1, args.warmup_epochs))
        progress = (ep_idx - args.warmup_epochs) / float(max(1, args.epochs - args.warmup_epochs))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)

    best_score, best_state, no_imp = -1.0, copy.deepcopy(model.state_dict()), 0
    history = []

    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss_sum, tr_n = 0.0, 0
        for x_b, ya_b, yp_b, yx_b in tr_loader:
            x_b = x_b.to(device, non_blocking=True)
            ya_b = ya_b.to(device, non_blocking=True)
            yp_b = yp_b.to(device, non_blocking=True)
            yx_b = yx_b.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            al, pp, ax, sp = model(x_b)
            loss = (
                bce(al, ya_b)
                + args.peak_loss_weight * huber(pp, yp_b)
                + args.aux_loss_weight * bce_aux(ax, yx_b)
                + args.sparsity_weight * sp
            )
            if args.noise_aug_std > 0.0:
                x_noisy = x_b + args.noise_aug_std * torch.randn_like(x_b)
                al_n, pp_n, _, _ = model(x_noisy)
                if args.consistency_weight > 0.0:
                    loss = loss + args.consistency_weight * (
                        nn.functional.mse_loss(torch.sigmoid(al_n), torch.sigmoid(al.detach()))
                        + 0.5 * huber(pp_n, pp.detach())
                    )
            if anchor_state is not None and args.anchor_weight > 0.0:
                anch = sum(((p - anchor_state[nm]) ** 2).sum() for nm, p in model.named_parameters() if p.requires_grad and nm in anchor_state)
                loss = loss + args.anchor_weight * anch
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            bs = x_b.size(0)
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs
        sched.step()
        tr_loss = tr_loss_sum / max(1, tr_n)

        va_loss, va_probs, va_peaks, mean_fr = evaluate_bdhv2(
            model, va_loader, device, pos_weight, aux_pos_weight,
            args.peak_loss_weight, args.aux_loss_weight, args.sparsity_weight,
        )
        tau_ep = tune_threshold_on_val(ya[va_idx], va_probs)
        m = compute_all_metrics(ya[va_idx], yp[va_idx], va_probs, va_peaks, tau_ep)
        m["mean_firing_rate"] = float(mean_fr)
        history.append({"epoch": ep, "train_loss": tr_loss, "val_loss": va_loss, **m})

        print(
            f"Epoch {ep:02d}/{args.epochs:02d} ({time.time()-t0:.1f}s) | "
            f"Loss={tr_loss:.4f}/{va_loss:.4f} | "
            f"Val Acc={100*m['accuracy']:.2f}% Prec={100*m['precision']:.2f}% Rec={100*m['recall']:.2f}% | "
            f"PR={m['pr_auc']:.4f} ROC={m['roc_auc']:.4f} TSS={m['tss']:.4f} HSS={m['hss']:.4f} "
            f"RMSE={m['peak_rmse']:.4f} Fire={100*mean_fr:.1f}%"
        )

        if m["pr_auc"] > best_score:
            best_score = m["pr_auc"]
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= args.patience:
                print(f"[BDHv2] Early stopping at epoch {ep} (best Val PR-AUC={best_score:.4f})")
                break

    model.load_state_dict(best_state)
    _, tr_probs, tr_peaks, _ = evaluate_bdhv2(model, tr_eval_loader, device, pos_weight, aux_pos_weight, args.peak_loss_weight, args.aux_loss_weight, args.sparsity_weight)
    _, va_probs, va_peaks, _ = evaluate_bdhv2(model, va_loader, device, pos_weight, aux_pos_weight, args.peak_loss_weight, args.aux_loss_weight, args.sparsity_weight)
    _, te_probs, te_peaks, te_fr = evaluate_bdhv2(model, te_loader, device, pos_weight, aux_pos_weight, args.peak_loss_weight, args.aux_loss_weight, args.sparsity_weight)

    tau = tune_threshold_on_val(ya[va_idx], va_probs)
    m_tr = compute_all_metrics(ya[tr_idx], yp[tr_idx], tr_probs, tr_peaks, tau)
    m_va = compute_all_metrics(ya[va_idx], yp[va_idx], va_probs, va_peaks, tau)
    m_te = compute_all_metrics(ya[te_idx], yp[te_idx], te_probs, te_peaks, tau)
    m_te["mean_firing_rate"] = float(te_fr)
    s12_mask = np.isin(te_idx, splits["test_idx_stride12"])
    m_te_s12 = compute_all_metrics(ya[te_idx][s12_mask], yp[te_idx][s12_mask], te_probs[s12_mask], te_peaks[s12_mask], tau)

    print("\n[BDHv2] Final Overfitting Audit & Held-Out Test Summary:")
    print(format_metrics_line("Train", m_tr))
    print(format_metrics_line("Val", m_va))
    print(format_metrics_line("Test s=1", m_te))
    print(format_metrics_line("Test s12", m_te_s12))

    ckpt_out = ARTIFACTS_DIR / f"{args.tag}_best.pt"
    torch.save({"config": dataclasses.asdict(cfg), "model_state_dict": best_state, "threshold": tau, "metrics": m_te}, ckpt_out)
    save_predictions_bundle(
        args.tag, splits, tr_probs, tr_peaks, va_probs, va_peaks, te_probs, te_peaks, tau,
        {"model": args.tag, "train": m_tr, "val": m_va, "test_stride1": m_te, "test_stride12": m_te_s12, "history": history},
    )
    print(f"[{args.tag}] Saved checkpoint: {ckpt_out}")


if __name__ == "__main__":
    main()
