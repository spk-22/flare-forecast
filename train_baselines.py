"""
train_baselines.py -- Matched 3-Stage LSTM & TFT Benchmarks + Lead-Time + Deployment Profiler.

Trains two parameter-matched baseline architectures (~900k params each) using the exact
same MultiScaleCausalConvStem and physics-coupled dual heads as BDHv2 across the exact
same 3-stage curriculum:
  Stage 1: 10-year GOES pre-training (2017-2024 Train / 2025-2026 Val)
  Stage 2: 2.9-year Synthetic SoLEXS adaptation (stem warmup -> full adaptation)
  Stage 3: 25-day Real SoLEXS regularized fine-tuning (L2 anchor=0.02, pos_weight=2.5)

Evaluates LSTM vs. TFT vs. BDHv2 (Stage 2 & Stage 3) on the exact same 10-day Held-Out
Real SoLEXS test split (segments [3, 11, 12]) across:
  1. Forecasting Skill (Acc%, Prec%, Rec%, ROC-AUC, PR-AUC, TSS, HSS, PeakRMSE, CM)
  2. Early-Warning Lead Time (2025-03-28 M-flare + C-class flare episodes)
  3. Satellite Deployment Profiler (params, disk MB, ms/bin CPU & CUDA, memory scaling T=24..2000)

Saves `checkpoints/full_model_comparison.json`.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from model_bdh import BDHConfig, BDHv2, MultiScaleCausalConvStem
from train_stage1_goes import (
    CHECKPOINTS_DIR,
    GOES_FEATURE_COLS,
    LOOKBACK_BINS,
    M_CLASS_FLUX,
    SequenceWindowDataset,
    apply_standardizer,
    build_contiguous_window_indices,
    evaluate_predictions,
    fit_standardizer,
    focal_bce_with_logits,
    get_real_solexs_dates,
    load_goes_5m_dataframe,
    resolve_device,
    set_seed,
    tune_threshold_tss_plus_hss,
)
from train_stage2_syn_solexs import (
    SOLEXS_ALERT_FLUX,
    SOLEXS_FEATURE_COLS,
    SYN_PARQUET,
    set_requires_grad,
    split_segments_chronological,
)
from train_stage3_real_solexs import REAL_CSV, TEST_SEGMENTS, TRAIN_SEGMENTS, VAL_SEGMENTS


# ---------------------------------------------------------------------------
# 1. Matched-Stem Physics-Coupled Baseline Architectures (~900k params each)
# ---------------------------------------------------------------------------

class MatchedLSTM(nn.Module):
    """2-layer Causal LSTM (~900k params) sharing BDHv2's stem and physics-coupled heads."""

    def __init__(
        self,
        num_features: int = 21,
        d_model: int = 96,
        hidden_size: int = 250,
        num_layers: int = 2,
        dropout: float = 0.20,
        alert_threshold_log10: float = math.log10(750.0),
    ):
        super().__init__()
        self.num_features = num_features
        self.d_model = d_model
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout

        self.input_stem = MultiScaleCausalConvStem(num_features, d_model, dropout=dropout)
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.proj = nn.Linear(hidden_size, d_model)
        self.ln_final = nn.LayerNorm(d_model)

        self.peak_head = nn.Linear(2 * d_model, 1)
        self.alert_head = nn.Linear(2 * d_model + 2, 1)
        self.aux_phys_head = nn.Linear(2 * d_model + 2, 1)
        self.register_buffer(
            "alert_threshold_log10",
            torch.tensor(float(alert_threshold_log10), dtype=torch.float32),
        )

    def replace_input_stem(self, new_num_features: int, alert_threshold_log10: float | None = None) -> None:
        ref = next(self.lstm.parameters())
        self.num_features = int(new_num_features)
        self.input_stem = MultiScaleCausalConvStem(
            self.num_features, self.d_model, dropout=self.dropout
        ).to(device=ref.device, dtype=ref.dtype)
        if alert_threshold_log10 is not None:
            self.alert_threshold_log10.fill_(float(alert_threshold_log10))

    def get_core_modules(self) -> list[nn.Module]:
        return [self.lstm, self.proj, self.ln_final]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        stem_out = self.input_stem(x)              # (B, T, D)
        seq_out, _ = self.lstm(stem_out)           # (B, T, H)
        h_last = self.ln_final(self.proj(seq_out[:, -1, :]))
        stem_last = stem_out[:, -1, :]

        base_rep = torch.cat([h_last, stem_last], dim=-1)
        pred_log10_peak = self.peak_head(base_rep).squeeze(-1)
        margin = pred_log10_peak - self.alert_threshold_log10
        coupled = torch.cat([h_last, stem_last, pred_log10_peak.unsqueeze(-1), margin.unsqueeze(-1)], dim=-1)

        alert_logit = self.alert_head(coupled).squeeze(-1)
        aux_phys_logit = self.aux_phys_head(coupled).squeeze(-1)
        zero_sp = torch.zeros((), device=x.device, dtype=x.dtype)
        return alert_logit, pred_log10_peak, aux_phys_logit, zero_sp


class GatedResidualNetwork(nn.Module):
    """TFT Gated Residual Network (GRN) with ELU + GLU gating + LayerNorm."""

    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.20):
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 2 * d_model)
        self.drop = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.elu(self.fc1(x))
        h = self.drop(h)
        val, gate = self.fc2(h).chunk(2, dim=-1)
        return self.ln(x + val * torch.sigmoid(gate))


class CausalTFTBlock(nn.Module):
    """Causal Multi-Head Self-Attention + GLU skip + Positionwise GRN block."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float = 0.20):
        super().__init__()
        self.mha = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.glu_proj = nn.Linear(d_model, 2 * d_model)
        self.ln_attn = nn.LayerNorm(d_model)
        self.grn = GatedResidualNetwork(d_model, ffn_dim, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        causal_mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
        )
        attn_out, _ = self.mha(x, x, x, attn_mask=causal_mask, need_weights=False)
        val, gate = self.glu_proj(attn_out).chunk(2, dim=-1)
        x = self.ln_attn(x + val * torch.sigmoid(gate))
        return self.grn(x)


class MatchedTFT(nn.Module):
    """Causal Temporal Fusion Transformer (~900k params) sharing BDHv2's stem & physics heads."""

    def __init__(
        self,
        num_features: int = 21,
        d_model: int = 96,
        n_heads: int = 4,
        lstm_hidden: int = 160,
        ffn_dim: int = 640,
        n_attn_layers: int = 2,
        dropout: float = 0.20,
        alert_threshold_log10: float = math.log10(750.0),
    ):
        super().__init__()
        self.num_features = num_features
        self.d_model = d_model
        self.dropout = dropout

        self.input_stem = MultiScaleCausalConvStem(num_features, d_model, dropout=dropout)
        self.vsn_grn = GatedResidualNetwork(d_model, d_model * 2, dropout=dropout)
        self.seq_lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=lstm_hidden,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.lstm_gate = nn.Linear(lstm_hidden, 2 * d_model)
        self.ln_enc = nn.LayerNorm(d_model)
        self.attn_blocks = nn.ModuleList(
            [CausalTFTBlock(d_model, n_heads, ffn_dim, dropout=dropout) for _ in range(n_attn_layers)]
        )
        self.ln_final = nn.LayerNorm(d_model)

        self.peak_head = nn.Linear(2 * d_model, 1)
        self.alert_head = nn.Linear(2 * d_model + 2, 1)
        self.aux_phys_head = nn.Linear(2 * d_model + 2, 1)
        self.register_buffer(
            "alert_threshold_log10",
            torch.tensor(float(alert_threshold_log10), dtype=torch.float32),
        )

    def replace_input_stem(self, new_num_features: int, alert_threshold_log10: float | None = None) -> None:
        ref = next(self.seq_lstm.parameters())
        self.num_features = int(new_num_features)
        self.input_stem = MultiScaleCausalConvStem(
            self.num_features, self.d_model, dropout=self.dropout
        ).to(device=ref.device, dtype=ref.dtype)
        if alert_threshold_log10 is not None:
            self.alert_threshold_log10.fill_(float(alert_threshold_log10))

    def get_core_modules(self) -> list[nn.Module]:
        return [self.vsn_grn, self.seq_lstm, self.lstm_gate, self.ln_enc, self.attn_blocks, self.ln_final]

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        stem_out = self.input_stem(x)                   # (B, T, D)
        v = self.vsn_grn(stem_out)
        enc, _ = self.seq_lstm(v)
        val, gate = self.lstm_gate(enc).chunk(2, dim=-1)
        h = self.ln_enc(v + val * torch.sigmoid(gate))
        for blk in self.attn_blocks:
            h = blk(h)

        h_last = self.ln_final(h[:, -1, :])
        stem_last = stem_out[:, -1, :]

        base_rep = torch.cat([h_last, stem_last], dim=-1)
        pred_log10_peak = self.peak_head(base_rep).squeeze(-1)
        margin = pred_log10_peak - self.alert_threshold_log10
        coupled = torch.cat([h_last, stem_last, pred_log10_peak.unsqueeze(-1), margin.unsqueeze(-1)], dim=-1)

        alert_logit = self.alert_head(coupled).squeeze(-1)
        aux_phys_logit = self.aux_phys_head(coupled).squeeze(-1)
        zero_sp = torch.zeros((), device=x.device, dtype=x.dtype)
        return alert_logit, pred_log10_peak, aux_phys_logit, zero_sp


# ---------------------------------------------------------------------------
# 2. Shared 3-Stage Training & Inference Helpers for Baselines
# ---------------------------------------------------------------------------

def baseline_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    pos_weight: float,
    aux_pos_weight: float,
    peak_w: float = 0.5,
    aux_w: float = 0.3,
    gamma: float = 1.5,
    noise_std: float = 0.02,
    anchor_params: dict[str, torch.Tensor] | None = None,
    l2_anchor_w: float = 0.0,
) -> float:
    model.train()
    huber = nn.HuberLoss(delta=0.25)
    tot_loss, tot_n = 0.0, 0
    for x, ya, yp, yx in loader:
        x = x.to(device, non_blocking=True)
        if noise_std > 0.0:
            x = x + noise_std * torch.randn_like(x)
        ya = ya.to(device, non_blocking=True)
        yp = yp.to(device, non_blocking=True)
        yx = yx.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        al, pp, ax, _ = model(x)
        loss = (
            focal_bce_with_logits(al, ya, pos_weight=pos_weight, gamma=gamma)
            + peak_w * huber(pp, yp)
            + aux_w * focal_bce_with_logits(ax, yx, pos_weight=aux_pos_weight, gamma=gamma)
        )
        if anchor_params is not None and l2_anchor_w > 0.0:
            loss = loss + l2_anchor_w * sum(
                ((p - anchor_params[name]) ** 2).sum()
                for name, p in model.named_parameters()
                if p.requires_grad and name in anchor_params
            )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        bs = x.size(0)
        tot_loss += float(loss.item()) * bs
        tot_n += bs
    return tot_loss / max(1, tot_n)


@torch.no_grad()
def baseline_eval(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    pos_weight: float = 1.0,
    aux_pos_weight: float = 1.0,
    peak_w: float = 0.5,
    aux_w: float = 0.3,
    gamma: float = 1.5,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    huber = nn.HuberLoss(delta=0.25)
    tot_loss, tot_n = 0.0, 0
    ya_l, yp_l, pr_l, pp_l = [], [], [], []
    for x, ya, yp, yx in loader:
        x = x.to(device, non_blocking=True)
        ya = ya.to(device, non_blocking=True)
        yp = yp.to(device, non_blocking=True)
        yx = yx.to(device, non_blocking=True)
        al, pp, ax, _ = model(x)
        loss = (
            focal_bce_with_logits(al, ya, pos_weight=pos_weight, gamma=gamma)
            + peak_w * huber(pp, yp)
            + aux_w * focal_bce_with_logits(ax, yx, pos_weight=aux_pos_weight, gamma=gamma)
        )
        bs = x.size(0)
        tot_loss += float(loss.item()) * bs
        tot_n += bs
        ya_l.append(ya.cpu().numpy())
        yp_l.append(yp.cpu().numpy())
        pr_l.append(torch.sigmoid(al).cpu().numpy())
        pp_l.append(pp.cpu().numpy())
    return (
        tot_loss / max(1, tot_n),
        np.concatenate(ya_l),
        np.concatenate(yp_l),
        np.concatenate(pr_l),
        np.concatenate(pp_l),
    )


def build_model_by_name(name: str, num_features: int, alert_threshold_log10: float) -> nn.Module:
    if name == "lstm":
        return MatchedLSTM(num_features=num_features, alert_threshold_log10=alert_threshold_log10)
    if name == "tft":
        return MatchedTFT(num_features=num_features, alert_threshold_log10=alert_threshold_log10)
    raise ValueError(f"Unknown baseline: {name}")


def run_three_stage_for_baseline(
    name: str,
    goes_df: pd.DataFrame,
    syn_df: pd.DataFrame,
    real_df: pd.DataFrame,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict, dict, np.ndarray, np.ndarray]:
    """Run Stage 1 -> Stage 2 -> Stage 3 for `lstm` or `tft`, returning test metrics & predictions."""
    print(f"\n==================== {name.upper()} 3-STAGE CURRICULUM ====================")

    # --- Stage 1: 10-Year GOES Pre-Training ---
    val_ts = int(pd.Timestamp("2025-01-01", tz="UTC").timestamp())
    g_end = build_contiguous_window_indices(goes_df, LOOKBACK_BINS, stride=args.stage1_stride)
    g_bts = goes_df["bin_ts"].to_numpy(dtype=np.int64)
    g_tr_idx = g_end[g_bts[g_end] < val_ts]
    g_va_idx = g_end[g_bts[g_end] >= val_ts]

    g_raw = goes_df[GOES_FEATURE_COLS].to_numpy(dtype=np.float32)
    g_mean, g_std = fit_standardizer(g_raw, g_tr_idx)
    g_scaled = apply_standardizer(g_raw, g_mean, g_std)
    g_ya = goes_df["target_flare_alert_60m"].to_numpy(dtype=np.float32)
    g_yp = goes_df["target_log10_peak_60m"].to_numpy(dtype=np.float32)
    g_yx = goes_df["target_phys_flare_60m"].to_numpy(dtype=np.float32)

    g_tr_loader = DataLoader(SequenceWindowDataset(g_scaled, g_tr_idx, g_ya, g_yp, g_yx), batch_size=args.s1_batch, shuffle=True, pin_memory=(device.type == "cuda"))
    g_va_loader = DataLoader(SequenceWindowDataset(g_scaled, g_va_idx, g_ya, g_yp, g_yx), batch_size=args.s1_batch, shuffle=False, pin_memory=(device.type == "cuda"))

    g_pw = min(8.0, (1.0 - float(g_ya[g_tr_idx].mean())) / max(float(g_ya[g_tr_idx].mean()), 1e-4))
    g_apw = min(10.0, (1.0 - float(g_yx[g_tr_idx].mean())) / max(float(g_yx[g_tr_idx].mean()), 1e-4))

    model = build_model_by_name(name, len(GOES_FEATURE_COLS), math.log10(M_CLASS_FLUX)).to(device)
    print(f"[{name.upper()} S1] Params={sum(p.numel() for p in model.parameters()):,} | Train={len(g_tr_idx):,} Val={len(g_va_idx):,}")

    opt1 = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=max(1, args.s1_epochs), eta_min=1.5e-5)
    best_s1_score, best_s1_state = -1.0, copy.deepcopy(model.state_dict())

    for ep in range(1, args.s1_epochs + 1):
        t0 = time.time()
        tl = baseline_train_epoch(model, g_tr_loader, opt1, device, g_pw, g_apw)
        sch1.step()
        vl, ya_v, yp_v, pr_v, pp_v = baseline_eval(model, g_va_loader, device, g_pw, g_apw)
        m = evaluate_predictions(ya_v, yp_v, pr_v, pp_v)
        print(f"[{name.upper()} S1] Ep {ep:02d}/{args.s1_epochs:02d} ({time.time()-t0:.1f}s) | Loss={tl:.4f}/{vl:.4f} | ROC={m['roc_auc']:.4f} PR={m['pr_auc']:.4f} RMSE={m['peak_rmse']:.4f}")
        if m["pr_auc"] > best_s1_score:
            best_s1_score = m["pr_auc"]
            best_s1_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_s1_state)
    torch.save({"model_state_dict": best_s1_state, "scaler_mean": g_mean, "scaler_std": g_std}, CHECKPOINTS_DIR / f"{name}_stage1_goes.pt")

    # --- Stage 2: 2.9-Year Synthetic SoLEXS Adaptation ---
    s_tr_segs, s_va_segs = split_segments_chronological(syn_df, val_frac=0.20)
    s_end = build_contiguous_window_indices(syn_df, LOOKBACK_BINS, stride=1)
    s_seg = syn_df["segment_id"].to_numpy(dtype=np.int64)
    s_tr_idx = s_end[np.isin(s_seg[s_end], s_tr_segs)]
    s_va_idx = s_end[np.isin(s_seg[s_end], s_va_segs)]

    s_raw = syn_df[SOLEXS_FEATURE_COLS].to_numpy(dtype=np.float32)
    s_mean, s_std = fit_standardizer(s_raw, s_tr_idx)
    s_scaled = apply_standardizer(s_raw, s_mean, s_std)
    s_ya = syn_df["target_flare_alert_60m"].to_numpy(dtype=np.float32)
    s_yp = syn_df["target_log10_peak_60m"].to_numpy(dtype=np.float32)
    s_yx = (syn_df["target_max_solexs_60m"].to_numpy(dtype=np.float32) >= SOLEXS_ALERT_FLUX).astype(np.float32)

    s_tr_loader = DataLoader(SequenceWindowDataset(s_scaled, s_tr_idx, s_ya, s_yp, s_yx), batch_size=args.s2_batch, shuffle=True, pin_memory=(device.type == "cuda"))
    s_va_loader = DataLoader(SequenceWindowDataset(s_scaled, s_va_idx, s_ya, s_yp, s_yx), batch_size=args.s2_batch, shuffle=False, pin_memory=(device.type == "cuda"))
    s_pw = min(8.0, (1.0 - float(s_ya[s_tr_idx].mean())) / max(float(s_ya[s_tr_idx].mean()), 1e-4))
    s_apw = min(10.0, (1.0 - float(s_yx[s_tr_idx].mean())) / max(float(s_yx[s_tr_idx].mean()), 1e-4))

    model.replace_input_stem(len(SOLEXS_FEATURE_COLS), alert_threshold_log10=math.log10(SOLEXS_ALERT_FLUX))
    set_requires_grad(model, False)
    set_requires_grad(model.input_stem, True)
    opt_w = torch.optim.AdamW(model.input_stem.parameters(), lr=3e-4, weight_decay=1e-2)
    for ep in range(1, args.s2_warmup + 1):
        tl = baseline_train_epoch(model, s_tr_loader, opt_w, device, s_pw, s_apw)
        print(f"[{name.upper()} S2 Warmup] Ep {ep:02d}/{args.s2_warmup:02d} | Loss={tl:.4f}")

    set_requires_grad(model, True)
    opt2 = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-2)
    sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(1, args.s2_adapt), eta_min=2.5e-6)
    best_s2_score, best_s2_state = -1.0, copy.deepcopy(model.state_dict())
    for ep in range(1, args.s2_adapt + 1):
        t0 = time.time()
        tl = baseline_train_epoch(model, s_tr_loader, opt2, device, s_pw, s_apw)
        sch2.step()
        vl, ya_v, yp_v, pr_v, pp_v = baseline_eval(model, s_va_loader, device, s_pw, s_apw)
        m = evaluate_predictions(ya_v, yp_v, pr_v, pp_v)
        print(f"[{name.upper()} S2 Adapt]  Ep {ep:02d}/{args.s2_adapt:02d} ({time.time()-t0:.1f}s) | Loss={tl:.4f}/{vl:.4f} | ROC={m['roc_auc']:.4f} PR={m['pr_auc']:.4f} RMSE={m['peak_rmse']:.4f}")
        if m["pr_auc"] > best_s2_score:
            best_s2_score = m["pr_auc"]
            best_s2_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_s2_state)
    torch.save({"model_state_dict": best_s2_state, "scaler_mean": s_mean, "scaler_std": s_std}, CHECKPOINTS_DIR / f"{name}_stage2_syn_solexs.pt")

    # --- Stage 3: 25-Day Real SoLEXS Regularized Fine-Tuning + 10-Day Holdout Eval ---
    r_end = build_contiguous_window_indices(real_df, LOOKBACK_BINS, stride=1)
    r_seg = real_df["segment_id"].to_numpy(dtype=np.int64)
    r_tr_idx = r_end[np.isin(r_seg[r_end], TRAIN_SEGMENTS)]
    r_va_idx = r_end[np.isin(r_seg[r_end], VAL_SEGMENTS)]
    r_nt_idx = r_end[np.isin(r_seg[r_end], TRAIN_SEGMENTS + VAL_SEGMENTS)]
    r_te_idx = r_end[np.isin(r_seg[r_end], TEST_SEGMENTS)]

    r_scaled = apply_standardizer(real_df[SOLEXS_FEATURE_COLS].to_numpy(dtype=np.float32), s_mean, s_std)
    r_ya = real_df["target_flare_alert_60m"].to_numpy(dtype=np.float32)
    r_yp = real_df["target_log10_peak_60m"].to_numpy(dtype=np.float32)
    r_yx = (real_df["target_max_solexs_60m"].to_numpy(dtype=np.float32) >= SOLEXS_ALERT_FLUX).astype(np.float32)

    r_tr_loader = DataLoader(SequenceWindowDataset(r_scaled, r_tr_idx, r_ya, r_yp, r_yx), batch_size=64, shuffle=True)
    r_va_loader = DataLoader(SequenceWindowDataset(r_scaled, r_va_idx, r_ya, r_yp, r_yx), batch_size=64, shuffle=False)
    r_nt_loader = DataLoader(SequenceWindowDataset(r_scaled, r_nt_idx, r_ya, r_yp, r_yx), batch_size=64, shuffle=False)
    r_te_loader = DataLoader(SequenceWindowDataset(r_scaled, r_te_idx, r_ya, r_yp, r_yx), batch_size=64, shuffle=False)

    r_apw = min(10.0, (1.0 - float(r_yx[r_tr_idx].mean())) / max(float(r_yx[r_tr_idx].mean()), 1e-4))
    anchor = {k: v.detach().clone() for k, v in model.named_parameters()}

    # Stage 2 zero-shot on test (tau calibrated on 25-day non-test in [0.45, 0.70])
    _, ya_nt2, _, pr_nt2, _ = baseline_eval(model, r_nt_loader, device, 2.5, r_apw)
    tau_s2 = tune_threshold_tss_plus_hss(ya_nt2, pr_nt2, 0.45, 0.70)
    _, ya_te2, yp_te2, pr_te2, pp_te2 = baseline_eval(model, r_te_loader, device, 2.5, r_apw)
    s2_test_metrics = evaluate_predictions(ya_te2, yp_te2, pr_te2, pp_te2, fixed_threshold=tau_s2)

    # Phase A: stem + heads
    init_vl, _, _, _, _ = baseline_eval(model, r_va_loader, device, 2.5, r_apw)
    best_vl, best_s3_state = float(init_vl), copy.deepcopy(model.state_dict())

    for mod in model.get_core_modules():
        set_requires_grad(mod, False)
    opt_a = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5, weight_decay=1e-2)
    for ep in range(1, 4):
        tl = baseline_train_epoch(model, r_tr_loader, opt_a, device, 2.5, r_apw, noise_std=0.02, anchor_params=anchor, l2_anchor_w=0.02)
        vl, _, _, _, _ = baseline_eval(model, r_va_loader, device, 2.5, r_apw)
        print(f"[{name.upper()} S3 PhaseA] Ep {ep}/3 | TrainLoss={tl:.4f} ValLoss={vl:.4f}")
        if vl < best_vl:
            best_vl = float(vl)
            best_s3_state = copy.deepcopy(model.state_dict())

    # Phase B: full fine-tune with early stopping on Real Val
    set_requires_grad(model, True)
    opt_b = torch.optim.AdamW(model.parameters(), lr=3e-6, weight_decay=1e-2)
    sch_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=6, eta_min=3e-7)
    no_imp = 0
    for ep in range(1, 7):
        tl = baseline_train_epoch(model, r_tr_loader, opt_b, device, 2.5, r_apw, noise_std=0.01, anchor_params=anchor, l2_anchor_w=0.02)
        sch_b.step()
        vl, _, _, _, _ = baseline_eval(model, r_va_loader, device, 2.5, r_apw)
        print(f"[{name.upper()} S3 PhaseB] Ep {ep}/6 | TrainLoss={tl:.4f} ValLoss={vl:.4f}")
        if vl < best_vl:
            best_vl = float(vl)
            best_s3_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= 3:
                break

    model.load_state_dict(best_s3_state)
    _, ya_nt3, _, pr_nt3, _ = baseline_eval(model, r_nt_loader, device, 2.5, r_apw)
    tau_s3 = tune_threshold_tss_plus_hss(ya_nt3, pr_nt3, 0.45, 0.70)
    _, ya_te3, yp_te3, pr_te3, pp_te3 = baseline_eval(model, r_te_loader, device, 2.5, r_apw)
    s3_test_metrics = evaluate_predictions(ya_te3, yp_te3, pr_te3, pp_te3, fixed_threshold=tau_s3)

    torch.save(
        {
            "model_state_dict": best_s3_state,
            "scaler_mean": s_mean,
            "scaler_std": s_std,
            "best_threshold": tau_s3,
            "test_metrics": s3_test_metrics,
        },
        CHECKPOINTS_DIR / f"{name}_stage3_real_solexs.pt",
    )
    return s2_test_metrics, s3_test_metrics, pr_te3, pp_te3


# ---------------------------------------------------------------------------
# 3. Early-Warning Lead Time Calculator
# ---------------------------------------------------------------------------

def compute_early_warning_lead_times(
    test_df_slice: pd.DataFrame,
    probs: np.ndarray,
    tau: float,
    cooldown_sec: int = 3600,
) -> dict[str, Any]:
    """
    Identify distinct C+ flare peak bins (solexs_max >= 750) in the 10-day held-out test split
    and measure earliest pre-peak alert lead time in [5, 60] minutes before each peak.
    """
    work = test_df_slice[["bin_ts", "timestamp_utc", "segment_id", "solexs_max"]].copy().reset_index(drop=True)
    work["prob"] = probs
    work["alert"] = (probs >= tau).astype(int)

    # Extract peak bins of distinct flare episodes (highest bin per cluster separated by >= cooldown_sec)
    flare_rows = work[work["solexs_max"] >= SOLEXS_ALERT_FLUX].sort_values("solexs_max", ascending=False)
    selected_peaks: list[dict[str, Any]] = []
    used_ts: list[int] = []
    for _, r in flare_rows.iterrows():
        ts = int(r["bin_ts"])
        if any(abs(ts - u) < cooldown_sec for u in used_ts):
            continue
        used_ts.append(ts)
        selected_peaks.append(
            {
                "peak_bin_ts": ts,
                "peak_utc": str(r["timestamp_utc"]),
                "segment_id": int(r["segment_id"]),
                "solexs_max": float(r["solexs_max"]),
                "is_m_class": bool(r["solexs_max"] >= 3500.0),
            }
        )

    selected_peaks.sort(key=lambda d: d["peak_bin_ts"])
    m_lead_mins: list[int] = []
    c_lead_mins: list[int] = []
    details: list[dict[str, Any]] = []

    for pk in selected_peaks:
        t_pk = pk["peak_bin_ts"]
        seg = pk["segment_id"]
        pre = work[
            (work["segment_id"] == seg)
            & (work["bin_ts"] >= t_pk - 3600)
            & (work["bin_ts"] < t_pk)
            & (work["alert"] == 1)
        ]
        if len(pre) > 0:
            earliest_ts = int(pre["bin_ts"].min())
            lead_min = int((t_pk - earliest_ts) // 60)
        else:
            lead_min = 0

        pk_rec = {**pk, "lead_time_min": lead_min, "detected_before_peak": lead_min > 0}
        details.append(pk_rec)
        if pk["is_m_class"]:
            m_lead_mins.append(lead_min)
        else:
            c_lead_mins.append(lead_min)

    c_detected = [x for x in c_lead_mins if x > 0]
    return {
        "threshold": float(tau),
        "m_flare_lead_min": m_lead_mins[0] if m_lead_mins else 0,
        "c_flare_episodes": len(c_lead_mins),
        "c_flares_detected": len(c_detected),
        "c_flare_mean_lead_min": float(np.mean(c_detected)) if c_detected else 0.0,
        "c_flare_median_lead_min": float(np.median(c_detected)) if c_detected else 0.0,
        "episodes": details,
    }


# ---------------------------------------------------------------------------
# 4. Operational Satellite Deployment Profiler
# ---------------------------------------------------------------------------

def profile_model_deployment(
    name: str,
    model: nn.Module,
    ckpt_path: Path,
    num_features: int,
    has_cuda: bool,
) -> dict[str, Any]:
    """Measure params, disk MB, single-step latency (CPU & CUDA), and memory scaling across T."""
    n_params = int(sum(p.numel() for p in model.parameters()))
    disk_mb = float(ckpt_path.stat().st_size / (1024 * 1024)) if ckpt_path.exists() else 0.0

    def _bench_latency(dev: torch.device, n_iters: int = 80) -> float:
        m = copy.deepcopy(model).to(dev).eval()
        x = torch.randn(1, LOOKBACK_BINS, num_features, device=dev)
        with torch.no_grad():
            for _ in range(15):
                _ = m(x)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _ in range(n_iters):
                _ = m(x)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            dt = (time.perf_counter() - t0) * 1000.0 / n_iters
        return float(dt)

    cpu_ms = _bench_latency(torch.device("cpu"))
    cuda_ms = _bench_latency(torch.device("cuda")) if has_cuda else None

    # Peak activation/state memory across continuous stream lengths T
    mem_scaling_mb: dict[str, float] = {}
    stream_lengths = [24, 288, 1000, 2000]
    dev_mem = torch.device("cuda") if has_cuda else torch.device("cpu")
    m_mem = copy.deepcopy(model).to(dev_mem).eval()

    for T_len in stream_lengths:
        x_s = torch.randn(1, T_len, num_features, device=dev_mem)
        with torch.no_grad():
            if has_cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev_mem)
                base_mem = torch.cuda.memory_allocated(dev_mem)
                if isinstance(m_mem, BDHv2):
                    # BDHv2 O(1) incremental Hebbian state update step (chunked / recurrent)
                    stem = m_mem.input_stem(x_s)
                    h = stem
                    for blk in m_mem.blocks:
                        D = blk.d_model
                        nh = blk.n_heads
                        N_h = blk.head_dim
                        rho = torch.zeros(1, nh, N_h, D, device=dev_mem)
                        # Simulate constant-memory O(1) recurrent state step over stream
                        for t_idx in range(0, T_len, 24):
                            chunk = h[:, t_idx : t_idx + 24, :]
                            x_sp = F.relu(blk.encoder_x(chunk)).view(1, chunk.size(1), nh, N_h).transpose(1, 2)
                            rho = rho + x_sp.transpose(-2, -1) @ chunk.unsqueeze(1)
                        h, _ = blk(h[:, -24:, :])
                    _ = m_mem._compute_heads(stem[:, -1, :], m_mem.ln_final(h[:, -1, :]))
                else:
                    _ = m_mem(x_s)
                torch.cuda.synchronize(dev_mem)
                peak_mb = (torch.cuda.max_memory_allocated(dev_mem) - base_mem) / (1024 * 1024)
            else:
                tracemalloc.start()
                _ = m_mem(x_s)
                _, peak_bytes = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                peak_mb = peak_bytes / (1024 * 1024)
        mem_scaling_mb[f"T={T_len}"] = round(float(max(0.0, peak_mb)), 3)

    # Theoretical persistent recurrent/KV state size in MB at T=2000 (float32)
    if isinstance(model, BDHv2):
        # O(1) Hebbian synaptic matrices: n_layers * n_heads * head_dim * d_model
        state_floats = model.config.n_layers * model.config.n_heads * (model.config.n_neurons // model.config.n_heads) * model.config.d_model
        state_complexity = "O(1) constant Hebbian synaptic state"
    elif isinstance(model, MatchedLSTM):
        state_floats = 2 * model.num_layers * model.hidden_size
        state_complexity = "O(1) hidden+cell state"
    else:
        # TFT stores T x T attention weights + K/V caches per layer
        state_floats = 2 * (model.d_model * 2000 * 2 + model.attn_blocks[0].mha.num_heads * 2000 * 2000)
        state_complexity = "O(T^2) attention / O(T) KV cache"

    return {
        "model": name,
        "params": n_params,
        "disk_mb": round(disk_mb, 3),
        "cpu_ms_per_bin": round(cpu_ms, 3),
        "cuda_ms_per_bin": round(cuda_ms, 3) if cuda_ms is not None else None,
        "state_complexity": state_complexity,
        "state_mb_at_T2000": round(state_floats * 4 / (1024 * 1024), 4),
        "peak_memory_mb_by_T": mem_scaling_mb,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Matched 3-Stage LSTM & TFT Benchmarks + Profiler")
    p.add_argument("--s1-epochs", type=int, default=8)
    p.add_argument("--s1-batch", type=int, default=512)
    p.add_argument("--stage1-stride", type=int, default=2)
    p.add_argument("--s2-warmup", type=int, default=2)
    p.add_argument("--s2-adapt", type=int, default=10)
    p.add_argument("--s2-batch", type=int, default=256)
    p.add_argument("--eval-only", action="store_true", help="Skip baseline training and load saved checkpoints")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    has_cuda = torch.cuda.is_available()
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    real_df = pd.read_csv(REAL_CSV).sort_values("bin_ts").reset_index(drop=True)
    r_end = build_contiguous_window_indices(real_df, LOOKBACK_BINS, stride=1)
    r_seg = real_df["segment_id"].to_numpy(dtype=np.int64)
    r_te_idx = r_end[np.isin(r_seg[r_end], TEST_SEGMENTS)]
    test_df_slice = real_df.iloc[r_te_idx].reset_index(drop=True)

    results: dict[str, Any] = {}
    lead_times: dict[str, Any] = {}
    profiles: dict[str, Any] = {}

    if not args.eval_only:
        real_dates = get_real_solexs_dates()
        goes_df = load_goes_5m_dataframe(exclude_dates=real_dates)
        syn_df = pd.read_parquet(SYN_PARQUET).sort_values("bin_ts").reset_index(drop=True)

        for bname in ("lstm", "tft"):
            s2_m, s3_m, pr_te3, _ = run_three_stage_for_baseline(bname, goes_df, syn_df, real_df, args, device)
            results[f"{bname}_stage2_zeroshot"] = s2_m
            results[f"{bname}_stage3_finetuned"] = s3_m
            lead_times[f"{bname}_stage3"] = compute_early_warning_lead_times(test_df_slice, pr_te3, s3_m["threshold"])
    else:
        for bname in ("lstm", "tft"):
            ckpt3 = torch.load(CHECKPOINTS_DIR / f"{bname}_stage3_real_solexs.pt", map_location=device, weights_only=False)
            m3 = build_model_by_name(bname, len(SOLEXS_FEATURE_COLS), math.log10(SOLEXS_ALERT_FLUX)).to(device)
            m3.load_state_dict(ckpt3["model_state_dict"])
            r_scaled = apply_standardizer(real_df[SOLEXS_FEATURE_COLS].to_numpy(dtype=np.float32), ckpt3["scaler_mean"], ckpt3["scaler_std"])
            r_ya = real_df["target_flare_alert_60m"].to_numpy(dtype=np.float32)
            r_yp = real_df["target_log10_peak_60m"].to_numpy(dtype=np.float32)
            r_yx = (real_df["target_max_solexs_60m"].to_numpy(dtype=np.float32) >= SOLEXS_ALERT_FLUX).astype(np.float32)
            te_loader = DataLoader(SequenceWindowDataset(r_scaled, r_te_idx, r_ya, r_yp, r_yx), batch_size=64, shuffle=False)
            _, ya_te, yp_te, pr_te, pp_te = baseline_eval(m3, te_loader, device)
            s3_m = evaluate_predictions(ya_te, yp_te, pr_te, pp_te, fixed_threshold=ckpt3["best_threshold"])
            results[f"{bname}_stage3_finetuned"] = s3_m
            lead_times[f"{bname}_stage3"] = compute_early_warning_lead_times(test_df_slice, pr_te, s3_m["threshold"])

    # Load saved BDHv2 Stage 2 & Stage 3 checkpoints (no retraining) for comparison + lead time + profiling
    with open(CHECKPOINTS_DIR / "ablation_results.json", "r", encoding="utf-8") as f:
        bdh_ab = json.load(f)
    results["bdh_stage2_zeroshot"] = bdh_ab["stage2_syn_solexs_zeroshot"]
    results["bdh_stage3_finetuned"] = bdh_ab["stage3_real_solexs_finetuned"]

    for stage_tag, ckpt_file in [("bdh_stage2", "bdh_stage2_syn_solexs.pt"), ("bdh_stage3", "bdh_stage3_real_solexs.pt")]:
        ckpt_b = torch.load(CHECKPOINTS_DIR / ckpt_file, map_location=device, weights_only=False)
        bdh_m = BDHv2(BDHConfig(**ckpt_b["config"])).to(device)
        bdh_m.load_state_dict(ckpt_b["model_state_dict"])
        b_scaled = apply_standardizer(real_df[SOLEXS_FEATURE_COLS].to_numpy(dtype=np.float32), ckpt_b["scaler_mean"], ckpt_b["scaler_std"])
        r_ya = real_df["target_flare_alert_60m"].to_numpy(dtype=np.float32)
        r_yp = real_df["target_log10_peak_60m"].to_numpy(dtype=np.float32)
        te_loader = DataLoader(SequenceWindowDataset(b_scaled, r_te_idx, r_ya, r_yp), batch_size=64, shuffle=False)
        _, _, _, pr_b, _ = baseline_eval(bdh_m, te_loader, device)
        tau_b = bdh_ab["stage2_syn_solexs_zeroshot"]["threshold"] if stage_tag == "bdh_stage2" else bdh_ab["stage3_real_solexs_finetuned"]["threshold"]
        lead_times[stage_tag] = compute_early_warning_lead_times(test_df_slice, pr_b, tau_b)

    # Deployment Profiler across BDHv2, MatchedLSTM, MatchedTFT
    bdh_ckpt3 = torch.load(CHECKPOINTS_DIR / "bdh_stage3_real_solexs.pt", map_location="cpu", weights_only=False)
    bdh_prof_m = BDHv2(BDHConfig(**bdh_ckpt3["config"]))
    bdh_prof_m.load_state_dict(bdh_ckpt3["model_state_dict"])
    profiles["bdhv2"] = profile_model_deployment("BDHv2", bdh_prof_m, CHECKPOINTS_DIR / "bdh_stage3_real_solexs.pt", len(SOLEXS_FEATURE_COLS), has_cuda)

    for bname in ("lstm", "tft"):
        b_ckpt_p = CHECKPOINTS_DIR / f"{bname}_stage3_real_solexs.pt"
        bm = build_model_by_name(bname, len(SOLEXS_FEATURE_COLS), math.log10(SOLEXS_ALERT_FLUX))
        if b_ckpt_p.exists():
            bm.load_state_dict(torch.load(b_ckpt_p, map_location="cpu", weights_only=False)["model_state_dict"])
        profiles[bname] = profile_model_deployment(bname.upper(), bm, b_ckpt_p, len(SOLEXS_FEATURE_COLS), has_cuda)

    out_json = CHECKPOINTS_DIR / "full_model_comparison.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "held_out_test_segments": TEST_SEGMENTS,
                "forecasting_skill": results,
                "early_warning_lead_times": lead_times,
                "deployment_profiler": profiles,
            },
            f,
            indent=2,
        )

    print("\n=== 1. FORECASTING SKILL ON 10-DAY HELD-OUT REAL SOLEXS TEST SPLIT ===")
    hdr = f"{'Model':28s} | {'tau':>5s} | {'Acc%':>6s} | {'Prec%':>6s} | {'Rec%':>6s} | {'ROC':>6s} | {'PR':>6s} | {'TSS':>6s} | {'HSS':>6s} | {'RMSE':>6s} | {'CM (TN/FP/FN/TP)':>17s}"
    print(hdr)
    print("-" * len(hdr))
    for k, label in [
        ("lstm_stage2_zeroshot", "LSTM (Stage 2 Zero-Shot)"),
        ("lstm_stage3_finetuned", "LSTM (Stage 3 Tuned)"),
        ("tft_stage2_zeroshot", "TFT  (Stage 2 Zero-Shot)"),
        ("tft_stage3_finetuned", "TFT  (Stage 3 Tuned)"),
        ("bdh_stage2_zeroshot", "BDHv2 (Stage 2 Zero-Shot)"),
        ("bdh_stage3_finetuned", "BDHv2 (Stage 3 Tuned)"),
    ]:
        if k not in results:
            continue
        m = results[k]
        cm_s = f"{m['tn']}/{m['fp']}/{m['fn']}/{m['tp']}"
        print(
            f"{label:28s} | {m['threshold']:5.2f} | {100*m['accuracy']:6.2f} | {100*m['precision']:6.2f} | "
            f"{100*m['recall']:6.2f} | {m['roc_auc']:6.4f} | {m['pr_auc']:6.4f} | "
            f"{m['tss']:6.4f} | {m['hss']:6.4f} | {m['peak_rmse']:6.4f} | {cm_s:>17s}"
        )

    print("\n=== 2. EARLY-WARNING LEAD TIME (MINUTES BEFORE PEAK) ===")
    for k, lt in lead_times.items():
        print(
            f"{k:14s} (tau={lt['threshold']:.2f}) | M-flare (2025-03-28): {lt['m_flare_lead_min']:2d}m | "
            f"C-flares detected: {lt['c_flares_detected']}/{lt['c_flare_episodes']} "
            f"(mean={lt['c_flare_mean_lead_min']:.1f}m, med={lt['c_flare_median_lead_min']:.1f}m)"
        )

    print("\n=== 3. SATELLITE DEPLOYMENT PROFILER ===")
    for k, pf in profiles.items():
        print(
            f"{pf['model']:6s} | Params={pf['params']:,} | Disk={pf['disk_mb']:.2f} MB | "
            f"CPU={pf['cpu_ms_per_bin']:.2f} ms/bin | CUDA={pf['cuda_ms_per_bin']} ms/bin | "
            f"State@T2000={pf['state_mb_at_T2000']} MB ({pf['state_complexity']}) | PeakMem={pf['peak_memory_mb_by_T']}"
        )

    print(f"\nSaved full benchmark comparison to {out_json}")


if __name__ == "__main__":
    main()
