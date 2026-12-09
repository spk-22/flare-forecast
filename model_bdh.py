"""
model_bdh.py -- BDHv2: Continuous-Telemetry Baby Dragon Hatchling for Solar Flare Forecasting.

Upgrades from BDHv1:
  1. MultiScaleCausalConvStem:
       LayerNorm(F) -> parallel strictly-causal Conv1d branches (k=1, 3, 6 left-padded
       by k-1 for zero future leakage) -> concat(D) -> GELU -> Linear(D, D) ->
       Dropout(0.20) -> LayerNorm(D).
       Swappable via .replace_input_stem(new_num_features, alert_threshold_log10=...)
       when transferring Stage 1 (GOES) -> Stages 2 & 3 (SoLEXS).
  2. Multi-Head Sparse Synaptic Core (n_layers=2, n_heads=4, N=1536 -> 384/head):
       - Sparse positive neuron expansion: Linear(D, N) + ReLU
       - Multi-head Rotary Position Embeddings (RoPE) across T=24 5-minute bins
       - Causal Hebbian linear attention (Q @ K^T without softmax, strictly s < t)
       - Co-activation gating (x_sparse * y_sparse) + Dropout(0.20) + Linear(N, D)
       - Explicit L1 sparsity_loss (mean ReLU firing activation)
  3. Physics-Coupled Dual Heads + Auxiliary Physical Flare Head:
       - peak_head predicts pred_log10_peak first from [bdh_last_bin, stem_last_bin]
       - alert_head & aux_phys_head read:
           [bdh_last_bin, stem_last_bin, pred_log10_peak, pred_log10_peak - alert_threshold_log10]
         so predicted X-ray peak intensity directly informs flare alert probability.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclasses.dataclass
class BDHConfig:
    """Configuration for Continuous-Telemetry Baby Dragon Hatchling v2 (BDHv2)."""

    num_features: int = 21                          # Input telemetry feature count F
    d_model: int = 96                               # Latent synaptic embedding dimension D
    n_neurons: int = 1536                           # Total sparse neurons N (384/head for 4 heads)
    n_heads: int = 4                                # Number of Hebbian attention heads
    n_layers: int = 2                               # Number of stacked BDH blocks
    max_seq_len: int = 24                           # Lookback window length T (24 x 5m = 2h)
    dropout: float = 0.20                           # Dropout in stem and BDH blocks
    rope_theta: float = 10000.0                     # Base wavelength for RoPE
    alert_threshold_log10: float = math.log10(750.0)  # Physical threshold in log10 target units


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute RoPE cosine/sine tables of shape (1, 1, seq_len, head_dim)."""
    assert head_dim % 2 == 0, f"head_dim ({head_dim}) must be even for RoPE"
    half = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=dtype) / half))
    positions = torch.arange(0, seq_len, device=device, dtype=dtype)
    angles = torch.outer(positions, inv_freq)
    angles_full = torch.repeat_interleave(angles, repeats=2, dim=-1)
    cos_cache = torch.cos(angles_full).view(1, 1, seq_len, head_dim)
    sin_cache = torch.sin(angles_full).view(1, 1, seq_len, head_dim)
    return cos_cache, sin_cache


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply pairwise 2D rotary position rotation to tensor x of shape (B, nh, T, N_head)."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    x_rot = torch.stack((-x_odd, x_even), dim=-1).reshape_as(x)
    return (x * cos.to(x.dtype)) + (x_rot * sin.to(x.dtype))


class MultiScaleCausalConvStem(nn.Module):
    """
    Strictly-causal multi-scale 1D convolutional input stem.
    Extracts 5-min (k=1), 15-min (k=3), and 30-min (k=6) temporal motifs using
    left-only padding (k - 1, 0) so zero future information leaks into any bin.
    """

    def __init__(self, num_features: int, d_model: int, dropout: float = 0.20):
        super().__init__()
        self.num_features = num_features
        self.d_model = d_model

        c1 = d_model // 3
        c2 = d_model // 3
        c3 = d_model - c1 - c2  # handles any d_model (for D=96: 32, 32, 32)

        self.in_norm = nn.LayerNorm(num_features)
        self.conv1 = nn.Conv1d(num_features, c1, kernel_size=1)
        self.conv3 = nn.Conv1d(num_features, c2, kernel_size=3)  # padded left by 2
        self.conv6 = nn.Conv1d(num_features, c3, kernel_size=6)  # padded left by 5

        self.proj = nn.Sequential(
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.Dropout(dropout),
            nn.LayerNorm(d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) -> norm -> (B, F, T)
        xn = self.in_norm(x).transpose(1, 2)
        b1 = self.conv1(xn)
        b3 = self.conv3(F.pad(xn, (2, 0)))
        b6 = self.conv6(F.pad(xn, (5, 0)))
        cat = torch.cat([b1, b3, b6], dim=1).transpose(1, 2)  # (B, T, D)
        return self.proj(cat)


class BDHBlock(nn.Module):
    """
    Multi-Head Baby Dragon Hatchling (BDH) Sparse Synaptic Layer.

    With D=96, N=1536, n_heads=4 -> 384 sparse neurons per head.
    Each head applies RoPE + causal Hebbian linear attention (Q @ K^T without softmax)
    and co-activation ReLU gating (x_sparse * y_sparse).
    """

    def __init__(self, config: BDHConfig):
        super().__init__()
        assert config.n_neurons % config.n_heads == 0, (
            f"n_neurons ({config.n_neurons}) must be divisible by n_heads ({config.n_heads})"
        )
        self.d_model = config.d_model
        self.n_neurons = config.n_neurons
        self.n_heads = config.n_heads
        self.head_dim = config.n_neurons // config.n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # D -> N sparse expansion (384 neurons per head x 4 heads = 1536)
        self.encoder_x = nn.Linear(config.d_model, config.n_neurons)
        nn.init.normal_(self.encoder_x.weight, std=0.02)
        nn.init.constant_(self.encoder_x.bias, -0.05)

        # Per-head modulation from attended latent state (nh, D, head_dim)
        self.encoder_v = nn.Parameter(
            torch.empty(config.n_heads, config.d_model, self.head_dim).normal_(std=0.02)
        )
        self.encoder_v_bias = nn.Parameter(
            torch.full((1, config.n_heads, 1, self.head_dim), -0.05)
        )

        # N -> D compression back into residual stream
        self.decoder = nn.Linear(config.n_neurons, config.d_model)
        nn.init.normal_(self.decoder.weight, std=0.02)
        nn.init.zeros_(self.decoder.bias)

        self.drop = nn.Dropout(config.dropout)
        self.ln_mid = nn.LayerNorm(config.d_model, elementwise_affine=False)
        self.ln_out = nn.LayerNorm(config.d_model, elementwise_affine=False)

        cos_cache, sin_cache = build_rope_cache(
            seq_len=config.max_seq_len,
            head_dim=self.head_dim,
            theta=config.rope_theta,
        )
        self.register_buffer("cos_cache", cos_cache, persistent=False)
        self.register_buffer("sin_cache", sin_cache, persistent=False)

    def forward(
        self,
        h: torch.Tensor,
        return_internals: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        B, T, _ = h.shape
        nh = self.n_heads
        N_head = self.head_dim

        # 1. Sparse positive neuron expansion: (B, T, D) -> (B, T, N) -> (B, nh, T, N_head)
        x_sparse_flat = F.relu(self.encoder_x(h))
        x_sparse = x_sparse_flat.view(B, T, nh, N_head).transpose(1, 2)

        # 2. Multi-head RoPE across time T
        if T <= self.cos_cache.size(2):
            cos = self.cos_cache[:, :, :T, :]
            sin = self.sin_cache[:, :, :T, :]
        else:
            cos, sin = build_rope_cache(T, N_head, device=h.device, dtype=h.dtype)

        QR = apply_rope(x_sparse, cos, sin)  # (B, nh, T, N_head)
        KR = QR                              # Q = K constraint in Pathway BDH

        # 3. Causal Hebbian linear attention (no softmax; strictly s < t)
        V = h.unsqueeze(1)                   # (B, 1, T, D)
        scores = (QR @ KR.transpose(-2, -1)) * self.scale
        scores = scores.tril(diagonal=-1)    # (B, nh, T, T)
        y_kv = scores @ V                    # (B, nh, T, D)

        # 4. Modulated sparse gating: x_sparse * y_sparse
        y_latent = torch.einsum("bhtd,hdn->bhtn", y_kv, self.encoder_v) + self.encoder_v_bias
        y_sparse = F.relu(y_latent)
        xy_sparse = self.drop(x_sparse * y_sparse)  # (B, nh, T, N_head)

        # Explicit mean ReLU firing activation for L1 sparsity regularization
        layer_sparsity = 0.5 * (x_sparse_flat.mean() + y_sparse.mean())

        # 5. Compress back to D: (B, nh, T, N_head) -> (B, T, N) -> (B, T, D)
        xy_flat = xy_sparse.transpose(1, 2).contiguous().view(B, T, self.n_neurons)
        y_mlp = self.decoder(xy_flat)
        h_out = self.ln_out(h + self.ln_mid(y_mlp))

        if not return_internals:
            return h_out, layer_sparsity

        firing_rate = (x_sparse_flat > 0).float().mean(dim=(1, 2))
        rho = KR.transpose(-2, -1) @ (V * self.scale)  # (B, nh, N_head, D)
        synaptic_norm = torch.linalg.matrix_norm(rho, ord="fro").mean(dim=1)  # (B,)
        last_activity = x_sparse_flat[:, -1, :]        # (B, N)

        internals = {
            "firing_rate": firing_rate,
            "synaptic_norm": synaptic_norm,
            "last_activity": last_activity,
        }
        return h_out, layer_sparsity, internals


class BDHv2(nn.Module):
    """
    BDHv2: Multi-Scale Causal Conv Stem + Multi-Head Sparse Synaptic Core +
    Physics-Coupled Dual Heads (+ Auxiliary Physical Flare Head).
    """

    def __init__(self, config: BDHConfig):
        super().__init__()
        self.config = config
        self.input_stem = MultiScaleCausalConvStem(
            config.num_features, config.d_model, dropout=config.dropout
        )
        self.blocks = nn.ModuleList([BDHBlock(config) for _ in range(config.n_layers)])
        self.ln_final = nn.LayerNorm(config.d_model)

        # Peak head predicts target_log10_peak_60m first from [bdh_last_bin, stem_last_bin]
        self.peak_head = nn.Linear(2 * config.d_model, 1)

        # Alert & Auxiliary Physical Flare heads receive physics-coupled features:
        # [bdh_last_bin, stem_last_bin, pred_log10_peak, pred_log10_peak - alert_threshold_log10]
        self.alert_head = nn.Linear(2 * config.d_model + 2, 1)
        self.aux_phys_head = nn.Linear(2 * config.d_model + 2, 1)

        self.register_buffer(
            "alert_threshold_log10",
            torch.tensor(float(config.alert_threshold_log10), dtype=torch.float32),
        )

    def replace_input_stem(
        self,
        new_num_features: int,
        alert_threshold_log10: float | None = None,
    ) -> None:
        """
        Swap MultiScaleCausalConvStem for a new telemetry modality (e.g. GOES -> SoLEXS)
        while preserving all BDHBlock synaptic core weights and output heads.
        """
        ref_param = next(self.blocks.parameters())
        self.config.num_features = int(new_num_features)
        self.input_stem = MultiScaleCausalConvStem(
            num_features=self.config.num_features,
            d_model=self.config.d_model,
            dropout=self.config.dropout,
        ).to(device=ref_param.device, dtype=ref_param.dtype)

        if alert_threshold_log10 is not None:
            self.config.alert_threshold_log10 = float(alert_threshold_log10)
            self.alert_threshold_log10.fill_(float(alert_threshold_log10))

    def _compute_heads(
        self, stem_last: torch.Tensor, bdh_last: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base_rep = torch.cat([bdh_last, stem_last], dim=-1)  # (B, 2*D)
        pred_log10_peak = self.peak_head(base_rep).squeeze(-1)  # (B,)

        peak_margin = pred_log10_peak - self.alert_threshold_log10
        coupled_rep = torch.cat(
            [bdh_last, stem_last, pred_log10_peak.unsqueeze(-1), peak_margin.unsqueeze(-1)],
            dim=-1,
        )  # (B, 2*D + 2)

        alert_logit = self.alert_head(coupled_rep).squeeze(-1)
        aux_phys_logit = self.aux_phys_head(coupled_rep).squeeze(-1)
        return alert_logit, pred_log10_peak, aux_phys_logit

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input telemetry tensor of shape (Batch, T, F)
        Returns:
            alert_logit:     Tensor(Batch,) -- primary binary flare alert logit
            pred_log10_peak: Tensor(Batch,) -- predicted target_log10_peak_60m
            aux_phys_logit:  Tensor(Batch,) -- auxiliary physical flare logit (>= threshold)
            sparsity_loss:   Scalar Tensor  -- mean ReLU firing activation across BDH layers
        """
        stem_out = self.input_stem(x)  # (B, T, D)
        h = stem_out
        sparsity_terms: list[torch.Tensor] = []

        for block in self.blocks:
            h, sp_loss = block(h, return_internals=False)
            sparsity_terms.append(sp_loss)

        bdh_last = self.ln_final(h[:, -1, :])
        stem_last = stem_out[:, -1, :]
        alert_logit, pred_log10_peak, aux_phys_logit = self._compute_heads(stem_last, bdh_last)
        sparsity_loss = torch.stack(sparsity_terms).mean()
        return alert_logit, pred_log10_peak, aux_phys_logit, sparsity_loss

    def forward_with_internals(self, x: torch.Tensor) -> dict[str, Any]:
        """Forward pass returning predictions + per-layer firing rates & Hebbian norms."""
        stem_out = self.input_stem(x)  # (B, T, D)
        h = stem_out
        firing_rates: list[torch.Tensor] = []
        synaptic_norms: list[torch.Tensor] = []
        sparsity_terms: list[torch.Tensor] = []
        last_sparse_activity = None

        for block in self.blocks:
            h, sp_loss, info = block(h, return_internals=True)
            sparsity_terms.append(sp_loss)
            firing_rates.append(info["firing_rate"])
            synaptic_norms.append(info["synaptic_norm"])
            last_sparse_activity = info["last_activity"]

        bdh_last = self.ln_final(h[:, -1, :])
        stem_last = stem_out[:, -1, :]
        alert_logit, pred_log10_peak, aux_phys_logit = self._compute_heads(stem_last, bdh_last)
        sparsity_loss = torch.stack(sparsity_terms).mean()

        return {
            "alert_logit": alert_logit,
            "peak_pred": pred_log10_peak,
            "aux_phys_logit": aux_phys_logit,
            "sparsity_loss": sparsity_loss,
            "layer_firing_rates": firing_rates,
            "layer_synaptic_norms": synaptic_norms,
            "last_hidden": bdh_last,
            "last_sparse_activity": last_sparse_activity,
        }


# Alias for backward compatibility
BDH = BDHv2
