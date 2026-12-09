"""
solar_bdh.py -- SolarBDH v2: Pathway's Baby Dragon Hatchling (BDH) adapted for
5-minute multi-scale GOES solar flare forecasting (T = 144).

Preserves Pathway's exact BDH core blocks:
  - Neuron-space projection (D -> N per head, total nh * N = mlp_internal_dim_multiplier * D)
  - Positive sparse activations (F.relu)
  - Causal linear attention / Hebbian synaptic state updates (rho) with RoPE (Q = K)
  - Co-activation gating (x_sparse * y_sparse) and shared encoder/decoder projections
  - Non-affine LayerNorm residual updates

Surrounding upgrades:
  - MultiScaleCausalStem: parallel causal 1D convolutions (k=1, 3, 7, 13 -> 5m, 15m, 35m, 65m motifs)
  - AttentivePooling + [h_last, h_max, h_attn] fusion + Residual Gated MLP readout
  - Right-sized capacity: n_layer=3, n_embd=96, n_head=4, mult=24, dropout=0.25
"""

from __future__ import annotations

import dataclasses
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclasses.dataclass
class SolarBDHConfig:
    num_features: int = 21
    n_layer: int = 3
    n_embd: int = 96
    n_head: int = 4
    mlp_internal_dim_multiplier: int = 24
    dropout: float = 0.25
    block_size: int = 144


def get_freqs(n: int, theta: float, dtype: torch.dtype) -> torch.Tensor:
    def quantize(t: torch.Tensor, q: int = 2) -> torch.Tensor:
        return (t / q).floor() * q

    return (
        1.0
        / (theta ** (quantize(torch.arange(0, n, 1, dtype=dtype)) / n))
        / (2 * math.pi)
    )


class MultiScaleCausalStem(nn.Module):
    """Parallel strictly causal 1D convolutions extracting 5m, 15m, 35m, and 65m solar motifs."""

    def __init__(self, num_features: int, n_embd: int):
        super().__init__()
        assert n_embd % 4 == 0, f"n_embd ({n_embd}) must be divisible by 4"
        c_branch = n_embd // 4
        self.conv1 = nn.Conv1d(num_features, c_branch, kernel_size=1)
        self.conv3 = nn.Conv1d(num_features, c_branch, kernel_size=3, padding=2)    # 15-min motif
        self.conv7 = nn.Conv1d(num_features, c_branch, kernel_size=7, padding=6)    # 35-min motif
        self.conv13 = nn.Conv1d(num_features, c_branch, kernel_size=13, padding=12) # 65-min motif
        self.proj = nn.Sequential(
            nn.Linear(n_embd, n_embd),
            nn.LayerNorm(n_embd),
            nn.GELU(),
            nn.Dropout(0.15),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) -> (B, F, T)
        xt = x.transpose(1, 2)
        T = xt.size(-1)
        b1 = self.conv1(xt)
        b3 = self.conv3(xt)[..., :T]
        b7 = self.conv7(xt)[..., :T]
        b13 = self.conv13(xt)[..., :T]
        out = torch.cat([b1, b3, b7, b13], dim=1).transpose(1, 2)
        return self.proj(out)


class AttentivePooling(nn.Module):
    """Learns temporal attention weights across BDH output states to highlight precursor spikes."""

    def __init__(self, n_embd: int):
        super().__init__()
        self.attn_net = nn.Sequential(
            nn.Linear(n_embd, n_embd // 2),
            nn.Tanh(),
            nn.Linear(n_embd // 2, 1),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, T, D)
        weights = torch.softmax(self.attn_net(h), dim=1)  # (B, T, 1)
        return torch.sum(weights * h, dim=1)              # (B, D)


class BDHAttention(nn.Module):
    """
    Pathway BDH causal linear attention with RoPE and Q = K constraint.
    Mathematically identical to causal Hebbian synaptic state accumulation:
        rho_t = sum_{s < t} KR_s^T @ V_s,   y_t = QR_t @ rho_t
    """

    def __init__(self, config: SolarBDHConfig):
        super().__init__()
        self.config = config
        nh = config.n_head
        D = config.n_embd
        N = config.mlp_internal_dim_multiplier * D // nh
        freqs = get_freqs(N, theta=2**16, dtype=torch.float32).view(1, 1, 1, N)
        self.register_buffer("freqs", freqs)

        phases = (
            torch.arange(0, config.block_size, dtype=torch.float32).view(1, 1, -1, 1) * freqs
            % 1
        ) * (2 * math.pi)
        self.register_buffer("cos_cache", torch.cos(phases))
        self.register_buffer("sin_cache", torch.sin(phases))

    @staticmethod
    def phases_cos_sin(phases: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        phases = (phases % 1) * (2 * math.pi)
        return torch.cos(phases), torch.sin(phases)

    @staticmethod
    def rope_from_cache(v: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        v_rot = torch.stack((-v[..., 1::2], v[..., ::2]), dim=-1).view(*v.size())
        return (v * cos).to(v.dtype) + (v_rot * sin).to(v.dtype)

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        assert K is Q
        _, _, T, _ = Q.size()
        if T <= self.cos_cache.size(2):
            cos = self.cos_cache[:, :, :T, :]
            sin = self.sin_cache[:, :, :T, :]
        else:
            r_phases = (
                torch.arange(0, T, device=self.freqs.device, dtype=self.freqs.dtype).view(1, 1, -1, 1)
                * self.freqs
            )
            cos, sin = self.phases_cos_sin(r_phases)

        QR = self.rope_from_cache(Q, cos, sin)
        KR = QR
        scores = (QR @ KR.mT).tril(diagonal=-1)
        return scores @ V


class SolarBDH(nn.Module):
    """SolarBDH v2 with MultiScaleCausalStem, Pathway BDH core, and fused temporal readout."""

    def __init__(self, config: SolarBDHConfig):
        super().__init__()
        self.config = config
        nh = config.n_head
        D = config.n_embd
        N = config.mlp_internal_dim_multiplier * D // nh

        # 1. Multi-Scale Causal Conv1D Stem
        self.stem = MultiScaleCausalStem(config.num_features, D)

        # 2. Untouched Pathway BDH Core Parameters
        self.encoder = nn.Parameter(torch.zeros((nh, D, N)).normal_(std=0.02))
        self.encoder_v = nn.Parameter(torch.zeros((nh, D, N)).normal_(std=0.02))
        self.decoder = nn.Parameter(torch.zeros((nh * N, D)).normal_(std=0.02))

        self.attn = BDHAttention(config)
        self.ln = nn.LayerNorm(D, elementwise_affine=False, bias=False)
        self.drop = nn.Dropout(config.dropout)

        # 3. Temporal Pooling + Residual Gated MLP Readout
        self.attn_pool = AttentivePooling(D)
        self.readout_norm = nn.LayerNorm(3 * D)
        self.readout_val = nn.Linear(3 * D, D)
        self.readout_gate = nn.Linear(3 * D, D)
        self.readout_drop = nn.Dropout(config.dropout)
        self.readout_out_norm = nn.LayerNorm(D)

        # 4. Dual Forecasting Heads
        self.flux_head = nn.Linear(D, 1)
        self.alert_head = nn.Linear(D, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.size()
        nh = self.config.n_head
        D = self.config.n_embd
        N = self.config.mlp_internal_dim_multiplier * D // nh

        h = self.stem(x).unsqueeze(1)  # (B, 1, T, D)

        for _ in range(self.config.n_layer):
            x_latent = h @ self.encoder
            x_sparse = F.relu(x_latent)

            yKV = self.attn(Q=x_sparse, K=x_sparse, V=h)

            y_latent = yKV @ self.encoder_v
            y_sparse = F.relu(y_latent)

            xy_sparse = x_sparse * y_sparse
            xy_sparse = self.drop(xy_sparse)

            yMLP = xy_sparse.transpose(1, 2).reshape(B, 1, T, N * nh) @ self.decoder

            y = self.ln(yMLP)
            h = self.ln(h + y)

        bdh_out = h[:, 0, :, :]  # (B, T, D)
        h_last = bdh_out[:, -1, :]
        h_max = bdh_out.max(dim=1).values
        h_attn = self.attn_pool(bdh_out)

        fused = self.readout_norm(torch.cat([h_last, h_max, h_attn], dim=-1))
        gated = F.gelu(self.readout_val(fused)) * torch.sigmoid(self.readout_gate(fused))
        rep = self.readout_out_norm(h_last + self.readout_drop(gated))

        flux_pred = self.flux_head(rep).squeeze(-1)
        alert_logit = self.alert_head(rep).squeeze(-1)
        return flux_pred, alert_logit
