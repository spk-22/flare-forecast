"""
generate_methodology_diagrams.py -- Generate two 300-DPI IEEE Access Methodology Figures:
1. ieee_paper_artifacts/fig2_pipeline_flowchart.png
2. ieee_paper_artifacts/fig3_bdh_architecture_diagram.png
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "ieee_paper_artifacts"


def make_pipeline_flowchart() -> None:
    """Fig. 2: Clean single-column top-to-bottom pipeline flowchart (Steps 1-7)."""
    steps = [
        (
            "Step 1: Raw Telemetry Ingestion",
            "Aditya-L1 SoLEXS 1s Counts (35d) + NOAA GOES-16/18 XRSF (2017–2026)",
            "#EBF3FA",
            "#1B4F72",
        ),
        (
            "Step 2: Radiometric Cross-Calibration & Noise Modeling",
            "12-Knot Isotonic Spline + Gamma-Poisson Fano Noise → 1,023d Synthetic SoLEXS",
            "#EEF7F2",
            "#145A32",
        ),
        (
            "Step 3: Contiguous 5-Minute Binning & Gap Protection",
            "300s Bins (≥30 samples/bin) with Strict segment_id Isolation",
            "#FEF6E7",
            "#7E5109",
        ),
        (
            "Step 4: Causal Rolling Feature Extraction",
            "21 Causal Features: Bin Stats, 2h Background Ratios, Z-Score & OLS Slopes",
            "#FEF6E7",
            "#7E5109",
        ),
        (
            "Step 5: Sliding 24-Bin Sequence Construction",
            "2-Hour Lookback [t−23 .. t] → Strictly Forward 60-Min Target [t+1 .. t+12]",
            "#F4ECF7",
            "#512E5F",
        ),
        (
            "Step 6: Three-Stage Transfer Curriculum",
            "Stage 1 (10y GOES) → Stage 2 (2.9y Syn-SoLEXS) → Stage 3 (25d Real SoLEXS)",
            "#FDEDEC",
            "#78281F",
        ),
        (
            "Step 7: Dual-Head 60-Minute Forecast Output",
            "Head 1: Flare Alert Probability P(t+60m)  |  Head 2: Peak Log10 Flux",
            "#E8F6F3",
            "#0E6251",
        ),
    ]

    fig, ax = plt.subplots(figsize=(7.2, 8.6), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14.4)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    box_w = 8.8
    box_h = 1.32
    x_left = (10.0 - box_w) / 2.0
    y_top = 13.85
    gap = 0.56

    for idx, (title, sub, fc, ec) in enumerate(steps):
        y = y_top - idx * (box_h + gap) - box_h
        rect = patches.FancyBboxPatch(
            (x_left, y),
            box_w,
            box_h,
            boxstyle="round,pad=0.06,rounding_size=0.18",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.8,
        )
        ax.add_patch(rect)
        ax.text(
            5.0,
            y + box_h * 0.65,
            title,
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color=ec,
            fontfamily="DejaVu Sans",
        )
        ax.text(
            5.0,
            y + box_h * 0.27,
            sub,
            ha="center",
            va="center",
            fontsize=8.6,
            color="#1F2937",
            fontfamily="DejaVu Sans",
        )

        if idx < len(steps) - 1:
            y_arrow_start = y - 0.04
            y_arrow_end = y - gap + 0.06
            ax.annotate(
                "",
                xy=(5.0, y_arrow_end),
                xytext=(5.0, y_arrow_start),
                arrowprops=dict(
                    arrowstyle="-|>,head_width=0.3,head_length=0.45",
                    lw=1.8,
                    color="#374151",
                ),
            )

    plt.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "fig2_pipeline_flowchart.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_bdh_architecture_diagram() -> None:
    """Fig. 3: BDHv2 Neural Architecture & Sparse Synaptic Connection Diagram."""
    fig, ax = plt.subplots(figsize=(12.2, 8.8), dpi=300)
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 11.6)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    def draw_box(
        x, y, w, h, title, subtitle="", fc="#F8FAFC", ec="#1E293B", title_col=None, lw=1.7, fs_t=9.8, fs_s=8.2
    ):
        box = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.05,rounding_size=0.16",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
        )
        ax.add_patch(box)
        if subtitle:
            ax.text(
                x + w / 2,
                y + h * 0.66,
                title,
                ha="center",
                va="center",
                fontsize=fs_t,
                fontweight="bold",
                color=title_col or ec,
            )
            ax.text(
                x + w / 2,
                y + h * 0.28,
                subtitle,
                ha="center",
                va="center",
                fontsize=fs_s,
                color="#1F2937",
            )
        else:
            ax.text(
                x + w / 2,
                y + h / 2,
                title,
                ha="center",
                va="center",
                fontsize=fs_t,
                fontweight="bold",
                color=title_col or ec,
            )

    def arrow(x1, y1, x2, y2, col="#334155", lw=1.7, ls="-", rad=0.0):
        conn = f"arc3,rad={rad}" if rad != 0.0 else "arc3,rad=0"
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>,head_width=0.26,head_length=0.40",
                lw=lw,
                color=col,
                linestyle=ls,
                connectionstyle=conn,
            ),
        )

    # Center x of main trunk shifted left slightly (x = 5.6) to leave generous room on the right for the wider Residual Skip path
    cx_main = 5.6

    # 1. Input Tensor (top)
    draw_box(
        cx_main - 3.3,
        10.45,
        6.6,
        0.85,
        "Input Telemetry Sequence:  X ∈ ℝ^(B × 24 × 21)",
        "24 Causal 5-Min Bins (2h Lookback) × 21 Physics-Engineered Features",
        fc="#EFF6FF",
        ec="#1D4ED8",
    )

    # 2. Adaptation 1: Multi-Scale Causal Conv Stem
    stem_x, stem_y, stem_w, stem_h = cx_main - 4.8, 8.65, 9.6, 1.25
    draw_box(
        stem_x,
        stem_y,
        stem_w,
        stem_h,
        "Adaptation 1: Multi-Scale Causal Conv Stem",
        "Parallel Left-Padded Conv1d (k = 1 [5m], k = 3 [15m], k = 6 [30m]) → Concat → GELU → Linear → LayerNorm → D = 96",
        fc="#ECFDF5",
        ec="#047857",
    )
    arrow(cx_main, 10.45, cx_main, stem_y + stem_h + 0.04)

    # 3. Core BDH Brain Container
    core_x, core_y, core_w, core_h = cx_main - 4.6, 2.75, 9.2, 5.35
    core_bg = patches.FancyBboxPatch(
        (core_x, core_y),
        core_w,
        core_h,
        boxstyle="round,pad=0.08,rounding_size=0.22",
        facecolor="#FFFBEB",
        edgecolor="#B45309",
        linewidth=2.0,
        linestyle="--",
    )
    ax.add_patch(core_bg)
    ax.text(
        cx_main,
        core_y + core_h - 0.24,
        "Core BDHv2 Sparse Synaptic Brain  (2 Layers × 4 Synaptic Heads)",
        ha="center",
        va="center",
        fontsize=10.3,
        fontweight="bold",
        color="#92400E",
    )
    arrow(cx_main, stem_y - 0.04, cx_main, core_y + core_h + 0.06)

    # D=96 entry inside core
    draw_box(cx_main - 2.0, 7.02, 4.0, 0.56, "Latent Stream:  h ∈ ℝ^(B × 24 × 96)", fc="#FEF3C7", ec="#B45309", fs_t=8.8)

    # Legend for neurons
    ax.scatter([core_x + 0.35], [6.76], s=32, color="#EA580C", edgecolors="#9A3412", zorder=5)
    ax.text(
        core_x + 0.52,
        6.76,
        "Active Specialist Neuron (>0, ~12%)",
        va="center",
        fontsize=7.6,
        color="#9A3412",
        fontweight="bold",
    )
    ax.scatter([core_x + 4.35], [6.76], s=32, color="#E5E7EB", edgecolors="#9CA3AF", zorder=5)
    ax.text(core_x + 4.52, 6.76, "Silent Neuron (=0, ~88% Sparse)", va="center", fontsize=7.6, color="#4B5563")

    # N=1536 Sparse ReLU Neuron Grid
    grid_x, grid_y, grid_w, grid_h = core_x + 0.35, 5.45, core_w - 0.70, 1.12
    grid_box = patches.FancyBboxPatch(
        (grid_x, grid_y),
        grid_w,
        grid_h,
        boxstyle="round,pad=0.03,rounding_size=0.10",
        facecolor="#FFFFFF",
        edgecolor="#D97706",
        linewidth=1.4,
    )
    ax.add_patch(grid_box)
    ax.text(
        cx_main,
        grid_y + grid_h - 0.17,
        "Sparse Positive Expansion:  x_sparse = ReLU(W_x h) ∈ ℝ^(4 × 24 × 384)   [N = 1,536 Total Neurons]",
        ha="center",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color="#92400E",
    )

    # Draw 4 head blocks of tiny neuron circles
    rng = np.random.default_rng(7)
    for head in range(4):
        hx0 = grid_x + 0.25 + head * 2.10
        ax.text(hx0 + 0.85, grid_y + 0.10, f"Head {head + 1} (384)", ha="center", va="center", fontsize=7.4, color="#6B7280")
        for r in range(3):
            for c in range(12):
                nx = hx0 + 0.08 + c * 0.145
                ny = grid_y + 0.27 + r * 0.20
                active = rng.random() < 0.13
                circ = patches.Circle(
                    (nx, ny),
                    radius=0.048,
                    facecolor="#EA580C" if active else "#E5E7EB",
                    edgecolor="#9A3412" if active else "#9CA3AF",
                    linewidth=0.6 if active else 0.4,
                )
                ax.add_patch(circ)
                if active:
                    ax.plot([nx, cx_main - 1.8 + head * 1.15], [ny - 0.05, 4.92], color="#F97316", alpha=0.38, lw=0.75)

    # Hebbian Synaptic State & Gating Box
    draw_box(
        core_x + 0.55,
        4.02,
        core_w - 1.10,
        0.90,
        "RoPE + Causal Hebbian Synaptic Memory (σ_t) & Gating",
        "σ_t = σ_(t−1) + k_t v_tᵀ  [O(1) State]   →   y_sparse = ReLU(W_y h) ⊙ (q_t σ_t)",
        fc="#FFEDD5",
        ec="#C2410C",
        fs_t=8.9,
        fs_s=8.0,
    )
    arrow(cx_main, grid_y - 0.02, cx_main, 4.96, col="#C2410C")

    # Decoder / Compression Box
    dec_w = 8.4
    draw_box(
        cx_main - dec_w / 2,
        2.95,
        dec_w,
        0.72,
        "Decoder Compression & Residual LayerNorm:  h_out = LayerNorm(h + W_dec y_sparse) ∈ ℝ^(B × 24 × 96)",
        fc="#FEF3C7",
        ec="#B45309",
        fs_t=8.3,
    )
    arrow(cx_main, 4.02, cx_main, 3.71, col="#B45309")

    # 4. Wide Residual Skip Box on the Right
    res_x, res_y, res_w, res_h = 10.55, 4.65, 3.25, 1.55
    draw_box(
        res_x,
        res_y,
        res_w,
        res_h,
        "Instantaneous Skip Path\n(Current Bin t = 24)",
        "h_stem[:, −1, :] ∈ ℝ^(B × 96)\nAnchors baseline flux & slope",
        fc="#F0FDF4",
        ec="#15803D",
        fs_t=8.8,
        fs_s=7.8,
    )
    # Arrow from right side of Adaptation 1 stem down to Residual Skip box
    arrow(stem_x + stem_w - 0.35, stem_y - 0.04, res_x + res_w / 2, res_y + res_h + 0.05, col="#15803D", lw=1.7, ls="--", rad=-0.12)

    # 5. Concatenation / Fusion Bar above Dual Heads
    fuse_x, fuse_y, fuse_w, fuse_h = cx_main - 3.6, 1.65, 8.8, 0.62
    draw_box(
        fuse_x,
        fuse_y,
        fuse_w,
        fuse_h,
        "Last-Bin Sequence Readout + Skip Concatenation:   z = [ h_out[:, −1, :]  ||  h_stem[:, −1, :] ] ∈ ℝ^(B × 192)",
        fc="#F1F5F9",
        ec="#334155",
        fs_t=8.4,
    )
    # Arrow from Core BDH bottom to Fusion Bar
    arrow(cx_main, core_y - 0.06, cx_main, fuse_y + fuse_h + 0.04, col="#1E293B")
    # Arrow from Residual Skip box down to right side of Fusion Bar
    arrow(res_x + res_w / 2, res_y - 0.04, fuse_x + fuse_w - 0.95, fuse_y + fuse_h + 0.04, col="#15803D", lw=1.7, ls="--", rad=-0.10)

    # 6. Adaptation 3: Physics-Coupled Dual Output Heads (bottom)
    peak_x, peak_y, peak_w, peak_h = 1.35, 0.25, 4.4, 0.95
    alert_x, alert_y, alert_w, alert_h = 7.45, 0.25, 5.1, 0.95
    draw_box(
        peak_x,
        peak_y,
        peak_w,
        peak_h,
        "Head 2: Peak Intensity Regression",
        "ŷ_peak = Linear(z) → log10(Peak_60m)",
        fc="#EEF2FF",
        ec="#4338CA",
        fs_t=9.0,
        fs_s=8.0,
    )
    draw_box(
        alert_x,
        alert_y,
        alert_w,
        alert_h,
        "Adaptation 3: Physics-Coupled Alert Head",
        "P(Alert_60m) = σ(Linear([ z || ŷ_peak || ŷ_peak − log10(750) ]))",
        fc="#FEF2F2",
        ec="#B91C1C",
        fs_t=9.0,
        fs_s=7.8,
    )
    # Arrows from Fusion Bar to Peak Head and Alert Head
    arrow(peak_x + peak_w / 2, fuse_y - 0.04, peak_x + peak_w / 2, peak_y + peak_h + 0.04, col="#4338CA")
    arrow(alert_x + alert_w / 2, fuse_y - 0.04, alert_x + alert_w / 2, alert_y + alert_h + 0.04, col="#B91C1C")
    # Coupling arrow from Peak Head into Alert Head
    arrow(peak_x + peak_w + 0.04, peak_y + peak_h / 2, alert_x - 0.04, alert_y + alert_h / 2, col="#6D28D9", lw=1.8)
    ax.text(
        (peak_x + peak_w + alert_x) / 2,
        peak_y + peak_h / 2 + 0.18,
        "ŷ_peak coupling",
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color="#6D28D9",
    )

    plt.tight_layout(pad=0.3)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig3_bdh_architecture_diagram.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_pipeline_flowchart()
    make_bdh_architecture_diagram()
    print("Saved 300-DPI methodology diagrams to:", OUT_DIR)