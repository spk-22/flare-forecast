"""
app_aditya_bdh_demo.py -- Aditya-L1 SolarShield Mission Control (Streamlit Demo).

Interactive 4-tab dark dashboard backed by real saved BDHv2 / TFT / LSTM checkpoints,
real & synthetic SoLEXS 5-min telemetry, GOES-to-SoLEXS calibration, and Aditya-L1
SUIT UV telescope imagery (full-disk + active-region flare ROIs).

Run:
    ./venv312/Scripts/streamlit.exe run app_aditya_bdh_demo.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import torch
from PIL import Image

from model_bdh import BDHConfig, BDHv2
from train_baselines import MatchedLSTM, MatchedTFT
from train_stage1_goes import (
    CHECKPOINTS_DIR,
    LOOKBACK_BINS,
    apply_standardizer,
    build_contiguous_window_indices,
)
from train_stage2_syn_solexs import SOLEXS_ALERT_FLUX, SOLEXS_FEATURE_COLS, SYN_PARQUET
from train_stage3_real_solexs import REAL_CSV, TEST_SEGMENTS

ROOT = Path(__file__).resolve().parent
SUIT_DIR = ROOT.parent / "suit2024"
SUIT_INV_CSV = ROOT / "all_fits_inventory_v2.csv"
SOLAR_FITS_PNG = ROOT / "Solar_FITS.png"
CALIB_JSON = ROOT / "calibration_report.json"
ABLATION_JSON = CHECKPOINTS_DIR / "ablation_results.json"
COMP_JSON = CHECKPOINTS_DIR / "full_model_comparison.json"

st.set_page_config(
    page_title="Aditya-L1 BDHv2 | Solar Flare Mission Control",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #070b14; color: #e2e8f0; }
    section[data-testid="stSidebar"] { background-color: #0d1424; border-right: 1px solid #1e293b; }
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #0f172a 0%, #131f38 100%);
        border: 1px solid #1e3a5f; border-radius: 10px; padding: 10px 14px;
    }
    .alert-banner-red {
        background: rgba(239, 68, 68, 0.16); border: 1px solid #ef4444;
        border-radius: 10px; padding: 12px 16px; color: #fecaca; font-weight: 600;
    }
    .alert-banner-green {
        background: rgba(16, 185, 129, 0.14); border: 1px solid #10b981;
        border-radius: 10px; padding: 12px 16px; color: #a7f3d0; font-weight: 600;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Pure-Python SUIT FITS Image Loader (zero astropy dependency)
# ---------------------------------------------------------------------------

def read_fits_image_pure_python(path: Path, max_dim: int = 512) -> tuple[np.ndarray, dict[str, str]]:
    """Read primary 2D FITS image HDU with BSCALE/BZERO and downsample cleanly for display."""
    with open(path, "rb") as f:
        cards: list[str] = []
        while True:
            blk = f.read(2880)
            if not blk:
                break
            for i in range(0, 2880, 80):
                cards.append(blk[i : i + 80].decode("ascii", errors="replace"))
            if any(c.startswith("END     ") for c in cards[-36:]):
                break
        hdr: dict[str, str] = {}
        for c in cards:
            if "=" in c[:10]:
                hdr[c[:8].strip()] = c[10:].split("/")[0].strip().strip("'")
        bitpix = int(hdr["BITPIX"])
        nx = int(hdr["NAXIS1"])
        ny = int(hdr["NAXIS2"])
        bscale = float(hdr.get("BSCALE", 1.0))
        bzero = float(hdr.get("BZERO", 0.0))
        dtype_map = {8: ">u1", 16: ">i2", 32: ">i4", -32: ">f4", -64: ">f8"}
        raw = f.read((abs(bitpix) // 8) * nx * ny)

    arr = np.frombuffer(raw, dtype=dtype_map[bitpix]).reshape(ny, nx).astype(np.float32) * bscale + bzero
    step = max(1, max(nx, ny) // max_dim)
    if step > 1:
        arr = arr[::step, ::step]
    # Log-asinh solar UV stretch (clips bottom 1% background, enhances bright flare loops)
    lo = float(np.percentile(arr, 1.0))
    hi = float(np.percentile(arr, 99.8))
    norm = np.clip((arr - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    return np.arcsinh(norm * 10.0) / math.asinh(10.0), hdr


@st.cache_data
def load_suit_catalog() -> pd.DataFrame:
    if SUIT_INV_CSV.exists():
        df = pd.read_csv(SUIT_INV_CSV)
        df = df[df["path"].apply(lambda p: Path(p).exists())].reset_index(drop=True)
        return df
    return pd.DataFrame()


@st.cache_data
def load_reports() -> tuple[dict, dict, dict]:
    with open(CALIB_JSON, "r", encoding="utf-8") as f:
        calib = json.load(f)
    with open(ABLATION_JSON, "r", encoding="utf-8") as f:
        ablation = json.load(f)
    with open(COMP_JSON, "r", encoding="utf-8") as f:
        comp = json.load(f)
    return calib, ablation, comp


@st.cache_resource
def load_models_and_episodes():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_b3 = torch.load(CHECKPOINTS_DIR / "bdh_stage3_real_solexs.pt", map_location=device, weights_only=False)
    bdh_m = BDHv2(BDHConfig(**ckpt_b3["config"])).to(device).eval()
    bdh_m.load_state_dict(ckpt_b3["model_state_dict"])

    ckpt_l3 = torch.load(CHECKPOINTS_DIR / "lstm_stage3_real_solexs.pt", map_location=device, weights_only=False)
    lstm_m = MatchedLSTM(len(SOLEXS_FEATURE_COLS), alert_threshold_log10=math.log10(SOLEXS_ALERT_FLUX)).to(device).eval()
    lstm_m.load_state_dict(ckpt_l3["model_state_dict"])

    ckpt_t3 = torch.load(CHECKPOINTS_DIR / "tft_stage3_real_solexs.pt", map_location=device, weights_only=False)
    tft_m = MatchedTFT(len(SOLEXS_FEATURE_COLS), alert_threshold_log10=math.log10(SOLEXS_ALERT_FLUX)).to(device).eval()
    tft_m.load_state_dict(ckpt_t3["model_state_dict"])

    # Episode 1: Real 2025-03-28 M-Class Eruption (from held-out test split)
    real_df = pd.read_csv(REAL_CSV).sort_values("bin_ts").reset_index(drop=True)
    r_end = build_contiguous_window_indices(real_df, LOOKBACK_BINS, stride=1)
    t_pk_m = int(pd.Timestamp("2025-03-28 15:20:00", tz="UTC").timestamp())
    m_mask = (real_df.loc[r_end, "bin_ts"] >= t_pk_m - 3 * 3600) & (real_df.loc[r_end, "bin_ts"] <= t_pk_m + 2.5 * 3600)
    m_end_idx = r_end[m_mask.to_numpy()]

    def _run_episode(df_src: pd.DataFrame, end_idx: np.ndarray):
        sc_b = apply_standardizer(df_src[SOLEXS_FEATURE_COLS].to_numpy(dtype=np.float32), ckpt_b3["scaler_mean"], ckpt_b3["scaler_std"])
        sc_l = apply_standardizer(df_src[SOLEXS_FEATURE_COLS].to_numpy(dtype=np.float32), ckpt_l3["scaler_mean"], ckpt_l3["scaler_std"])
        sc_t = apply_standardizer(df_src[SOLEXS_FEATURE_COLS].to_numpy(dtype=np.float32), ckpt_t3["scaler_mean"], ckpt_t3["scaler_std"])

        xb = torch.stack([torch.from_numpy(sc_b[i - 23 : i + 1]) for i in end_idx]).to(device)
        xl = torch.stack([torch.from_numpy(sc_l[i - 23 : i + 1]) for i in end_idx]).to(device)
        xt = torch.stack([torch.from_numpy(sc_t[i - 23 : i + 1]) for i in end_idx]).to(device)

        with torch.no_grad():
            b_out = bdh_m.forward_with_internals(xb)
            b_prob = torch.sigmoid(b_out["alert_logit"]).cpu().numpy()
            b_peak = (10.0 ** b_out["peak_pred"]).cpu().numpy()
            b_fire = torch.stack(b_out["layer_firing_rates"], dim=0).mean(dim=0).cpu().numpy()
            b_syn = torch.stack(b_out["layer_synaptic_norms"], dim=0).mean(dim=0).cpu().numpy()
            b_act = b_out["last_sparse_activity"].cpu().numpy()

            l_al, _, _, _ = lstm_m(xl)
            l_prob = torch.sigmoid(l_al).cpu().numpy()
            t_al, _, _, _ = tft_m(xt)
            t_prob = torch.sigmoid(t_al).cpu().numpy()

        ep_df = df_src.iloc[end_idx].copy().reset_index(drop=True)
        ep_df["bdh_prob"] = b_prob
        ep_df["bdh_peak"] = b_peak
        ep_df["bdh_firing"] = b_fire
        ep_df["bdh_syn_norm"] = b_syn
        ep_df["lstm_prob"] = l_prob
        ep_df["tft_prob"] = t_prob
        return ep_df, b_act, xb, xl

    ep_m_df, ep_m_act, ep_m_xb, ep_m_xl = _run_episode(real_df, m_end_idx)

    # Episode 2: Peak X-Class Super-Flare from Synthetic SoLEXS archive
    syn_df = pd.read_parquet(SYN_PARQUET).sort_values("bin_ts").reset_index(drop=True)
    x_row = syn_df.loc[syn_df["solexs_max"].idxmax()]
    t_pk_x = int(x_row["bin_ts"])
    s_end = build_contiguous_window_indices(syn_df, LOOKBACK_BINS, stride=1)
    x_mask = (syn_df.loc[s_end, "bin_ts"] >= t_pk_x - 3 * 3600) & (syn_df.loc[s_end, "bin_ts"] <= t_pk_x + 2 * 3600)
    ep_x_df, ep_x_act, ep_x_xb, ep_x_xl = _run_episode(syn_df, s_end[x_mask.to_numpy()])

    return (
        device,
        bdh_m,
        lstm_m,
        float(ckpt_b3["best_threshold"]),
        float(ckpt_l3["best_threshold"]),
        float(ckpt_t3["best_threshold"]),
        {"Real 2025-03-28 M-Flare (8,084 cts/s)": (ep_m_df, ep_m_act, ep_m_xb, ep_m_xl, t_pk_m),
         f"Calibrated X-Flare ({x_row['date_utc']}, {x_row['solexs_max']:,.0f} cts/s)": (ep_x_df, ep_x_act, ep_x_xb, ep_x_xl, t_pk_x)},
    )


# ---------------------------------------------------------------------------
# App Layout
# ---------------------------------------------------------------------------

calib, ablation, comp = load_reports()
device, bdh_m, lstm_m, tau_b, tau_l, tau_t, episodes = load_models_and_episodes()
suit_df = load_suit_catalog()

st.title("☀️ Aditya-L1 SolarShield | BDHv2 Mission Control")
st.caption(
    "3-Stage Cross-Calibrated Solar Flare Forecasting (10y NASA GOES → 2.9y Synthetic SoLEXS → Real Aditya-L1 L1) • "
    "White-Box Sparse Synaptic Core (`O(1)` Spaceborne Memory)"
)

with st.sidebar:
    st.header("🛰️ Mission Telemetry")
    sk = comp["forecasting_skill"]["bdh_stage3_finetuned"]
    pr = comp["deployment_profiler"]
    st.metric("BDHv2 Held-Out Accuracy", f"{100*sk['accuracy']:.2f}%", f"FP={sk['fp']} / 2,377 quiet")
    st.metric("2025-03-28 M-Flare Warning", f"{comp['early_warning_lead_times']['bdh_stage3']['m_flare_lead_min']} min early", "Peak = 8,084 cts/s")
    st.metric("Active Neuron Firing", f"{100*sk['mean_firing_rate']:.1f}%", "~87% exact zeros")
    st.metric("T=2000 Peak Memory", f"{pr['bdhv2']['peak_memory_mb_by_T']['T=2000']:.2f} MB", f"93x smaller than TFT ({pr['tft']['peak_memory_mb_by_T']['T=2000']:.1f} MB)")
    st.divider()
    st.info(f"Running live PyTorch inference on **{device.type.upper()}** using verified `.pt` checkpoints.")

tab1, tab2, tab3, tab4 = st.tabs([
    "🔬 1. GOES-SoLEXS Calibration & SUIT Validator",
    "🚨 2. Live L1 Telemetry Replay",
    "🧠 3. Inside BDHv2's Sparse Brain",
    "📊 4. 3-Stage Benchmark & O(1) Profiler",
])


# --- TAB 1: Cross-Calibration & SUIT Secondary Validator ---
with tab1:
    od = calib["overlap_diagnostics"]
    cp = calib["calibration_params"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("5-Min Mean R² (log10)", f"{od['metrics_5m']['mean']['r2_log10']:.4f}")
    c2.metric("5-Min Flare-Class Acc", f"{100*od['exact_class_accuracy_5m']:.2f}%", f"{od['n_5m_overlap']:,} overlap bins")
    c3.metric("M-Class Overlap Recall", "100% (8/8)", "2025-03-28 real flare")
    c4.metric("Calibrated Timeline", "1,023 UTC Days", "285,515 5-min bins")

    col_a, col_b = st.columns(2)
    with col_a:
        kx = np.array(cp["knot_lx"])
        ky = np.array(cp["knot_ly"])
        lx_g = np.linspace(-6.5, -3.3, 250)
        ly_g = np.interp(lx_g, kx, ky)
        ly_g[lx_g < kx[0]] = ky[0] + cp["lo_slope"] * (lx_g[lx_g < kx[0]] - kx[0])
        ly_g[lx_g > kx[-1]] = ky[-1] + cp["hi_slope"] * (lx_g[lx_g > kx[-1]] - kx[-1])

        fig_cal = go.Figure()
        fig_cal.add_trace(go.Scatter(x=lx_g, y=ly_g, mode="lines", name="Isotonic Transfer Spline", line=dict(color="#38bdf8", width=3)))
        fig_cal.add_trace(go.Scatter(x=kx, y=ky, mode="markers", name="Empirical Quantile Knots", marker=dict(color="#f43f5e", size=9)))
        for lbl, thr in [("B (150)", 150), ("C (750)", 750), ("M (3,500)", 3500), ("X (18,000)", 18000)]:
            fig_cal.add_hline(y=math.log10(thr), line_dash="dot", line_color="#94a3b8", annotation_text=lbl)
        fig_cal.update_layout(
            template="plotly_dark", height=380, title="GOES-16/18 Flux → SoLEXS Counts Transfer Curve",
            xaxis_title="log10(GOES XRSB [W/m²])", yaxis_title="log10(SoLEXS Counts/s)",
            paper_bgcolor="#0b1120", plot_bgcolor="#0b1120",
        )
        st.plotly_chart(fig_cal, use_container_width=True)

    with col_b:
        cm = np.array(od["confusion_matrix_5m"])
        labs = od["flare_class_labels"]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=np.log1p(cm), x=[f"Pred {l}" for l in labs], y=[f"True {l}" for l in labs],
                text=cm, texttemplate="%{text:,}", colorscale="Blues", showscale=False,
            )
        )
        fig_cm.update_layout(
            template="plotly_dark", height=380, title="5-Min Overlap Flare-Class Confusion Matrix (98.62%)",
            yaxis=dict(autorange="reversed"), paper_bgcolor="#0b1120", plot_bgcolor="#0b1120",
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    st.divider()
    st.subheader("🔭 Aditya-L1 Secondary Validator: What SUIT Filmed (200–400 nm UV) vs. SoLEXS (2–22 keV X-Rays)")
    st.caption(
        "While SoLEXS measures sun-as-a-star X-ray photon spectra at 1s cadence, Aditya-L1's **SUIT (Solar Ultraviolet Imaging Telescope)** "
        "films the exact flaring active-region plasma morphology on the solar disk."
    )

    s_col1, s_col2 = st.columns([1.15, 1.0])
    with s_col1:
        if len(suit_df) > 0:
            # Show a curated set of full-disk (2048x2048) and flare ROI (320x320) frames
            full_disks = suit_df[suit_df["ny"] == 2048].head(6)
            rois = suit_df[(suit_df["ny"] == 320) & (suit_df["flr_trig"] == 1)].head(6)
            if len(rois) == 0:
                rois = suit_df[suit_df["ny"] == 320].head(6)
            choices = pd.concat([full_disks, rois], ignore_index=True)
            labels_suit = [
                f"{r['dt']} | {r['filter']} | {int(r['nx'])}x{int(r['ny'])} ({'FLARE ROI' if r['nx']<1000 else 'Full Solar Disk'})"
                for _, r in choices.iterrows()
            ]
            sel_i = st.selectbox("Inspect Real Aditya-L1 SUIT Level-1.0 FITS Frame:", range(len(choices)), format_func=lambda i: labels_suit[i])
            chosen = choices.iloc[sel_i]
            img_arr, hdr = read_fits_image_pure_python(Path(chosen["path"]), max_dim=480)
            fig_suit = go.Figure(data=go.Heatmap(z=img_arr, colorscale="Solar", showscale=False))
            fig_suit.update_layout(
                template="plotly_dark", height=400,
                title=f"SUIT {chosen['filter']} ({chosen['dt']} UTC) • OBS {chosen['obs_id']}",
                xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"),
                paper_bgcolor="#0b1120", plot_bgcolor="#0b1120",
            )
            st.plotly_chart(fig_suit, use_container_width=True)
        else:
            st.info("Place SUIT FITS files in `../suit2024/` to interactively scrub raw FITS frames.")

    with s_col2:
        if SOLAR_FITS_PNG.exists():
            st.image(
                Image.open(SOLAR_FITS_PNG),
                caption="Aditya-L1 SUIT Multi-Filter Solar Disk & Active-Region Flare Morphology (`Solar_FITS.png`)",
                use_container_width=True,
            )


# --- TAB 2: Live L1 Telemetry Replay Simulator ---
with tab2:
    ep_name = st.selectbox("Select Flare Episode to Replay:", list(episodes.keys()))
    ep_df, ep_act, ep_xb, ep_xl, t_pk = episodes[ep_name]

    if "replay_idx" not in st.session_state or st.session_state.get("last_ep") != ep_name:
        # Default cursor right at BDHv2's earliest pre-flare alert!
        alert_hits = np.flatnonzero((ep_df["bdh_prob"].to_numpy() >= tau_b) & (ep_df["bin_ts"].to_numpy() < t_pk))
        st.session_state.replay_idx = int(alert_hits[0]) if len(alert_hits) > 0 else len(ep_df) // 2
        st.session_state.last_ep = ep_name

    c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([3.5, 0.8, 0.8])
    with c_ctrl2:
        if st.button("⏪ -15 min"):
            st.session_state.replay_idx = max(0, st.session_state.replay_idx - 3)
    with c_ctrl3:
        if st.button("⏩ +5 min"):
            st.session_state.replay_idx = min(len(ep_df) - 1, st.session_state.replay_idx + 1)
    with c_ctrl1:
        idx = st.slider("Replay Cursor (5-min telemetry bin):", 0, len(ep_df) - 1, st.session_state.replay_idx)
        st.session_state.replay_idx = idx

    cur = ep_df.iloc[idx]
    rel_min = int((cur["bin_ts"] - t_pk) // 60)
    b_alert = cur["bdh_prob"] >= tau_b

    if b_alert and rel_min < 0:
        st.markdown(
            f"<div class='alert-banner-red'>🚨 BDHv2 FLARE ALERT ACTIVE at {cur['timestamp_utc']} UTC — "
            f"<b>{-rel_min} MINUTES BEFORE PEAK ERUPTION!</b> (Prob={cur['bdh_prob']:.2f} ≥ τ={tau_b:.2f})</div>",
            unsafe_allow_html=True,
        )
    elif b_alert:
        st.markdown(
            f"<div class='alert-banner-red'>⚠️ FLARE IN PROGRESS at {cur['timestamp_utc']} UTC (t={rel_min:+d}m) — "
            f"BDHv2 Prob={cur['bdh_prob']:.2f}</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"<div class='alert-banner-green'>✅ NOMINAL SOLAR BACKGROUND at {cur['timestamp_utc']} UTC (t={rel_min:+d}m) — "
            f"BDHv2 Prob={cur['bdh_prob']:.2f} &lt; τ={tau_b:.2f}</div>",
            unsafe_allow_html=True,
        )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Observed SoLEXS Max", f"{cur['solexs_max']:,.0f} cts/s", f"Class {cur['current_flare_class']}")
    m2.metric("BDHv2 Pred T+60m Peak", f"{cur['bdh_peak']:,.0f} cts/s", f"Actual: {cur['target_max_solexs_60m']:,.0f}")
    m3.metric("BDHv2 Alert Prob", f"{cur['bdh_prob']:.3f}", f"τ = {tau_b:.2f}")
    m4.metric("TFT Alert Prob", f"{cur['tft_prob']:.3f}", f"τ = {tau_t:.2f}")
    m5.metric("LSTM Alert Prob", f"{cur['lstm_prob']:.3f}", f"τ = {tau_l:.2f}")

    # Multi-track Plotly replay chart up to current cursor + faint future reference
    t_rel_all = (ep_df["bin_ts"] - t_pk) / 60.0
    t_rel_past = t_rel_all.iloc[: idx + 1]
    fig_rep = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, subplot_titles=(
        "SoLEXS Soft X-Ray Flux & Predicted Next-60m Peak (log scale)",
        "Pre-Flare Alert Probability: BDHv2 vs. TFT vs. LSTM",
    ))
    fig_rep.add_trace(go.Scatter(x=t_rel_all, y=ep_df["solexs_max"], name="Full Episode Reference", line=dict(color="rgba(148,163,184,0.28)", dash="dot")), row=1, col=1)
    fig_rep.add_trace(go.Scatter(x=t_rel_past, y=ep_df["solexs_max"].iloc[: idx + 1], name="Observed SoLEXS", line=dict(color="#38bdf8", width=2.5)), row=1, col=1)
    fig_rep.add_trace(go.Scatter(x=t_rel_past, y=ep_df["bdh_peak"].iloc[: idx + 1], name="BDHv2 Pred 60m Peak", line=dict(color="#f43f5e", width=2, dash="dash")), row=1, col=1)
    fig_rep.add_hline(y=3500, line_dash="dot", line_color="#a855f7", annotation_text="M-Class (3,500)", row=1, col=1)

    fig_rep.add_trace(go.Scatter(x=t_rel_past, y=ep_df["bdh_prob"].iloc[: idx + 1], name="BDHv2 Prob", line=dict(color="#38bdf8", width=2.8)), row=2, col=1)
    fig_rep.add_trace(go.Scatter(x=t_rel_past, y=ep_df["tft_prob"].iloc[: idx + 1], name="TFT Prob", line=dict(color="#f59e0b", width=1.8, dash="dash")), row=2, col=1)
    fig_rep.add_trace(go.Scatter(x=t_rel_past, y=ep_df["lstm_prob"].iloc[: idx + 1], name="LSTM Prob", line=dict(color="#10b981", width=1.8, dash="dot")), row=2, col=1)
    fig_rep.add_hline(y=tau_b, line_dash="dash", line_color="#ef4444", annotation_text=f"BDHv2 τ={tau_b:.2f}", row=2, col=1)
    fig_rep.add_vline(x=rel_min, line_color="#ffffff", line_width=1.2)

    fig_rep.update_yaxes(type="log", row=1, col=1)
    fig_rep.update_yaxes(range=[0, 1.02], row=2, col=1)
    fig_rep.update_xaxes(title_text="Minutes Relative to Flare Peak (0 = Peak)", row=2, col=1)
    fig_rep.update_layout(template="plotly_dark", height=520, paper_bgcolor="#0b1120", plot_bgcolor="#0b1120", legend=dict(orientation="h", y=1.06))
    st.plotly_chart(fig_rep, use_container_width=True)


# --- TAB 3: Inside BDHv2's Sparse Brain ---
with tab3:
    idx = st.session_state.get("replay_idx", 0)
    cur = ep_df.iloc[idx]
    st.subheader(f"🧠 White-Box Synaptic Inspection at {cur['timestamp_utc']} UTC (t={(cur['bin_ts']-t_pk)//60:+d}m)")

    with torch.no_grad():
        xb_1 = ep_xb[idx : idx + 1]
        xl_1 = ep_xl[idx : idx + 1]
        h_b = bdh_m.input_stem(xb_1)
        for li, blk in enumerate(bdh_m.blocks):
            if li == len(bdh_m.blocks) - 1:
                bdh_sp_24 = torch.relu(blk.encoder_x(h_b))[0].cpu().numpy()  # (24, 1536)
            h_b, _ = blk(h_b)
        lstm_seq, _ = lstm_m.lstm(lstm_m.input_stem(xl_1))
        lstm_h_24 = lstm_seq[0].cpu().numpy()  # (24, 250)

    k1, k2, k3 = st.columns(3)
    k1.metric("BDHv2 Exact Zero Neurons", f"{100*(bdh_sp_24 == 0).mean():.1f}%", f"{100*cur['bdh_firing']:.1f}% active firing")
    k2.metric("Hebbian Synaptic Norm ||ρ||", f"{cur['bdh_syn_norm']:.2f}", "O(1) 1.125 MB memory matrix")
    k3.metric("LSTM Near-Zero Channels", f"{100*(np.abs(lstm_h_24) < 1e-3).mean():.1f}%", "Dense entangled superposition")

    b_col1, b_col2 = st.columns(2)
    with b_col1:
        top_n = np.argsort(bdh_sp_24.max(axis=0))[-100:][::-1]
        fig_sp = go.Figure(data=go.Heatmap(z=bdh_sp_24[:, top_n].T, colorscale="Inferno"))
        fig_sp.update_layout(
            template="plotly_dark", height=360,
            title=f"BDHv2 Sparse Neurons (Top-100 of 1,536 • {100*(bdh_sp_24==0).mean():.1f}% exact zeros)",
            xaxis_title="2h Lookback Bin (t-23 .. t)", yaxis_title="Neuron Index",
            paper_bgcolor="#0b1120", plot_bgcolor="#0b1120",
        )
        st.plotly_chart(fig_sp, use_container_width=True)

    with b_col2:
        fig_dn = go.Figure(data=go.Heatmap(z=lstm_h_24[:, :100].T, colorscale="RdBu"))
        fig_dn.update_layout(
            template="plotly_dark", height=360,
            title="MatchedLSTM Dense Hidden State (Opaque Superposition)",
            xaxis_title="2h Lookback Bin (t-23 .. t)", yaxis_title="Hidden Channel",
            paper_bgcolor="#0b1120", plot_bgcolor="#0b1120",
        )
        st.plotly_chart(fig_dn, use_container_width=True)

    # Top-3 Pre-Flare Specialist Neuron traces across the entire selected episode
    pre_m = (ep_df["bin_ts"].to_numpy() >= t_pk - 3600) & (ep_df["bin_ts"].to_numpy() <= t_pk)
    quiet_m = ep_df["bin_ts"].to_numpy() < t_pk - 5400
    if pre_m.any() and quiet_m.any():
        top3 = np.argsort(ep_act[pre_m].mean(axis=0) - ep_act[quiet_m].mean(axis=0))[-3:][::-1]
    else:
        top3 = np.argsort(ep_act.max(axis=0))[-3:][::-1]

    t_mins_ep = (ep_df["bin_ts"] - t_pk) / 60.0
    fig_spec = make_subplots(specs=[[{"secondary_y": True}]])
    for nid in top3:
        fig_spec.add_trace(go.Scatter(x=t_mins_ep, y=ep_act[:, nid], mode="lines", name=f"Specialist Neuron #{nid}"), secondary_y=False)
    fig_spec.add_trace(go.Scatter(x=t_mins_ep, y=ep_df["zscore_2h"], mode="lines", name="2h Flux Z-Score", line=dict(color="#e2e8f0", dash="dash")), secondary_y=True)
    fig_spec.add_vline(x=0, line_color="#ef4444", line_dash="dot")
    fig_spec.update_layout(
        template="plotly_dark", height=320,
        title="Monosemantic Pre-Flare Specialist Neurons vs. 2-Hour Z-Score",
        xaxis_title="Minutes Relative to Peak", yaxis_title="ReLU Firing Activation",
        paper_bgcolor="#0b1120", plot_bgcolor="#0b1120",
    )
    st.plotly_chart(fig_spec, use_container_width=True)


# --- TAB 4: 3-Stage Ablation & Satellite Deployment Profiler ---
with tab4:
    sk_all = comp["forecasting_skill"]
    lt_all = comp["early_warning_lead_times"]
    pf_all = comp["deployment_profiler"]

    rows = []
    for k, label, lt_key in [
        ("bdh_stage2_zeroshot", "BDHv2 (Stage 2 Syn-SoLEXS)", "bdh_stage2"),
        ("bdh_stage3_finetuned", "BDHv2 (Stage 3 Real-Tuned)", "bdh_stage3"),
        ("tft_stage3_finetuned", "TFT (Stage 3 Real-Tuned)", "tft_stage3"),
        ("lstm_stage3_finetuned", "LSTM (Stage 3 Real-Tuned)", "lstm_stage3"),
    ]:
        m = sk_all[k]
        linfo = lt_all[lt_key]
        rows.append({
            "Model": label,
            "τ": round(m["threshold"], 2),
            "Acc %": round(100 * m["accuracy"], 2),
            "Prec %": round(100 * m["precision"], 2),
            "Rec %": round(100 * m["recall"], 2),
            "ROC-AUC": round(m["roc_auc"], 4),
            "PR-AUC": round(m["pr_auc"], 4),
            "TSS": round(m["tss"], 4),
            "HSS": round(m["hss"], 4),
            "PeakRMSE": round(m["peak_rmse"], 4),
            "False Alarms (FP)": m["fp"],
            "M-Flare Lead": f"{linfo['m_flare_lead_min']}m",
            "C-Flares (Mean Lead)": f"{linfo['c_flares_detected']}/14 ({linfo['c_flare_mean_lead_min']:.1f}m)",
        })
    st.subheader("🏆 Held-Out 10-Day Real SoLEXS Benchmark (2,706 Windows)")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    p1, p2 = st.columns(2)
    with p1:
        Ts = [24, 288, 1000, 2000]
        fig_mem = go.Figure()
        for key, lbl, col in [("bdhv2", "BDHv2 (Ours, O(1))", "#38bdf8"), ("lstm", "LSTM (O(1))", "#10b981"), ("tft", "TFT (O(T²))", "#ef4444")]:
            ys = [pf_all[key]["peak_memory_mb_by_T"][f"T={t}"] for t in Ts]
            fig_mem.add_trace(go.Scatter(x=Ts, y=ys, mode="lines+markers", name=f"{lbl}: {ys[-1]:.2f} MB @ T=2000", line=dict(color=col, width=3)))
        fig_mem.update_yaxes(type="log")
        fig_mem.update_layout(
            template="plotly_dark", height=370,
            title="Satellite Streaming Memory Scaling (T=24 → 2,000 bins)",
            xaxis_title="Continuous Stream Length T (5m bins)", yaxis_title="Peak Memory (MB, log scale)",
            paper_bgcolor="#0b1120", plot_bgcolor="#0b1120",
        )
        st.plotly_chart(fig_mem, use_container_width=True)

    with p2:
        names = [pf_all[k]["model"] for k in ("bdhv2", "lstm", "tft")]
        cpus = [pf_all[k]["cpu_ms_per_bin"] for k in ("bdhv2", "lstm", "tft")]
        cudas = [pf_all[k]["cuda_ms_per_bin"] or 0.0 for k in ("bdhv2", "lstm", "tft")]
        fig_lat = go.Figure()
        fig_lat.add_trace(go.Bar(x=names, y=cpus, name="CPU (ms/bin)", marker_color="#38bdf8"))
        fig_lat.add_trace(go.Bar(x=names, y=cudas, name="CUDA GPU (ms/bin)", marker_color="#f59e0b"))
        fig_lat.update_layout(
            template="plotly_dark", height=370, barmode="group",
            title="Single-Step Inference Latency (ms per 5-min telemetry bin)",
            yaxis_title="Latency (ms/bin)", paper_bgcolor="#0b1120", plot_bgcolor="#0b1120",
        )
        st.plotly_chart(fig_lat, use_container_width=True)
