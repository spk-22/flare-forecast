from __future__ import annotations

import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_bdh import BDHConfig, BDHv2, apply_rope
from train_baselines import MatchedLSTM, MatchedTFT
from train_stage2_syn_solexs import SOLEXS_ALERT_FLUX, SOLEXS_FEATURE_COLS

CSV_PATH = ROOT / "solexs_60m_dualhead.csv"
CHECKPOINTS = ROOT / "checkpoints"
COMPARISON = CHECKPOINTS / "full_model_comparison.json"
FALLBACK_IMAGE = ROOT / "Solar_FITS.png"
LOOKBACK = 24
TAU = 0.45
CLASS_LIMITS = [(18000, "X"), (3500, "M"), (750, "C"), (150, "B"), (10, "A")]
COLORS = {"BDHv2": "#55d6be", "TFT": "#ffbd69", "LSTM": "#a78bfa"}

st.set_page_config(page_title="Aditya-L1 | Flare Early Warning", page_icon="☀️", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
.stApp {background:#070b12;color:#e8edf4;font-family:Manrope,sans-serif}
section[data-testid="stSidebar"] {background:#0b111b;border-right:1px solid #1b2735}
[data-testid="stMetric"] {background:linear-gradient(145deg,#101a25,#0d141e);border:1px solid #263746;border-radius:14px;padding:14px}
[data-testid="stMetricLabel"] {color:#91a4b7}
[data-testid="stMetricValue"] {font-size:clamp(0.88rem,1.3vw,1.3rem)!important;line-height:1.2;white-space:normal;overflow-wrap:anywhere}
[data-testid="stMetricDelta"] {font-size:clamp(.68rem,.85vw,.82rem);white-space:normal;line-height:1.25}
[data-testid="stMetricLabel"] {font-size:clamp(.68rem,.85vw,.82rem);line-height:1.2}
.stHorizontalBlock [data-testid="stMetric"] {min-height:116px}
.eyebrow {font:500 11px 'DM Mono',monospace;letter-spacing:2px;color:#55d6be;text-transform:uppercase}
.hero {padding:22px 24px;border:1px solid #203644;border-radius:18px;background:radial-gradient(ellipse at 85% 15%,#113436 0%,#0d1720 43%,#0b111a 100%);margin:8px 0 18px}
.hero h1 {font-size:30px;margin:5px 0;color:#f3f7fb}.hero p {color:#a6b6c5;margin:0}
.alert {padding:14px 18px;border-radius:12px;font-weight:700;margin:10px 0 18px}
.alert-hot {background:#3a2118;border:1px solid #f28f48;color:#ffd0a3}.alert-warn {background:#32191e;border:1px solid #ff647c;color:#ffc4cd}.alert-calm {background:#102b26;border:1px solid #3ac9a4;color:#a8f3dc}
.card {background:#0e1620;border:1px solid #20303e;border-radius:14px;padding:16px 18px;height:100%}
div[data-testid="stTabs"] button {font-weight:700}
</style>
""" , unsafe_allow_html=True)


@st.cache_data(show_spinner="Reading real SoLEXS telemetry…")
def load_data() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    df["bin_ts"] = pd.to_numeric(df["bin_ts"], errors="coerce")
    df = df.dropna(subset=["bin_ts"]).sort_values("bin_ts").reset_index(drop=True)
    df["date_utc"] = pd.to_datetime(df["bin_ts"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
    return df


@st.cache_data
def load_comparison() -> dict:
    return json.loads(COMPARISON.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Loading trained BDHv2, TFT and LSTM checkpoints…")
def load_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b = torch.load(CHECKPOINTS / "bdh_stage3_real_solexs.pt", map_location=device, weights_only=False)
    l = torch.load(CHECKPOINTS / "lstm_stage3_real_solexs.pt", map_location=device, weights_only=False)
    t = torch.load(CHECKPOINTS / "tft_stage3_real_solexs.pt", map_location=device, weights_only=False)
    if b["feature_cols"] != SOLEXS_FEATURE_COLS:
        raise ValueError("BDHv2 checkpoint feature order does not match train_stage2_syn_solexs.py")
    bdh = BDHv2(BDHConfig(**b["config"])).to(device).eval()
    bdh.load_state_dict(b["model_state_dict"])
    lstm = MatchedLSTM(len(SOLEXS_FEATURE_COLS), alert_threshold_log10=math.log10(SOLEXS_ALERT_FLUX)).to(device).eval()
    lstm.load_state_dict(l["model_state_dict"])
    tft = MatchedTFT(len(SOLEXS_FEATURE_COLS), alert_threshold_log10=math.log10(SOLEXS_ALERT_FLUX)).to(device).eval()
    tft.load_state_dict(t["model_state_dict"])
    return device, {"BDHv2": bdh, "TFT": tft, "LSTM": lstm}, {"BDHv2": b, "TFT": t, "LSTM": l}


def class_for(value: float) -> str:
    for limit, name in CLASS_LIMITS:
        if value >= limit:
            return name
    return "<A"


def contiguous_windows(day: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x = day[SOLEXS_FEATURE_COLS].to_numpy(dtype=np.float32)
    ts = day["bin_ts"].to_numpy(dtype=np.int64)
    ends = [i for i in range(LOOKBACK - 1, len(day)) if np.all(np.diff(ts[i-LOOKBACK+1:i+1]) == 300)]
    return np.asarray(ends, dtype=np.int64), x


@st.cache_data(show_spinner="Running trained checkpoint inference for this UTC date…")
def infer_day(day: pd.DataFrame, _models: dict, _ckpts: dict, _device: torch.device):
    ends, raw = contiguous_windows(day)
    if not len(ends):
        return pd.DataFrame(), None
    raw_x = np.stack([raw[i-LOOKBACK+1:i+1] for i in ends])
    tensor_by_model = {}
    for name in ("BDHv2", "TFT", "LSTM"):
        ck = _ckpts[name]
        scaled = (raw_x - np.asarray(ck["scaler_mean"], dtype=np.float32)) / np.maximum(np.asarray(ck["scaler_std"], dtype=np.float32), 1e-8)
        tensor_by_model[name] = torch.from_numpy(scaled).to(_device)
    outputs = {"timestamp_utc": pd.to_datetime(day.iloc[ends]["bin_ts"].to_numpy(), unit="s", utc=True),
               "bin_ts": day.iloc[ends]["bin_ts"].to_numpy(),
               "solexs_max": day.iloc[ends]["solexs_max"].to_numpy(),
               "target_max_solexs_60m": day.iloc[ends]["target_max_solexs_60m"].to_numpy()}
    internals = None
    with torch.inference_mode():
        # Chunking keeps the demo responsive on CPU and limits peak memory.
        for start in range(0, len(ends), 256):
            sl = slice(start, start + 256)
            bout = _models["BDHv2"].forward_with_internals(tensor_by_model["BDHv2"][sl])
            outputs.setdefault("BDHv2_prob", []).extend(torch.sigmoid(bout["alert_logit"]).cpu().numpy())
            safe_log_peak = torch.nan_to_num(bout["peak_pred"], nan=0.0, posinf=6.0, neginf=0.0).clamp(0.0, 6.0)
            peak_counts = torch.pow(10.0, safe_log_peak).clamp(1.0, 1_000_000.0)
            outputs.setdefault("BDHv2_peak", []).extend(peak_counts.cpu().numpy())
            outputs.setdefault("BDHv2_firing", []).extend(torch.stack(bout["layer_firing_rates"]).mean(0).cpu().numpy())
            for name in ("TFT", "LSTM"):
                logit, _, _, _ = _models[name](tensor_by_model[name][sl])
                outputs.setdefault(name + "_prob", []).extend(torch.sigmoid(logit).cpu().numpy())
        # Selected-day hidden activity for the sandbox is recalculated from the actual last window.
    return pd.DataFrame(outputs), ends


@st.cache_resource
def suit_search_executor() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="suit-archive-search")


def dark_fig(fig, height=380, margin_top=55):
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0b1119", plot_bgcolor="#0b1119", height=height,
                      margin=dict(l=16, r=16, t=margin_top, b=28), font=dict(color="#d9e3ec", family="Manrope"),
                      legend=dict(orientation="h", y=1.12))
    fig.update_xaxes(gridcolor="#1d2a36", zerolinecolor="#263746")
    fig.update_yaxes(gridcolor="#1d2a36", zerolinecolor="#263746")
    return fig


def trace_bdh_window(model: BDHv2, x: torch.Tensor) -> dict:
    """Capture real intermediate tensors by executing the loaded BDHv2 modules."""
    stem = model.input_stem
    normalized = stem.in_norm(x).transpose(1, 2)
    branches = [
        stem.conv1(normalized),
        stem.conv3(F.pad(normalized, (2, 0))),
        stem.conv6(F.pad(normalized, (5, 0))),
    ]
    stem_out = stem(x)
    h = stem_out
    layer_rho = []
    last_sparse = None
    last_head_activity = None
    for block in model.blocks:
        h_in = h
        sparse_flat = F.relu(block.encoder_x(h_in))
        batch, seq_len, _ = sparse_flat.shape
        sparse_heads = sparse_flat.view(batch, seq_len, block.n_heads, block.head_dim).transpose(1, 2)
        q = apply_rope(
            sparse_heads,
            block.cos_cache[:, :, :seq_len, :],
            block.sin_cache[:, :, :seq_len, :],
        )
        values = h_in.unsqueeze(1)
        # Same fixed-shape Hebbian context tensor used by forward_with_internals:
        # rho = K^T (V * scale), equivalent to cumulative outer-product updates.
        rho = q.transpose(-2, -1) @ (values * block.scale)
        layer_rho.append(rho[0])
        h, _ = block(h_in)
        last_sparse = sparse_flat[0].detach()
        last_head_activity = sparse_heads[0].detach()

    bdh_last = model.ln_final(h[:, -1, :])
    stem_last = stem_out[:, -1, :]
    alert_logit, peak_log, _ = model._compute_heads(stem_last, bdh_last)
    peak_log = torch.nan_to_num(peak_log, nan=0.0, posinf=6.0, neginf=0.0).clamp(0.0, 6.0)
    return {
        "branch_activations": [v[0, :, -1].detach().cpu().numpy() for v in branches],
        "stem_vector": stem_out[0, -1].detach().cpu().numpy(),
        "sparse_sequence": last_sparse.cpu().numpy(),
        "head_activity": last_head_activity.cpu().numpy(),
        "rho_by_layer": [v.detach().cpu().numpy() for v in layer_rho],
        "active_current": last_sparse[-1].cpu().numpy(),
        "alert_probability": float(torch.sigmoid(alert_logit)[0]),
        "peak_counts": float(torch.pow(10.0, peak_log)[0].clamp(1.0, 1_000_000.0)),
    }


def peak_warning(df: pd.DataFrame, threshold=TAU):
    if df.empty:
        return None
    peak_i = int(df["solexs_max"].to_numpy().argmax())
    prior = np.flatnonzero((df["BDHv2_prob"].to_numpy() >= threshold) & (np.arange(len(df)) < peak_i))
    return (peak_i, int(prior[0]) if len(prior) else None)


def fits_header(path: Path) -> dict[str, str]:
    """Read FITS cards through END without loading the image payload."""
    header: dict[str, str] = {}
    try:
        with path.open("rb") as stream:
            cards: list[str] = []
            while True:
                block = stream.read(2880)
                if not block:
                    break
                cards.extend(block[i:i + 80].decode("ascii", errors="replace") for i in range(0, len(block), 80))
                if any(card.startswith("END     ") for card in cards[-36:]):
                    break
        for card in cards:
            if card.startswith("END     "):
                break
            if card[8:10] == "= ":
                header[card[:8].strip()] = card[10:].split("/")[0].strip().strip("'").strip()
    except (OSError, ValueError):
        return {}
    return header


@st.cache_data(show_spinner="Searching local archive for same-day SUIT imagery…")
def find_suit_image_for_date(selected_date_str: str) -> tuple[str | None, str | None]:
    """Search project, parent and grandparent for a date-matched image; prefer NB04."""
    date_compact = selected_date_str.replace("-", "")
    roots = (ROOT, ROOT.parent, ROOT.parent.parent)
    extensions = {".fits", ".fit", ".png", ".jpg"}
    excluded = {".git", "node_modules", "__pycache__", "venv", "venv312", ".venv", ".venv312"}
    matches: list[tuple[int, str, str | None]] = []
    seen: set[str] = set()
    for root in roots:
        root = root.resolve()
        if not root.exists():
            continue
        for current, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if d not in excluded and not d.startswith(".venv")]
            for filename in files:
                path = Path(current) / filename
                suffix = path.suffix.lower()
                if suffix not in extensions:
                    continue
                normalized = str(path.resolve()).lower()
                if normalized in seen:
                    continue
                seen.add(normalized)
                name = filename.replace("-", "").replace("_", "").lower()
                named_match = date_compact.lower() in name
                obs_time = None
                header = {}
                if suffix in {".fits", ".fit"} and (named_match or suffix in {".fits", ".fit"}):
                    header = fits_header(path)
                    obs_time = header.get("DATE-OBS")
                header_match = bool(obs_time and obs_time[:10].replace("-", "") == date_compact)
                if not named_match and not header_match:
                    continue
                # Prefer NB04/Mg II h, then FITS with a DATE-OBS timestamp, then other images.
                priority = (0 if ("nb04" in filename.lower() or "280" in filename.lower()) else 10)
                if suffix in {".fits", ".fit"}:
                    priority -= 2
                if header_match:
                    priority -= 1
                matches.append((priority, str(path.resolve()), obs_time))
    if not matches:
        return None, None
    matches.sort(key=lambda item: (item[0], item[1].lower()))
    _, path, obs_time = matches[0]
    return path, obs_time


def load_fits_display(path: Path) -> tuple[np.ndarray, str | None]:
    """Load a 2D FITS primary image with Astropy when available, otherwise NumPy."""
    header = fits_header(path)
    try:
        from astropy.io import fits
        with fits.open(path, memmap=True) as hdus:
            image = np.asarray(hdus[0].data, dtype=np.float32)
    except ImportError:
        bitpix = int(header["BITPIX"])
        naxis = int(header["NAXIS"])
        dims = [int(header[f"NAXIS{i}"]) for i in range(1, naxis + 1)]
        if naxis != 2:
            raise ValueError(f"Expected a 2D FITS primary image; found NAXIS={naxis}")
        dtype = {8: ">u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}[bitpix]
        count = int(np.prod(dims))
        with path.open("rb") as stream:
            cards = []
            while True:
                block = stream.read(2880)
                cards.extend(block[i:i + 80].decode("ascii", errors="replace") for i in range(0, len(block), 80))
                if any(card.startswith("END     ") for card in cards[-36:]):
                    break
            stream.seek(((len(cards) * 80 + 2879) // 2880) * 2880)
            image = np.frombuffer(stream.read(count * (abs(bitpix) // 8)), dtype=dtype).reshape(dims[1], dims[0]).astype(np.float32)
        image = image * float(header.get("BSCALE", 1)) + float(header.get("BZERO", 0))
    if image.ndim > 2:
        image = np.squeeze(image)
    if image.ndim != 2:
        raise ValueError(f"Expected a 2D FITS image; decoded shape {image.shape}")
    stride = max(1, int(max(image.shape) / 900))
    image = image[::stride, ::stride]
    finite = image[np.isfinite(image)]
    lo, hi = np.percentile(finite, (1, 99.7)) if finite.size else (0.0, 1.0)
    stretched = np.clip((image - lo) / max(float(hi - lo), 1e-8), 0, 1)
    return np.log1p(stretched * 100) / np.log(101), header.get("DATE-OBS")


boot_status = st.empty()
boot_status.markdown(
    "<div class='hero'><div class='eyebrow'>Aditya-L1 / SoLEXS</div>"
    "<h1>ISRO L1 Mission Control</h1><p>Loading the real UTC telemetry and trained flare-warning models…</p></div>",
    unsafe_allow_html=True,
)
df = load_data()
comp = load_comparison()
device, models, checkpoints = load_models()
date_peaks = df.groupby("date_utc", as_index=False)["solexs_max"].max().sort_values("solexs_max", ascending=False)
date_labels = {r.date_utc: f"{r.date_utc}  ·  {class_for(r.solexs_max)}-class  ·  {r.solexs_max:,.0f} cts/s" for r in date_peaks.itertuples()}

with st.sidebar:
    st.markdown("<div class='eyebrow'>Aditya-L1 / SoLEXS</div>", unsafe_allow_html=True)
    page = st.radio("Mission Console", ["01  Mission Control", "02  Model Showdown", "03  Inside BDHv2", "04  Spaceborne Stress-Test"], label_visibility="collapsed")
    st.divider()
    st.metric("Real UTC days", f"{df.date_utc.nunique()}", f"{len(df):,} five-minute bins")
    score = comp["forecasting_skill"]["bdh_stage3_finetuned"]
    st.metric("BDHv2 held-out accuracy", f"{score['accuracy']*100:.2f}%", f"{score['fp']} false alarms")
    st.caption(f"Inference device: **{device.type.upper()}** · stage-3 real SoLEXS checkpoints")

selected_date = st.selectbox("Select real UTC observing date", list(date_labels), index=list(date_labels).index("2025-03-28") if "2025-03-28" in date_labels else 0, format_func=lambda d: date_labels[d], key="selected_date")
day = df[df.date_utc == selected_date].reset_index(drop=True)
pred, tensors = infer_day(day, models, checkpoints, device)
boot_status.empty()
if pred.empty:
    st.error("This date has no uninterrupted 24-bin (2-hour) lookback window.")
    st.stop()

if page.startswith("01"):
    st.markdown("<div class='hero'><div class='eyebrow'>Live date stream · visual confirmation</div><h1>ISRO L1 Mission Control</h1><p>Replay measured SoLEXS telemetry with predictions from the saved, trained models.</p></div>", unsafe_allow_html=True)
    raw_peak_i = int(day["solexs_max"].to_numpy().argmax())
    peak_row = day.iloc[raw_peak_i]
    peak_time = pd.to_datetime(peak_row.bin_ts, unit="s", utc=True)
    prior_alerts = pred[(pred.BDHv2_prob >= TAU) & (pred.bin_ts < peak_row.bin_ts)]
    alert_row = prior_alerts.iloc[0] if not prior_alerts.empty else None
    alert_time = pd.to_datetime(alert_row.bin_ts, unit="s", utc=True) if alert_row is not None else None
    lead_minutes = int((peak_row.bin_ts - alert_row.bin_ts) // 60) if alert_row is not None else None
    segment_ids = sorted(int(v) for v in day["segment_id"].dropna().unique()) if "segment_id" in day else []
    frame_count = int(pd.to_numeric(day.get("sample_count", pd.Series(dtype=float)), errors="coerce").fillna(0).sum())
    start_time = pd.to_datetime(day.bin_ts.iloc[0], unit="s", utc=True)
    end_time = pd.to_datetime(day.bin_ts.iloc[-1], unit="s", utc=True)

    st.markdown(
        f"<div style='padding:14px 18px;border:1px solid #55d6be;border-left:6px solid #55d6be;"
        f"border-radius:12px;background:linear-gradient(90deg,#12352f,#10212a);margin:8px 0 14px'>"
        f"<div class='eyebrow'>ACTIVE TELEMETRY LOCK</div><b style='font-size:20px;color:#d8fff3'>"
        f"{selected_date} UTC · {len(day):,} measured bins locked · model inference completed for this date</b></div>",
        unsafe_allow_html=True,
    )
    confirm = st.columns(5)
    confirm[0].metric("Confirmed UTC date", selected_date, f"segment_id {segment_ids}")
    confirm[1].metric("Observation start → end", f"{start_time:%H:%M} → {end_time:%H:%M} UTC", f"{start_time:%Y-%m-%d} through {end_time:%Y-%m-%d}")
    confirm[2].metric("Measured flare peak", f"{peak_time:%H:%M} UTC · {peak_row.solexs_max:,.0f} cts/s", f"{class_for(float(peak_row.solexs_max))}-class · {peak_time:%Y-%m-%d}")
    confirm[3].metric("First pre-flare trigger", f"{alert_time:%H:%M} UTC" if alert_time is not None else "No pre-peak crossing", f"Δt = {lead_minutes} min · τ = {TAU:.2f}" if lead_minutes is not None else "τ = 0.45")
    confirm[4].metric("Data volume", f"{len(day):,} valid 5-min bins", f"{frame_count:,} one-second photon frames")
    with st.expander("Inspect Raw 5-Min Telemetry Rows for Selected Date"):
        raw_table = day.copy()
        raw_table["timestamp_utc"] = pd.to_datetime(raw_table.bin_ts, unit="s", utc=True).dt.strftime("%Y-%m-%d %H:%M:%S UTC")
        columns = [c for c in ["timestamp_utc", "bin_ts", "segment_id", "sample_count", "solexs_mean", "solexs_max", "solexs_std", "solexs_p95", "current_flare_class", "target_max_solexs_60m", "target_flare_alert_60m"] if c in raw_table]
        st.dataframe(raw_table[columns], use_container_width=True, hide_index=True, height=300)

    day_view = day.copy()
    prediction_cols = ["bin_ts", "BDHv2_prob", "BDHv2_peak"]
    day_view = day_view.merge(pred[prediction_cols], on="bin_ts", how="left")
    day_view["BDHv2_peak"] = pd.to_numeric(day_view["BDHv2_peak"], errors="coerce").replace([np.inf, -np.inf], np.nan).clip(lower=1, upper=1_000_000)
    if "stream_date" not in st.session_state or st.session_state.stream_date != selected_date:
        st.session_state.stream_date = selected_date
        st.session_state.stream_cursor = int(np.flatnonzero(day.bin_ts.to_numpy() == (alert_row.bin_ts if alert_row is not None else peak_row.bin_ts))[0])
    st.session_state.setdefault("streaming", False)
    play_col, jump_col, speed_col, _ = st.columns([1.65, 1.8, 0.8, 1.2])
    with play_col:
        if st.session_state.streaming:
            if st.button("■ Stop L1 Stream", use_container_width=True):
                st.session_state.streaming = False
        else:
            if st.button("▶ Stream Live L1 Telemetry", use_container_width=True):
                st.session_state.streaming = True
    with jump_col:
        if st.button("⚡ Jump to Pre-Flare Buildup (T−30m)", use_container_width=True):
            jump_to = max(0, raw_peak_i - 6)
            st.session_state.stream_cursor = jump_to
            st.session_state[f"stream_cursor_{selected_date}"] = jump_to
            st.session_state.streaming = False
    with speed_col:
        speed = st.selectbox("Speed", ["1×", "2×", "4×"], label_visibility="collapsed", key="stream_speed")

    chart_slot = st.empty()
    cursor_key = f"stream_cursor_{selected_date}"
    st.session_state.setdefault(cursor_key, int(st.session_state.stream_cursor))
    st.session_state.stream_cursor = st.session_state[cursor_key]

    @st.fragment(run_every="1200ms" if st.session_state.streaming else None)
    def render_live_chart():
        if st.session_state.streaming:
            st.session_state[cursor_key] = (st.session_state.get(cursor_key, 0) + {"1×": 1, "2×": 2, "4×": 4}[st.session_state.get("stream_speed", speed)]) % len(day_view)
        with chart_slot.container():
            cursor_now = st.slider("5-minute UTC timeline", 0, len(day_view) - 1, key=cursor_key, format="%d bins")
            upto = cursor_now + 1
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.13,
                                subplot_titles=("Observed SoLEXS light curve · next-60m peak", "BDHv2 flare alert probability"))
            timeline = day_view.iloc[:upto]
            fig.add_trace(go.Scatter(x=timeline.timestamp_utc if "timestamp_utc" in timeline else pd.to_datetime(timeline.bin_ts, unit="s", utc=True),
                                     y=pd.to_numeric(timeline.solexs_max, errors="coerce").clip(lower=1, upper=1_000_000), name="Observed SoLEXS (cts/s)", line=dict(color="#60a5fa", width=2.3)), row=1, col=1)
            fig.add_trace(go.Scatter(x=pd.to_datetime(timeline.bin_ts, unit="s", utc=True), y=timeline.BDHv2_peak.clip(lower=1, upper=1_000_000), name="BDHv2 Predicted Next-60m Peak (cts/s)", line=dict(color="#55d6be", width=2, dash="dot")), row=1, col=1)
            for value, label, color in [(10, "A", "#64748b"), (150, "B", "#2dd4bf"), (750, "C", "#facc15"), (3500, "M", "#fb923c"), (18000, "X", "#fb7185")]:
                fig.add_hline(y=value, line_dash="dot", line_color=color, annotation_text=f"{label} {value:,}", row=1, col=1)
            fig.add_trace(go.Scatter(x=pd.to_datetime(timeline.bin_ts, unit="s", utc=True), y=timeline.BDHv2_prob, name="BDHv2 probability", line=dict(color="#f472b6", width=2.3), connectgaps=False), row=2, col=1)
            fig.add_hline(y=TAU, line_dash="dash", line_color="#f472b6", annotation_text=f"τ={TAU:.2f}", row=2, col=1)
            current_ts = pd.to_datetime(day_view.bin_ts.iloc[cursor_now], unit="s", utc=True)
            fig.add_vline(x=current_ts, line_color="#f8fafc", line_width=1, row=1, col=1)
            fig.add_vline(x=current_ts, line_color="#f8fafc", line_width=1, row=2, col=1)
            fig.update_yaxes(type="log", range=[1, 4.5], title_text="Counts/s (log10)", row=1, col=1)
            fig.update_yaxes(range=[0, 1], title_text="Probability", row=2, col=1)
            fig.update_xaxes(title_text="UTC", row=2, col=1)
            fig.update_layout(title=f"{selected_date} UTC · live SoLEXS stream",
                              legend=dict(orientation="h", y=1.12, yanchor="bottom", x=0.5, xanchor="center"))
            st.plotly_chart(dark_fig(fig, 540, margin_top=125), use_container_width=True, key=f"mission_chart_{selected_date}")
            st.caption(f"Current cursor: {current_ts:%Y-%m-%d %H:%M UTC} · chart is synchronized to the selected UTC bin.")

    render_live_chart()

    img_col, note_col = st.columns([1.2, 1])
    with img_col:
        st.markdown("<div class='eyebrow'>SUIT / NB04 / Mg II h / 280.3 nm</div><h3>Same-day chromospheric visual confirmation</h3>", unsafe_allow_html=True)
        search_key = f"suit_search_job_{selected_date}"
        if search_key not in st.session_state:
            st.session_state[search_key] = suit_search_executor().submit(find_suit_image_for_date, selected_date)
        suit_future = st.session_state[search_key]
        st.button("Refresh SUIT image status", key=f"refresh_suit_{selected_date}")
        if not suit_future.done():
            if FALLBACK_IMAGE.exists():
                st.image(str(FALLBACK_IMAGE), caption="Searching for a same-day SUIT frame… Reference SUIT NB04 (280.3 nm) Active-Region Frame.", use_container_width=True)
            st.caption("Searching in the background. Use ‘Refresh SUIT image status’ after the archive scan completes.")
        else:
            try:
                image_path, image_obs_time = suit_future.result()
                if image_path:
                    image_file = Path(image_path)
                    if image_file.suffix.lower() in {".fits", ".fit"}:
                        solar_image, image_obs_time = load_fits_display(image_file)
                        image_fig = go.Figure(go.Heatmap(z=solar_image, colorscale="Inferno", showscale=False))
                        image_fig.update_layout(title=f"{image_file.name} · DATE-OBS {image_obs_time or 'not recorded'}", xaxis=dict(visible=False), yaxis=dict(visible=False, scaleanchor="x"))
                        st.plotly_chart(dark_fig(image_fig, 410), use_container_width=True)
                        st.caption(f"Exact matched FITS file: {image_file.name} · DATE-OBS {image_obs_time or 'not recorded in header'}")
                    else:
                        st.image(image_path, caption=f"{image_file.name} · DATE-OBS {image_obs_time or selected_date + ' (filename match)'}", use_container_width=True)
                elif FALLBACK_IMAGE.exists():
                    st.image(str(FALLBACK_IMAGE), caption="Reference SUIT NB04 (280.3 nm) Active-Region Frame (no same-day SUIT file found in local archive)", use_container_width=True)
                else:
                    st.info("No same-day SUIT file or Solar_FITS.png reference frame was found.")
            except Exception as exc:
                st.warning(f"SUIT archive search or image decoding failed: {exc}")
    with note_col:
        st.markdown("<div class='card'><div class='eyebrow'>Reading the timeline</div><h3>Why a 60-minute horizon?</h3><p>The chart aligns each five-minute SoLEXS bin with the BDHv2 probability at τ = 0.45. Use the pre-flare jump to inspect the measured heating ramp and the first alert against the exact peak time.</p><p>Selected-day lead time is computed as measured peak timestamp minus first pre-peak threshold-crossing timestamp. Quiet-day false alarms are counted in the separate held-out benchmark.</p></div>", unsafe_allow_html=True)
    with st.expander("Upload Custom X-Ray CSV"):
        custom_file = st.file_uploader("CSV needs the 21 SoLEXS feature columns and either bin_ts or timestamp_utc", type=["csv"], key="custom_xray")
        if custom_file is not None:
            custom = pd.read_csv(custom_file)
            missing = [c for c in SOLEXS_FEATURE_COLS if c not in custom.columns]
            if missing:
                st.error("This model expects the saved SoLEXS feature schema. Missing columns: " + ", ".join(missing))
            elif "bin_ts" not in custom.columns and "timestamp_utc" not in custom.columns:
                st.error("Add a bin_ts Unix timestamp column or a timestamp_utc column to test this file.")
            else:
                if "bin_ts" not in custom.columns:
                    custom["bin_ts"] = pd.to_datetime(custom["timestamp_utc"], utc=True).astype("int64") // 10**9
                if "solexs_max" not in custom.columns:
                    custom["solexs_max"] = custom[SOLEXS_FEATURE_COLS[2]]
                if "target_max_solexs_60m" not in custom.columns:
                    custom["target_max_solexs_60m"] = np.nan
                custom["date_utc"] = pd.to_datetime(custom["bin_ts"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
                custom_dates = sorted(custom.date_utc.dropna().unique())
                custom_date = st.selectbox("Custom file UTC date", custom_dates, key="custom_date")
                custom_day = custom[custom.date_utc == custom_date].sort_values("bin_ts").reset_index(drop=True)
                custom_pred, _ = infer_day(custom_day, models, checkpoints, device)
                if custom_pred.empty:
                    st.warning("The uploaded date needs at least 24 consecutive five-minute bins.")
                else:
                    st.success(f"Ran all three saved models on {len(custom_pred)} valid custom windows from {custom_date}.")
                    fig_custom = go.Figure()
                    for name in ("BDHv2", "TFT", "LSTM"):
                        fig_custom.add_trace(go.Scatter(x=custom_pred.timestamp_utc, y=custom_pred[name + "_prob"], name=name, line=dict(color=COLORS[name])))
                    fig_custom.add_hline(y=TAU, line_dash="dash", line_color="#fb7185", annotation_text=f"τ={TAU}")
                    st.plotly_chart(dark_fig(fig_custom, 300), use_container_width=True)

elif page.startswith("02"):
    st.markdown("<div class='hero'><div class='eyebrow'>Same date · same real input windows</div><h1>3-Model Showdown</h1><p>Live probabilities use each model’s own saved scaler and stage-3 checkpoint.</p></div>",unsafe_allow_html=True)
    keys=[("BDHv2","bdh_stage3_finetuned"),("TFT","tft_stage3_finetuned"),("LSTM","lstm_stage3_finetuned")]
    cards=st.columns(3)
    for col,(name,key) in zip(cards,keys):
        met=comp["forecasting_skill"][key]
        col.metric(name+" alert probability at cursor",f"{pred.iloc[min(st.session_state.get('model_cursor',len(pred)//2),len(pred)-1)][name+'_prob']:.1%}")
        with col:
            st.markdown(f"<div class='card'><div class='eyebrow'>10-day held-out benchmark</div><h2>{met['accuracy']*100:.2f}% accuracy</h2><p>False alarms: <b>{met['fp']}</b> · Recall: {met['recall']*100:.1f}%</p><p>Precision: {met['precision']*100:.1f}% · ROC-AUC: {met['roc_auc']:.3f}</p></div>",unsafe_allow_html=True)
    c=st.slider("Selected real-day cursor",0,len(pred)-1,len(pred)//2,key="model_cursor")
    fig=go.Figure()
    for name,_ in keys: fig.add_trace(go.Scatter(x=pred.timestamp_utc,y=pred[name+"_prob"],name=name,line=dict(color=COLORS[name],width=2.5 if name=="BDHv2" else 1.7)))
    fig.add_hline(y=TAU,line_dash="dash",line_color="#fb7185",annotation_text=f"τ={TAU}")
    fig.add_vline(x=pred.timestamp_utc.iloc[c],line_color="#f8fafc",line_dash="dot")
    fig.update_yaxes(range=[0,1],title="Alert probability")
    st.plotly_chart(dark_fig(fig,400),use_container_width=True)
    st.caption("Benchmark cards are copied from checkpoints/full_model_comparison.json (10-day held-out real SoLEXS split). Live lines are forward passes on the selected date; they are not benchmark scores.")

elif page.startswith("03"):
    st.markdown("<div class='hero'><div class='eyebrow'>Real checkpoint tensors · live forward pass</div><h1>Inside BDHv2’s Brain</h1><p>Follow one selected five-minute SoLEXS bin through six real tensor stages, then inspect its live sparse response.</p></div>",unsafe_allow_html=True)

    st.markdown("### Part 1 · How a 5-Minute Bin Flows Through BDHv2")
    st.caption("Every visualization below is computed from the selected real date/window using the loaded BDHv2 stage-3 checkpoint.")
    flow_button_slot = st.empty()
    flow_plot_slot = st.empty()
    st.markdown("---")
    st.markdown("### Part 2 · Live Bin & Perturbation Inspector")
    st.caption("BDHv2 only · choose a real window, perturb its final bin and inspect the resulting 1,536-neuron activation.")

    brain_cursor_key=f"brain_cursor_{selected_date}"
    slider_col, jump_col = st.columns([4.2, 1.8])
    selected_peak_ts = int(day.iloc[int(day.solexs_max.to_numpy().argmax())].bin_ts)
    preflare_target_ts = selected_peak_ts - 30 * 60
    preflare_cursor = int(np.abs(pred.bin_ts.to_numpy(dtype=np.int64) - preflare_target_ts).argmin())
    if jump_col.button("⚡ Jump to Pre-Flare Window", use_container_width=True):
        st.session_state[brain_cursor_key] = preflare_cursor
    st.session_state.setdefault(brain_cursor_key,len(pred)//2)
    valid_cursor=slider_col.slider("Choose real window",0,len(pred)-1,key=brain_cursor_key)
    end_i=int(tensors[valid_cursor]); raw_day=day[SOLEXS_FEATURE_COLS].to_numpy(dtype=np.float32)
    window=raw_day[end_i-LOOKBACK+1:end_i+1].copy()
    a,b,c=st.columns(3)
    slope=a.slider("Pre-flare heating slope",-3.0,3.0,0.0,0.1)
    zscore=b.slider("2h flux z-score shift",-4.0,8.0,0.0,0.1)
    spike=c.slider("Sudden count spike (%)",0,300,0,5)
    window[-1,SOLEXS_FEATURE_COLS.index("slope_log10_max_2h")]+=slope
    window[-1,SOLEXS_FEATURE_COLS.index("slope_max_2h")]+=slope
    window[-1,SOLEXS_FEATURE_COLS.index("zscore_2h")]+=zscore
    for colname in ("solexs_max","solexs_mean","solexs_p95","log10_solexs_max","log10_solexs_mean"):
        k=SOLEXS_FEATURE_COLS.index(colname)
        if "log10" in colname: window[-1,k]+=math.log10(1+spike/100)
        else: window[-1,k]*=(1+spike/100)
    ck=checkpoints["BDHv2"]
    scaled=(window-np.asarray(ck["scaler_mean"],np.float32))/np.maximum(np.asarray(ck["scaler_std"],np.float32),1e-8)
    x_bdh=torch.from_numpy(scaled[None]).to(device)
    with torch.inference_mode():
        trace=trace_bdh_window(models["BDHv2"],x_bdh)

    sparse_seq=trace["sparse_sequence"]
    current_activity=trace["active_current"]
    active_count=int(np.count_nonzero(current_activity > 0))
    zero_count=int(current_activity.size-active_count)
    active_pct=100*active_count/current_activity.size
    silent_pct=100*zero_count/current_activity.size
    sigma_bytes=sum(layer.nbytes for layer in trace["rho_by_layer"])
    sigma_mb=sigma_bytes/(1024**2)
    kpis=st.columns(4)
    kpis[0].metric("Active Neurons (> 0)",f"{active_count:,} / 1,536",f"{active_pct:.1f}% Active")
    kpis[1].metric("Sparse Exact Zeros (= 0)",f"{silent_pct:.1f}% Silent",f"{zero_count:,} neurons · exact zeros")
    kpis[2].metric("Synaptic Memory (σ)",f"{sigma_mb:.3f} MB","fixed shape · 3.11 MB runtime · O(1)")
    kpis[3].metric("BDHv2 T+60m Forecast",f"{trace['alert_probability']:.1%} alert",f"Peak {trace['peak_counts']:,.0f} cts/s")

    max_activity=sparse_seq.max(axis=0)
    top_specialists=np.argsort(max_activity)[-15:][::-1]
    remaining=np.setdiff1d(np.arange(max_activity.size),top_specialists,assume_unique=False)
    low_threshold=float(np.percentile(max_activity,60))
    low_activity=remaining[max_activity[remaining]<=low_threshold]
    if low_activity.size<85:
        low_activity=remaining[np.argsort(max_activity[remaining],kind="stable")[:85]]
    low_activity=np.sort(low_activity)
    sampled_neurons=low_activity[np.linspace(0,low_activity.size-1,85,dtype=np.int64)]
    displayed_neurons=np.concatenate((top_specialists,sampled_neurons))
    heatmap_values=sparse_seq[:,displayed_neurons].T
    positive_values=heatmap_values[heatmap_values>0]
    heat_max=max(float(np.percentile(positive_values,98)) if positive_values.size else 1e-6,1e-6)
    st.markdown("#### BDHv2 sparse response · 100 neurons × 24 lookback bins")
    st.markdown("<span style='color:#ffbd69;font-weight:700'>Rows 0–14 · Top 15 Active Specialist Neurons</span>　│　<span style='color:#a5b4c4;font-weight:700'>Rows 15–99 · 85 sampled low-activity neurons</span>",unsafe_allow_html=True)
    heat=go.Figure(go.Heatmap(z=heatmap_values,x=np.arange(24),y=np.arange(100),colorscale="Inferno",zmin=0.0,zmax=heat_max,colorbar=dict(title="ReLU activation"),hovertemplate="Neuron row %{y}<br>Lookback bin %{x}<br>Activation %{z:.4g}<extra></extra>"))
    heat.add_hline(y=14.5,line_color="#fff0c2",line_width=2)
    heat.update_layout(title=f"Selected bin {pred.timestamp_utc.iloc[valid_cursor]:%Y-%m-%d %H:%M UTC} · {silent_pct:.1f}% exact-zero neurons at current bin",xaxis=dict(title="Lookback bin",tickmode="array",tickvals=[0,5,11,17,23]),yaxis=dict(title="Displayed neuron row",autorange="reversed",tickmode="array",tickvals=[0,14,15,50,99],ticktext=["0 · specialist","14","15 · low","50","99"]))
    st.plotly_chart(dark_fig(heat,560),use_container_width=True)
    top5=np.argsort(current_activity)[-5:][::-1]
    bars=go.Figure(go.Bar(x=current_activity[top5],y=[f"Neuron #{int(i)}" for i in top5],orientation="h",marker=dict(color=current_activity[top5],colorscale="Inferno",cmin=0)))
    bars.update_layout(title="Top 5 Firing Specialist Neurons · selected bin",xaxis_title="ReLU activation",yaxis_title="BDHv2 neuron")
    st.plotly_chart(dark_fig(bars,300),use_container_width=True)

    # Six real-tensor views for the animated signal-flow panel.
    raw_bin=window[-1]
    scaled_bin=x_bdh[0,-1].detach().cpu().numpy()
    fig1=go.Figure(go.Bar(x=scaled_bin,y=SOLEXS_FEATURE_COLS,orientation="h",customdata=raw_bin,marker_color=np.where(scaled_bin>=0,"#ffad4d","#55d6be"),hovertemplate="%{y}<br>scaled input %{x:.3f}<br>telemetry value %{customdata:.4g}<extra></extra>"))
    fig1.update_layout(title="Step 1 — Input Bin · 21 Solar Features",xaxis_title="Checkpoint-scaled value · hover for telemetry value",yaxis_title="SoLEXS feature")

    branch_grid=np.full((4,96),np.nan,dtype=np.float32)
    offset=0
    for row,values in enumerate(trace["branch_activations"]):
        width=len(values); branch_grid[row,offset:offset+width]=values; offset+=width
    branch_grid[3]=trace["stem_vector"]
    fig2=go.Figure(go.Heatmap(z=branch_grid,x=np.arange(96),y=["5-min causal filter","15-min causal filter","30-min causal filter","Combined 96-dim stem"],colorscale="RdBu",zmid=0,colorbar=dict(title="Activation"),hovertemplate="%{y}<br>channel %{x}<br>%{z:.3f}<extra></extra>"))
    fig2.update_layout(title="Step 2 — Causal Stem Compression · 21 → 96",xaxis_title="Stem channel")

    full_sparse=sparse_seq.T
    flow_nonzero=full_sparse[full_sparse>0]
    flow_zmax=max(float(np.percentile(flow_nonzero,98)) if flow_nonzero.size else 1e-6,1e-6)
    fig3=go.Figure(go.Heatmap(z=full_sparse,x=np.arange(24),y=np.arange(1536),colorscale="Inferno",zmin=0,zmax=flow_zmax,colorbar=dict(title="ReLU activation"),hovertemplate="Neuron %{y}<br>Lookback bin %{x}<br>%{z:.4g}<extra></extra>"))
    fig3.update_layout(title=f"Step 3 — Sparse Expansion · 96 → 1,536 · {100*(full_sparse==0).mean():.1f}% exact zeros",xaxis_title="Lookback bin",yaxis_title="Sparse neuron index",yaxis=dict(autorange="reversed"))

    head_counts=np.count_nonzero(trace["head_activity"]>0,axis=-1)
    head_names=["Head 1 · Sudden 5m Spikes","Head 2 · 30m Heating Ramps","Head 3 · Volatility / Burst Jitter","Head 4 · 2h Baseline Context"]
    fig4=go.Figure(go.Heatmap(z=head_counts,x=np.arange(24),y=head_names,colorscale="Inferno",zmin=0,colorbar=dict(title="Active neurons / 384"),hovertemplate="%{y}<br>Lookback bin %{x}<br>%{z} active / 384<extra></extra>"))
    fig4.update_layout(title="Step 4 — Four Parallel Synaptic Heads · 4 × 384",xaxis_title="24-bin lookback",yaxis_title="Head track")

    sigma_matrix=trace["rho_by_layer"][-1][0]
    fig5=go.Figure(go.Heatmap(z=sigma_matrix,colorscale="RdBu",zmid=0,colorbar=dict(title="Hebbian value"),hovertemplate="Sparse key channel %{y}<br>Latent value channel %{x}<br>σ %{z:.4g}<extra></extra>"))
    fig5.update_layout(title=f"Step 5 — Fixed-Shape Hebbian Context σ · {sigma_mb:.3f} MB for 2 layers × 4 heads",xaxis_title="96 latent value channels",yaxis_title="384 sparse key channels · Head 1")

    peak_text=f"{trace['peak_counts']:,.0f} cts/s"
    alert_text=f"{trace['alert_probability']:.1%}"
    fig6=go.Figure(go.Sankey(
        arrangement="snap",
        node=dict(pad=28,thickness=22,line=dict(color="#526171",width=1),label=["Synaptic readout\n96", "Direct stem skip\n96", "Peak Head", "Alert Head", f"T+60m peak\n{peak_text}", f"Flare alert\n{alert_text}"],color=["#ff9b42","#55d6be","#e9a357","#ec6b83","#ffbd69","#ff647c"]),
        link=dict(source=[0,1,0,1,2,2,3],target=[2,2,3,3,3,4,5],value=[96,96,96,96,1,1,1],color="rgba(126,153,175,0.35)"),
    ))
    fig6.update_layout(title="Step 6 — Physics-Coupled Dual Prediction Heads · live BDHv2 output")
    flow_figures=[fig1,fig2,fig3,fig4,fig5,fig6]
    flow_explanations=[
        "One real five-minute row enters with 21 saved SoLEXS features. Hover each bar to compare its scaled model input and telemetry value.",
        "Three causal branches contribute 32 channels each; their compact 96-value summary is efficient, but similar flare cues can still overlap here.",
        f"The trained encoder expands 96 values into 1,536 ReLU neurons, giving distinct patterns more room to separate; this real window is {(full_sparse==0).mean()*100:.1f}% exact zero.",
        "The 1,536 activation channels are grouped as four 384-neuron heads. Track names are descriptive visualization labels; the checkpoint does not assign semantic roles to heads.",
        "This is the real last-layer KᵀV context slice, accumulated as σₜ = σₜ₋₁ + kₜvₜᵀ. The full 2-layer × 4-head tensor is 1.125 MiB and independent of stream duration.",
        "The 96-dim synaptic readout and 96-dim stem skip feed both trained heads; the predicted peak and alert probability are from this same forward pass.",
    ]
    flow_key=f"bdh_flow_step_{selected_date}"
    st.session_state.setdefault("bdh_flow_playing",False)
    st.session_state.setdefault(flow_key,1)
    flow_controls=flow_button_slot.container()
    play_col,flow_note_col=flow_controls.columns([1.5,4])
    if st.session_state.bdh_flow_playing:
        if play_col.button("■ Stop Data Flow",use_container_width=True):
            st.session_state.bdh_flow_playing=False
    else:
        if play_col.button("▶ Animate Data Flow",use_container_width=True):
            st.session_state.bdh_flow_playing=True
    flow_note_col.caption("Walk the loaded real-date tensor through the saved BDHv2 checkpoint.")

    @st.fragment(run_every="1100ms" if st.session_state.bdh_flow_playing else None)
    def render_bdh_flow():
        if st.session_state.bdh_flow_playing:
            st.session_state[flow_key]=(st.session_state.get(flow_key,1)%6)+1
        with flow_plot_slot.container():
            flow_step=st.slider("Step scrubber · 1 to 6",1,6,key=flow_key)
            st.caption(f"STEP {flow_step} / 6 · {flow_explanations[flow_step-1]}")
            st.plotly_chart(dark_fig(flow_figures[flow_step-1],460,margin_top=75),use_container_width=True,key=f"bdh_flow_plot_{selected_date}")

    render_bdh_flow()

else:
    st.markdown("<div class='hero'><div class='eyebrow'>Onboard compute · sustained telemetry</div><h1>Spaceborne Deployment & Memory Stress-Test</h1><p>Compare measured profiler values from the saved model comparison report.</p></div>",unsafe_allow_html=True)
    t=st.slider("Continuous stream duration T (5-minute bins)",24,2000,2000,step=1)
    prof=comp["deployment_profiler"]
    known_t=np.array([24,288,1000,2000])
    cols=st.columns(3)
    for col,key,name in zip(cols,["bdhv2","tft","lstm"],["BDHv2","TFT","LSTM"]):
        d=prof[key]; mem=np.array([d["peak_memory_mb_by_T"][f"T={n}"] for n in known_t])
        estimate=float(np.interp(t,known_t,mem))
        col.metric(name+" peak runtime memory",f"{estimate:.2f} MB",d["state_complexity"])
    fig=go.Figure()
    for key,name in [("bdhv2","BDHv2"),("tft","TFT"),("lstm","LSTM")]:
        vals=[prof[key]["peak_memory_mb_by_T"][f"T={n}"] for n in known_t]
        fig.add_trace(go.Scatter(x=known_t,y=vals,mode="lines+markers",name=name,line=dict(color=COLORS[name],width=3)))
    fig.add_vline(x=t,line_dash="dot",line_color="#e8edf4")
    fig.update_xaxes(title="Stream length T (5-minute bins)",tickvals=known_t)
    fig.update_yaxes(title="Measured profiler peak memory (MB)",type="log")
    st.plotly_chart(dark_fig(fig,390),use_container_width=True)
    cols=st.columns(3)
    for col,key,name in zip(cols,["bdhv2","tft","lstm"],["BDHv2","TFT","LSTM"]):
        d=prof[key]; col.markdown(f"<div class='card'><div class='eyebrow'>{name} deployment</div><h3>{d['cpu_ms_per_bin']:.2f} ms / bin</h3><p>{d['disk_mb']:.3f} MB checkpoint</p><p>State at T=2,000: {d['state_mb_at_T2000']:.3f} MB</p><p>{d['state_complexity']}</p></div>",unsafe_allow_html=True)
    st.caption("The chart uses reported profiler measurements at T=24, 288, 1,000 and 2,000. Cursor readouts between those points are linear interpolations; they are not new runtime benchmarks.")

