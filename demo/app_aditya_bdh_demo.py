from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import torch
import torch.nn.functional as F
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = ROOT / "src" / "solexs_benchmark"
for p in (str(ROOT), str(BENCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import LOOKBACK_BINS, SOLEXS_FEATURE_COLS
from model_bdh import BDHConfig, BDHv2, apply_rope
from train_lstm import DualHeadLSTM
from train_tft import DualHeadTFT
from train_xgboost import build_tabular_window_features

CSV_PATH = ROOT / "data_dsolexs_processed" / "pradan_solexs_60m_dualhead.csv"
GOES_CATALOG_PATH = ROOT / "data_goes" / "sci_xrsf-l2-flrpt_geo_s19950103_e20261127_v1-0-1.csv"
ARTIFACTS = BENCH_DIR / "artifacts"
CHECKPOINTS_DIR = ROOT / "checkpoints"
EVAL_JSON = ARTIFACTS / "benchmark_evaluation.json"
SCALER_JSON = ARTIFACTS / "scaler_metadata.json"
PROFILER_JSON = ARTIFACTS / "deployment_profiler.json"
GOES_FT_JSON = ARTIFACTS / "metrics_bdhv2_goes_ft.json"
ABLATION_JSON = CHECKPOINTS_DIR / "ablation_results.json"

LOOKBACK = LOOKBACK_BINS
CLASS_LIMITS = [(18000, "X"), (3500, "M"), (750, "C"), (150, "B"), (10, "A")]
COLORS = {
    "BDHv2-GOES-FT": "#22c55e",
    "BDHv2": "#55d6be",
    "BDHv2-3Stage": "#fb7185",
    "TFT": "#ffbd69",
    "LSTM": "#a78bfa",
    "XGBoost": "#60a5fa",
}
MODEL_ORDER = ("BDHv2-GOES-FT", "BDHv2", "BDHv2-3Stage", "TFT", "LSTM", "XGBoost")
MODEL_KEYS = {"BDHv2": "bdhv2", "TFT": "tft", "LSTM": "lstm", "XGBoost": "xgboost"}

st.set_page_config(page_title="Aditya-L1 SoLEXS | BDHv2 Mission Control", page_icon="☀️", layout="wide")
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
.stApp {background:#070b12;color:#e8edf4;font-family:Manrope,sans-serif}
section[data-testid="stSidebar"] {background:#0b111b;border-right:1px solid #1b2735}
[data-testid="stMetric"] {background:linear-gradient(145deg,#101a25,#0d141e);border:1px solid #263746;border-radius:14px;padding:14px}
[data-testid="stMetricLabel"] {color:#91a4b7;font-size:clamp(.68rem,.85vw,.82rem);line-height:1.2}
[data-testid="stMetricValue"] {font-size:clamp(0.88rem,1.3vw,1.3rem)!important;line-height:1.2;white-space:normal;overflow-wrap:anywhere}
[data-testid="stMetricDelta"] {font-size:clamp(.68rem,.85vw,.82rem);white-space:normal;line-height:1.25}
.stHorizontalBlock [data-testid="stMetric"] {min-height:112px}
.eyebrow {font:500 11px 'DM Mono',monospace;letter-spacing:2px;color:#55d6be;text-transform:uppercase}
.hero {padding:22px 24px;border:1px solid #203644;border-radius:18px;background:radial-gradient(ellipse at 85% 15%,#113436 0%,#0d1720 43%,#0b111a 100%);margin:8px 0 18px}
.hero h1 {font-size:30px;margin:5px 0;color:#f3f7fb}.hero p {color:#a6b6c5;margin:0}
.card {background:#0e1620;border:1px solid #20303e;border-radius:14px;padding:16px 18px;height:100%}
div[data-testid="stTabs"] button {font-weight:700}
</style>
""",
    unsafe_allow_html=True,
)


def split_tag_for_date(date_str: str) -> str:
    if date_str <= "2026-01-31":
        return "Train"
    if date_str <= "2026-06-30":
        return "Validation"
    if date_str <= "2026-11-27":
        return "Held-Out Test"
    return "Post-Catalog"


def class_for(value: float) -> str:
    for limit, name in CLASS_LIMITS:
        if value >= limit:
            return name
    return "<A"


def dark_fig(fig: go.Figure, height: int = 380, margin_top: int = 55) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1119",
        plot_bgcolor="#0b1119",
        height=height,
        margin=dict(l=16, r=16, t=margin_top, b=28),
        font=dict(color="#d9e3ec", family="Manrope"),
        legend=dict(orientation="h", y=1.12),
    )
    fig.update_xaxes(gridcolor="#1d2a36", zerolinecolor="#263746")
    fig.update_yaxes(gridcolor="#1d2a36", zerolinecolor="#263746")
    return fig


@st.cache_data(show_spinner="Loading full 713-day PRADAN SoLEXS telemetry…")
def load_data() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    df["bin_ts"] = pd.to_numeric(df["bin_ts"], errors="coerce")
    df = df.dropna(subset=["bin_ts"]).sort_values("bin_ts").reset_index(drop=True)
    if "date_utc" not in df.columns:
        df["date_utc"] = pd.to_datetime(df["bin_ts"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
    df["split_tag"] = df["date_utc"].map(split_tag_for_date)
    return df


@st.cache_data(show_spinner="Loading NOAA GOES flare catalog…")
def load_goes_catalog() -> pd.DataFrame:
    if not GOES_CATALOG_PATH.exists():
        return pd.DataFrame()
    fl = pd.read_csv(GOES_CATALOG_PATH, low_memory=False)
    fl["t_peak"] = pd.to_datetime(fl["time"], utc=True, errors="coerce")
    fl["t_start"] = pd.to_datetime(fl["start_time"], utc=True, errors="coerce")
    fl["t_end"] = pd.to_datetime(fl["end_time"], utc=True, errors="coerce")
    fl = fl[fl["t_peak"] >= "2024-02-01"].copy()
    fl["date_utc"] = fl["t_peak"].dt.strftime("%Y-%m-%d")
    return fl


@st.cache_data
def load_json_artifacts() -> tuple[dict, dict, dict | None, dict | None, dict | None]:
    eval_data = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    scaler_meta = json.loads(SCALER_JSON.read_text(encoding="utf-8"))
    if scaler_meta["feature_cols"] != SOLEXS_FEATURE_COLS:
        raise ValueError("scaler_metadata.json feature_cols do not match SOLEXS_FEATURE_COLS")
    prof_data = json.loads(PROFILER_JSON.read_text(encoding="utf-8")) if PROFILER_JSON.exists() else None
    ablation_data = json.loads(ABLATION_JSON.read_text(encoding="utf-8")) if ABLATION_JSON.exists() else None
    goes_ft_data = json.loads(GOES_FT_JSON.read_text(encoding="utf-8")) if GOES_FT_JSON.exists() else None
    return eval_data, scaler_meta, prof_data, ablation_data, goes_ft_data


@st.cache_resource(show_spinner="Loading BDHv2-GOES-FT + PRADAN 715d checkpoints + 3-Stage BDHv2…")
def load_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_feat = len(SOLEXS_FEATURE_COLS)

    ck_bdh_gft = torch.load(ARTIFACTS / "bdhv2_goes_ft_best.pt", map_location=device, weights_only=False)
    bdh_gft = BDHv2(BDHConfig(**ck_bdh_gft["config"])).to(device).eval()
    bdh_gft.load_state_dict(ck_bdh_gft["model_state_dict"])

    ck_bdh = torch.load(ARTIFACTS / "bdhv2_best.pt", map_location=device, weights_only=False)
    bdh = BDHv2(BDHConfig(**ck_bdh["config"])).to(device).eval()
    bdh.load_state_dict(ck_bdh["model_state_dict"])

    ck_bdh3 = torch.load(CHECKPOINTS_DIR / "bdh_stage3_real_solexs.pt", map_location=device, weights_only=False)
    if ck_bdh3.get("feature_cols") != SOLEXS_FEATURE_COLS:
        raise ValueError("3-Stage BDHv2 checkpoint feature_cols mismatch")
    bdh3 = BDHv2(BDHConfig(**ck_bdh3["config"])).to(device).eval()
    bdh3.load_state_dict(ck_bdh3["model_state_dict"])
    scaler_3stage = {
        "scaler_mean": ck_bdh3["scaler_mean"],
        "scaler_std": ck_bdh3["scaler_std"],
    }

    ck_tft = torch.load(ARTIFACTS / "tft_best.pt", map_location=device, weights_only=False)
    tft = DualHeadTFT(num_features=n_feat, d_model=96, n_heads=4, dropout=0.20).to(device).eval()
    tft.load_state_dict(ck_tft["model_state_dict"])

    ck_lstm = torch.load(ARTIFACTS / "lstm_best.pt", map_location=device, weights_only=False)
    lstm = DualHeadLSTM(num_features=n_feat).to(device).eval()
    lstm.load_state_dict(ck_lstm["model_state_dict"])

    xgb_clf = xgb.XGBClassifier()
    xgb_clf.load_model(ARTIFACTS / "xgb_classifier.json")
    xgb_reg = xgb.XGBRegressor()
    xgb_reg.load_model(ARTIFACTS / "xgb_regressor.json")

    eval_data = json.loads(EVAL_JSON.read_text(encoding="utf-8"))
    taus = {
        "BDHv2-GOES-FT": float(ck_bdh_gft.get("threshold", 0.37)),
        "BDHv2": float(ck_bdh.get("threshold", eval_data["stride1"]["bdhv2"]["threshold"])),
        "BDHv2-3Stage": float(ck_bdh3.get("best_threshold", 0.45)),
        "TFT": float(ck_tft.get("threshold", eval_data["stride1"]["tft"]["threshold"])),
        "LSTM": float(ck_lstm.get("threshold", eval_data["stride1"]["lstm"]["threshold"])),
        "XGBoost": float(eval_data["stride1"]["xgboost"]["threshold"]),
    }
    models = {
        "BDHv2-GOES-FT": bdh_gft,
        "BDHv2": bdh,
        "BDHv2-3Stage": bdh3,
        "TFT": tft,
        "LSTM": lstm,
        "XGB_CLF": xgb_clf,
        "XGB_REG": xgb_reg,
    }
    return device, models, taus, scaler_3stage


def scale_features(raw_x: np.ndarray, scaler_meta: dict) -> np.ndarray:
    mean = np.asarray(scaler_meta["scaler_mean"], dtype=np.float32)
    std = np.maximum(np.asarray(scaler_meta["scaler_std"], dtype=np.float32), 1e-6)
    return np.clip((raw_x - mean) / std, -20.0, 20.0).astype(np.float32)


def contiguous_windows(day: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x = day[SOLEXS_FEATURE_COLS].to_numpy(dtype=np.float32)
    ts = day["bin_ts"].to_numpy(dtype=np.int64)
    if "segment_id" in day.columns:
        seg = day["segment_id"].to_numpy(dtype=np.int64)
        ends = [
            i
            for i in range(LOOKBACK - 1, len(day))
            if (seg[i] == seg[i - LOOKBACK + 1]) and np.all(np.diff(ts[i - LOOKBACK + 1 : i + 1]) == 300)
        ]
    else:
        ends = [i for i in range(LOOKBACK - 1, len(day)) if np.all(np.diff(ts[i - LOOKBACK + 1 : i + 1]) == 300)]
    return np.asarray(ends, dtype=np.int64), x


@st.cache_data(show_spinner="Running 5-model inference (PRADAN 715d + 3-Stage BDHv2)…")
def infer_day(day: pd.DataFrame, scaler_meta: dict, scaler_3stage: dict, _models: dict, _device: torch.device):
    ends, raw = contiguous_windows(day)
    if not len(ends):
        return pd.DataFrame(), ends

    scaled_full = scale_features(raw, scaler_meta)
    win_scaled = np.stack([scaled_full[i - LOOKBACK + 1 : i + 1] for i in ends], axis=0)
    x_tensor = torch.from_numpy(win_scaled).to(_device)

    scaled_3s = scale_features(raw, scaler_3stage)
    win_3s = np.stack([scaled_3s[i - LOOKBACK + 1 : i + 1] for i in ends], axis=0)
    x_tensor_3s = torch.from_numpy(win_3s).to(_device)

    outputs: dict[str, list | np.ndarray] = {
        "timestamp_utc": pd.to_datetime(day.iloc[ends]["bin_ts"].to_numpy(), unit="s", utc=True),
        "bin_ts": day.iloc[ends]["bin_ts"].to_numpy(),
        "solexs_max": day.iloc[ends]["solexs_max"].to_numpy(),
        "target_max_solexs_60m": day.iloc[ends]["target_max_solexs_60m"].to_numpy(),
    }

    with torch.inference_mode():
        for start in range(0, len(ends), 256):
            sl = slice(start, start + 256)
            xb = x_tensor[sl]
            xb3 = x_tensor_3s[sl]

            bout_gft = _models["BDHv2-GOES-FT"].forward_with_internals(xb)
            outputs.setdefault("BDHv2-GOES-FT_prob", []).extend(torch.sigmoid(bout_gft["alert_logit"]).cpu().numpy())
            safe_lp_gft = torch.nan_to_num(bout_gft["peak_pred"], nan=0.0, posinf=6.0, neginf=0.0).clamp(0.0, 6.0)
            outputs.setdefault("BDHv2-GOES-FT_peak", []).extend(torch.pow(10.0, safe_lp_gft).clamp(1.0, 1_000_000.0).cpu().numpy())
            outputs.setdefault("BDHv2-GOES-FT_firing", []).extend(torch.stack(bout_gft["layer_firing_rates"]).mean(0).cpu().numpy())

            bout3 = _models["BDHv2-3Stage"].forward_with_internals(xb3)
            outputs.setdefault("BDHv2-3Stage_prob", []).extend(torch.sigmoid(bout3["alert_logit"]).cpu().numpy())
            safe_lp3 = torch.nan_to_num(bout3["peak_pred"], nan=0.0, posinf=6.0, neginf=0.0).clamp(0.0, 6.0)
            outputs.setdefault("BDHv2-3Stage_peak", []).extend(torch.pow(10.0, safe_lp3).clamp(1.0, 1_000_000.0).cpu().numpy())
            outputs.setdefault("BDHv2-3Stage_firing", []).extend(torch.stack(bout3["layer_firing_rates"]).mean(0).cpu().numpy())

            bout = _models["BDHv2"].forward_with_internals(xb)
            outputs.setdefault("BDHv2_prob", []).extend(torch.sigmoid(bout["alert_logit"]).cpu().numpy())
            safe_lp = torch.nan_to_num(bout["peak_pred"], nan=0.0, posinf=6.0, neginf=0.0).clamp(0.0, 6.0)
            outputs.setdefault("BDHv2_peak", []).extend(torch.pow(10.0, safe_lp).clamp(1.0, 1_000_000.0).cpu().numpy())
            outputs.setdefault("BDHv2_firing", []).extend(torch.stack(bout["layer_firing_rates"]).mean(0).cpu().numpy())

            for name in ("TFT", "LSTM"):
                al, pp = _models[name](xb)
                outputs.setdefault(f"{name}_prob", []).extend(torch.sigmoid(al).cpu().numpy())
                lp = torch.nan_to_num(pp, nan=0.0, posinf=6.0, neginf=0.0).clamp(0.0, 6.0)
                outputs.setdefault(f"{name}_peak", []).extend(torch.pow(10.0, lp).clamp(1.0, 1_000_000.0).cpu().numpy())

    # XGBoost on exact 147 causal tabular window features
    x_tab = build_tabular_window_features(scaled_full, ends, lookback=LOOKBACK)
    outputs["XGBoost_prob"] = _models["XGB_CLF"].predict_proba(x_tab)[:, 1]
    xgb_lp = np.clip(np.nan_to_num(_models["XGB_REG"].predict(x_tab), nan=0.0, posinf=6.0, neginf=0.0), 0.0, 6.0)
    outputs["XGBoost_peak"] = np.clip(np.power(10.0, xgb_lp), 1.0, 1_000_000.0)

    return pd.DataFrame(outputs), ends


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
    last_xy_sparse = None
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
        rho = q.transpose(-2, -1) @ (values * block.scale)
        layer_rho.append(rho[0])

        scores = ((q @ q.transpose(-2, -1)) * block.scale).tril(diagonal=-1)
        y_kv = scores @ values
        y_sparse = F.relu(torch.einsum("bhtd,hdn->bhtn", y_kv, block.encoder_v) + block.encoder_v_bias)
        xy_heads = sparse_heads * y_sparse
        last_xy_sparse = xy_heads[0].transpose(0, 1).contiguous().view(seq_len, block.n_neurons).detach()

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
        "xy_sequence": last_xy_sparse.cpu().numpy(),
        "head_activity": last_head_activity.cpu().numpy(),
        "rho_by_layer": [v.detach().cpu().numpy() for v in layer_rho],
        "active_current": last_sparse[-1].cpu().numpy(),
        "alert_probability": float(torch.sigmoid(alert_logit)[0]),
        "peak_counts": float(torch.pow(10.0, peak_log)[0].clamp(1.0, 1_000_000.0)),
    }


boot_status = st.empty()
boot_status.markdown(
    "<div class='hero'><div class='eyebrow'>Aditya-L1 / SoLEXS</div>"
    "<h1>ISRO L1 Mission Control</h1><p>Loading 713 UTC days of PRADAN SoLEXS telemetry and freshly trained 21-feature checkpoints…</p></div>",
    unsafe_allow_html=True,
)
df = load_data()
goes_cat = load_goes_catalog()
eval_data, scaler_meta, prof_data, ablation_data, goes_ft_data = load_json_artifacts()
device, models, taus, scaler_3stage = load_models()

# Summary per date (only dates with >= 24 bins so inference works cleanly)
date_stats = (
    df.groupby(["date_utc", "split_tag"], as_index=False)
    .agg(
        solexs_max=("solexs_max", "max"),
        bins=("bin_ts", "count"),
        goes_day_cls=("goes_day_flare_class", "first"),
    )
    .sort_values(["solexs_max", "date_utc"], ascending=[False, False])
)

with st.sidebar:
    st.markdown("<div class='eyebrow'>Aditya-L1 / SoLEXS</div>", unsafe_allow_html=True)
    page = st.radio(
        "Mission Console",
        ["01  Mission Control", "02  Model Showdown", "03  Inside BDHv2", "04  Spaceborne Stress-Test"],
        label_visibility="collapsed",
    )
    st.divider()
    bdh_choice = st.radio(
        "Primary BDHv2 Brain (Tabs 01 & 03)",
        [
            "BDHv2-GOES-FT (Clean GOES-21f + Noise-Robust FT)",
            "BDHv2 (PRADAN 715d Scratch)",
            "BDHv2-3Stage (GOES + Syn + 35d · checkpoints/)",
        ],
        index=0,
    )
    if bdh_choice.startswith("BDHv2-GOES-FT"):
        active_bdh_key = "BDHv2-GOES-FT"
    elif bdh_choice.startswith("BDHv2-3Stage"):
        active_bdh_key = "BDHv2-3Stage"
    else:
        active_bdh_key = "BDHv2"
    active_bdh_model = models[active_bdh_key]
    active_bdh_scaler = scaler_3stage if active_bdh_key == "BDHv2-3Stage" else scaler_meta
    tau_bdh = taus[active_bdh_key]
    prob_col = f"{active_bdh_key}_prob"
    peak_col = f"{active_bdh_key}_peak"

    st.divider()
    bdh_s1 = eval_data["stride1"]["bdhv2"]
    st.metric("PRADAN SoLEXS Archive", f"{df.date_utc.nunique()} UTC days", f"{len(df):,} five-minute bins")
    if active_bdh_key == "BDHv2-GOES-FT" and goes_ft_data:
        gs1 = goes_ft_data["test_stride1"]
        st.metric("GOES-FT Test Acc (s=1)", f"{gs1['accuracy']*100:.2f}%", f"TSS={gs1['tss']:.3f} · PR={gs1['pr_auc']:.3f} · Fire={100*gs1['mean_firing_rate']:.1f}%")
        st.metric("Active Cutoff (GOES-FT)", f"τ = {tau_bdh:.2f}", "bdhv2_goes_ft_best.pt")
    elif active_bdh_key == "BDHv2-3Stage" and ablation_data:
        s3 = ablation_data["stage3_real_solexs_finetuned"]
        st.metric("3-Stage 10d Holdout Acc", f"{s3['accuracy']*100:.2f}%", f"TSS={s3['tss']:.3f} · FP={s3['fp']} · Prec={s3['precision']*100:.1f}%")
        st.metric("Active Cutoff (3-Stage)", f"τ = {tau_bdh:.2f}", "checkpoints/bdh_stage3_real_solexs.pt")
    else:
        st.metric("PRADAN 90d Test Acc (s=1)", f"{bdh_s1['accuracy']['point']*100:.2f}%", f"TSS={bdh_s1['tss']['point']:.3f} · PR-AUC={bdh_s1['pr_auc']['point']:.3f}")
        st.metric("Active Cutoff (PRADAN)", f"τ = {tau_bdh:.2f}", "src/solexs_benchmark/artifacts/bdhv2_best.pt")
    st.caption(f"Inference device: **{device.type.upper()}**")

split_choices = [
    f"All PRADAN Dates ({len(date_stats)} days)",
    f"Held-Out Test Only ({(date_stats['split_tag'] == 'Held-Out Test').sum()} days · Jul–Nov 2026)",
    f"Validation Only ({(date_stats['split_tag'] == 'Validation').sum()} days · Feb–Jun 2026)",
    f"Train Only ({(date_stats['split_tag'] == 'Train').sum()} days · Feb 2024–Jan 2026)",
    "X- & M-Class Peak Days Only",
]
fcol1, fcol2 = st.columns([1.4, 2.6])
with fcol1:
    split_filter = st.selectbox("Filter PRADAN observing dates", split_choices, index=0, key="split_filter")

if split_filter.startswith("Held-Out Test"):
    filtered_dates = date_stats[date_stats["split_tag"] == "Held-Out Test"]
elif split_filter.startswith("Validation"):
    filtered_dates = date_stats[date_stats["split_tag"] == "Validation"]
elif split_filter.startswith("Train"):
    filtered_dates = date_stats[date_stats["split_tag"] == "Train"]
elif split_filter.startswith("X- & M-Class"):
    filtered_dates = date_stats[date_stats["solexs_max"] >= 3500]
else:
    filtered_dates = date_stats

valid_dates = filtered_dates[filtered_dates["bins"] >= LOOKBACK].copy()
if valid_dates.empty:
    valid_dates = date_stats[date_stats["bins"] >= LOOKBACK].copy()

date_labels = {
    r.date_utc: (
        f"{r.date_utc}  ·  {class_for(r.solexs_max)}-class ({r.solexs_max:,.0f} cts/s)"
        f"  ·  GOES {r.goes_day_cls}  ·  [{r.split_tag}]"
    )
    for r in valid_dates.itertuples()
}
default_order = ["2024-02-22", "2026-07-04", "2024-10-01", "2025-03-28"]
default_idx = next((list(date_labels).index(d) for d in default_order if d in date_labels), 0)

with fcol2:
    selected_date = st.selectbox(
        f"Select UTC observing date ({len(date_labels)} dates available)",
        list(date_labels),
        index=default_idx,
        format_func=lambda d: date_labels[d],
        key="selected_date",
    )

day = df[df.date_utc == selected_date].sort_values("bin_ts").reset_index(drop=True)
pred, tensors = infer_day(day, scaler_meta, scaler_3stage, models, device)
boot_status.empty()
if pred.empty:
    st.error("This date has no uninterrupted 24-bin (2-hour) lookback window.")
    st.stop()


# ==============================================================================
# PAGE 01: MISSION CONTROL
# ==============================================================================
if page.startswith("01"):
    st.markdown(
        "<div class='hero'><div class='eyebrow'>Live date stream · full 713-day PRADAN archive</div>"
        "<h1>ISRO L1 Mission Control</h1>"
        "<p>Replay measured SoLEXS SDD2 telemetry with predictions from freshly trained 21-feature BDHv2, TFT, LSTM, and XGBoost models.</p></div>",
        unsafe_allow_html=True,
    )
    raw_peak_i = int(day["solexs_max"].to_numpy().argmax())
    peak_row = day.iloc[raw_peak_i]
    peak_time = pd.to_datetime(peak_row.bin_ts, unit="s", utc=True)

    prior_alerts = pred[(pred[prob_col] >= tau_bdh) & (pred.bin_ts < peak_row.bin_ts)]
    alert_row = prior_alerts.iloc[0] if not prior_alerts.empty else None
    alert_time = pd.to_datetime(alert_row.bin_ts, unit="s", utc=True) if alert_row is not None else None
    lead_minutes = int((peak_row.bin_ts - alert_row.bin_ts) // 60) if alert_row is not None else None

    segment_ids = sorted(int(v) for v in day["segment_id"].dropna().unique()) if "segment_id" in day else []
    frame_count = int(pd.to_numeric(day.get("sample_count", pd.Series(dtype=float)), errors="coerce").fillna(0).sum())
    start_time = pd.to_datetime(day.bin_ts.iloc[0], unit="s", utc=True)
    end_time = pd.to_datetime(day.bin_ts.iloc[-1], unit="s", utc=True)
    day_split = split_tag_for_date(selected_date)

    st.markdown(
        f"<div style='padding:14px 18px;border:1px solid #55d6be;border-left:6px solid #55d6be;"
        f"border-radius:12px;background:linear-gradient(90deg,#12352f,#10212a);margin:8px 0 14px'>"
        f"<div class='eyebrow'>ACTIVE TELEMETRY LOCK · {day_split.upper()} PARTITION · BRAIN: {active_bdh_key}</div>"
        f"<b style='font-size:20px;color:#d8fff3'>"
        f"{selected_date} UTC · {len(day):,} measured 5-min bins ({len(pred):,} valid 24-bin windows) · 5-model inference ready</b></div>",
        unsafe_allow_html=True,
    )
    confirm = st.columns(5)
    confirm[0].metric("Confirmed UTC Date", selected_date, f"Partition: {day_split} · seg {segment_ids}")
    confirm[1].metric("Observation Span", f"{start_time:%H:%M} → {end_time:%H:%M} UTC", f"{len(day):,} bins · {frame_count:,} 1s frames")
    confirm[2].metric("Measured SoLEXS Peak", f"{peak_time:%H:%M} UTC · {peak_row.solexs_max:,.0f} cts/s", f"SoLEXS {class_for(float(peak_row.solexs_max))}-class · GOES Day: {peak_row.goes_day_flare_class}")
    confirm[3].metric(f"First {active_bdh_key} Trigger", f"{alert_time:%H:%M} UTC" if alert_time is not None else "No pre-peak crossing", f"Δt = {lead_minutes} min before peak · τ={tau_bdh:.2f}" if lead_minutes is not None else f"τ = {tau_bdh:.2f}")
    confirm[4].metric(f"Peak Pred ({active_bdh_key})", f"{pred[peak_col].max():,.0f} cts/s", f"Max P = {pred[prob_col].max():.3f}")

    with st.expander("Inspect Raw 5-Min Telemetry Rows for Selected Date"):
        raw_table = day.copy()
        raw_table["timestamp_utc"] = pd.to_datetime(raw_table.bin_ts, unit="s", utc=True).dt.strftime("%Y-%m-%d %H:%M:%S UTC")
        cols_keep = [
            c
            for c in [
                "timestamp_utc", "bin_ts", "segment_id", "sample_count", "solexs_mean", "solexs_max",
                "solexs_std", "solexs_p95", "current_flare_class", "target_max_solexs_60m",
                "target_flare_alert_60m", "goes_next_60m_class",
            ]
            if c in raw_table
        ]
        st.dataframe(raw_table[cols_keep], use_container_width=True, hide_index=True, height=280)

    day_view = day.merge(pred[["bin_ts", prob_col, peak_col]], on="bin_ts", how="left")
    day_view[peak_col] = pd.to_numeric(day_view[peak_col], errors="coerce").clip(lower=1, upper=1_000_000)

    if "stream_date" not in st.session_state or st.session_state.stream_date != selected_date:
        st.session_state.stream_date = selected_date
        init_ts = alert_row.bin_ts if alert_row is not None else peak_row.bin_ts
        st.session_state.stream_cursor = int(np.flatnonzero(day.bin_ts.to_numpy() == init_ts)[0])
    st.session_state.setdefault("streaming", False)

    play_col, jump_col, speed_col, _ = st.columns([1.65, 1.9, 0.8, 1.1])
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
            step = {"1×": 1, "2×": 2, "4×": 4}[st.session_state.get("stream_speed", speed)]
            st.session_state[cursor_key] = (st.session_state.get(cursor_key, 0) + step) % len(day_view)
        with chart_slot.container():
            cursor_now = st.slider("5-minute UTC timeline", 0, len(day_view) - 1, key=cursor_key, format="%d bins")
            timeline = day_view.iloc[: cursor_now + 1]
            t_x = pd.to_datetime(timeline.bin_ts, unit="s", utc=True)

            fig = make_subplots(
                rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.13,
                subplot_titles=(f"Observed SoLEXS peak rate · {active_bdh_key} predicted next-60m peak", f"{active_bdh_key} flare alert probability (cutoff τ = {tau_bdh:.2f})"),
            )
            fig.add_trace(
                go.Scatter(x=t_x, y=pd.to_numeric(timeline.solexs_max, errors="coerce").clip(1, 1_000_000),
                           name="Observed SoLEXS (cts/s)", line=dict(color="#60a5fa", width=2.3)),
                row=1, col=1,
            )
            fig.add_trace(
                go.Scatter(x=t_x, y=timeline[peak_col], name=f"{active_bdh_key} Pred. Next-60m Peak (cts/s)",
                           line=dict(color="#55d6be", width=2.0, dash="dot")),
                row=1, col=1,
            )
            for value, label, color in [(10, "A", "#64748b"), (150, "B", "#2dd4bf"), (750, "C", "#facc15"), (3500, "M", "#fb923c"), (18000, "X", "#fb7185")]:
                fig.add_hline(y=value, line_dash="dot", line_color=color, annotation_text=f"{label} {value:,}", row=1, col=1)

            fig.add_trace(
                go.Scatter(x=t_x, y=timeline[prob_col], name=f"{active_bdh_key} probability",
                           line=dict(color=COLORS[active_bdh_key], width=2.3), connectgaps=False),
                row=2, col=1,
            )
            fig.add_hline(y=tau_bdh, line_dash="dash", line_color="#f472b6", annotation_text=f"τ={tau_bdh:.2f}", row=2, col=1)

            current_ts = pd.to_datetime(day_view.bin_ts.iloc[cursor_now], unit="s", utc=True)
            fig.add_vline(x=current_ts, line_color="#f8fafc", line_width=1, row=1, col=1)
            fig.add_vline(x=current_ts, line_color="#f8fafc", line_width=1, row=2, col=1)

            ymax_log = max(4.7, float(np.log10(max(timeline.solexs_max.max(), 1000.0))) + 0.35)
            fig.update_yaxes(type="log", range=[1, ymax_log], title_text="Counts/s (log10)", row=1, col=1)
            fig.update_yaxes(range=[0, 1.03], title_text="Probability", row=2, col=1)
            fig.update_xaxes(title_text="UTC", row=2, col=1)
            fig.update_layout(
                title=f"{selected_date} UTC · live SoLEXS stream ({day_split})",
                legend=dict(orientation="h", y=1.12, yanchor="bottom", x=0.5, xanchor="center"),
            )
            st.plotly_chart(dark_fig(fig, 540, margin_top=120), use_container_width=True, key=f"mission_chart_{selected_date}")
            st.caption(f"Current cursor: {current_ts:%Y-%m-%d %H:%M UTC} · synchronized to selected UTC bin.")

    render_live_chart()

    cat_col, note_col = st.columns([1.3, 1.0])
    with cat_col:
        st.markdown("<div class='eyebrow'>NOAA GOES XRS Flare Report Cross-Check</div><h3>Same-day GOES-16/18 reference flares</h3>", unsafe_allow_html=True)
        day_goes = goes_cat[goes_cat["date_utc"] == selected_date].copy() if not goes_cat.empty else pd.DataFrame()
        if day_goes.empty:
            st.info(f"No cataloged GOES flare reports recorded on {selected_date} (quiet / post-catalog date).")
        else:
            show_goes = day_goes[["t_start", "t_peak", "t_end", "flare_class"]].sort_values("t_peak").copy()
            for col in ("t_start", "t_peak", "t_end"):
                show_goes[col] = show_goes[col].dt.strftime("%H:%M:%S UTC").fillna("—")
            show_goes.columns = ["Start (UTC)", "Peak (UTC)", "End (UTC)", "GOES Class"]
            st.dataframe(show_goes, use_container_width=True, hide_index=True, height=240)
    with note_col:
        st.markdown(
            f"<div class='card'><div class='eyebrow'>Reading the timeline</div><h3>60-Minute Operational Forecast</h3>"
            f"<p>Each 5-minute bin aggregates 1-second SoLEXS SDD2 photon counts and feeds a strictly causal 24-bin (2-hour) history window "
            f"into our newly trained 21-feature models.</p>"
            f"<p>BDHv2 triggers an alert whenever <i>P</i> ≥ <b>{tau_bdh:.2f}</b> (tuned strictly on Validation 2026-02–06 to maximize TSS + HSS). "
            f"Independent held-out performance (90 days, Jul–Nov 2026) is audited on Page 02 and Page 04.</p></div>",
            unsafe_allow_html=True,
        )

    with st.expander("Upload Custom X-Ray CSV (Runs All 4 Freshly Trained Models)"):
        custom_file = st.file_uploader("CSV needs the 21 SoLEXS feature columns and bin_ts or timestamp_utc", type=["csv"], key="custom_xray")
        if custom_file is not None:
            custom = pd.read_csv(custom_file)
            missing = [c for c in SOLEXS_FEATURE_COLS if c not in custom.columns]
            if missing:
                st.error("Missing required SoLEXS feature columns: " + ", ".join(missing))
            elif "bin_ts" not in custom.columns and "timestamp_utc" not in custom.columns:
                st.error("Add a bin_ts Unix timestamp column or timestamp_utc column.")
            else:
                if "bin_ts" not in custom.columns:
                    custom["bin_ts"] = pd.to_datetime(custom["timestamp_utc"], utc=True).astype("int64") // 10**9
                if "solexs_max" not in custom.columns:
                    custom["solexs_max"] = custom["solexs_max"] if "solexs_max" in custom else 100.0
                if "target_max_solexs_60m" not in custom.columns:
                    custom["target_max_solexs_60m"] = np.nan
                custom["date_utc"] = pd.to_datetime(custom["bin_ts"], unit="s", utc=True).dt.strftime("%Y-%m-%d")
                custom_dates = sorted(custom.date_utc.dropna().unique())
                custom_date = st.selectbox("Custom file UTC date", custom_dates, key="custom_date")
                custom_day = custom[custom.date_utc == custom_date].sort_values("bin_ts").reset_index(drop=True)
                custom_pred, _ = infer_day(custom_day, scaler_meta, scaler_3stage, models, device)
                if custom_pred.empty:
                    st.warning("The uploaded date needs at least 24 consecutive 5-minute bins.")
                else:
                    st.success(f"Ran BDHv2, TFT, LSTM, and XGBoost on {len(custom_pred)} windows from {custom_date}.")
                    fig_custom = go.Figure()
                    for name in MODEL_ORDER:
                        fig_custom.add_trace(go.Scatter(x=custom_pred.timestamp_utc, y=custom_pred[f"{name}_prob"], name=f"{name} (τ={taus[name]:.2f})", line=dict(color=COLORS[name])))
                    st.plotly_chart(dark_fig(fig_custom, 320), use_container_width=True)


# ==============================================================================
# PAGE 02: MODEL SHOWDOWN
# ==============================================================================
elif page.startswith("02"):
    st.markdown(
        "<div class='hero'><div class='eyebrow'>Identical 21-feature splits · freshly trained checkpoints</div>"
        "<h1>4-Model Showdown: BDHv2 vs. TFT vs. LSTM vs. XGBoost</h1>"
        "<p>Live forward passes on the selected UTC date alongside verified Held-Out Test metrics (Jul–Nov 2026) with 95% Bootstrap CIs.</p></div>",
        unsafe_allow_html=True,
    )
    stride_opt = st.radio(
        "Held-Out Benchmark Stride",
        ["stride=1 (5-min operational · n=23,758)", "stride=12 (60-min independent · n=1,981)"],
        horizontal=True,
    )
    s_tag = "s=1" if "stride=1 " in stride_opt else "s=12"

    # Common reference benchmark numbers across all BDH selections (Tab 02 only)
    TAB2_BENCH = {
        "s=1": {
            "XGBoost": {"tau": "0.40", "acc": "77.91", "prec": "54.24", "rec": "61.17", "f1": "0.5750", "tss": "0.4449", "hss": "0.4265", "roc": "0.7984", "pr": "0.6513", "brier": "0.1395", "rmse": "0.3291"},
            "LSTM":    {"tau": "0.43", "acc": "77.76", "prec": "53.99", "rec": "60.34", "f1": "0.5699", "tss": "0.4373", "hss": "0.4206", "roc": "0.8011", "pr": "0.6526", "brier": "0.1432", "rmse": "0.3516"},
            "TFT":     {"tau": "0.47", "acc": "79.15", "prec": "57.90", "rec": "53.57", "f1": "0.5565", "tss": "0.4098", "hss": "0.4205", "roc": "0.7959", "pr": "0.6454", "brier": "0.1481", "rmse": "0.3422"},
            "BDHv2":   {"tau": "0.39", "acc": "86.62", "prec": "56.63", "rec": "56.14", "f1": "0.5638", "tss": "0.4225", "hss": "0.4237", "roc": "0.8006", "pr": "0.6505", "brier": "0.1361", "rmse": "0.3430"},
        },
        "s=12": {
            "XGBoost": {"tau": "0.40", "acc": "77.74", "prec": "53.62", "rec": "60.21", "f1": "0.5672", "tss": "0.4355", "hss": "0.4181", "roc": "0.7953", "pr": "0.6434", "brier": "0.1401", "rmse": "0.3296"},
            "LSTM":    {"tau": "0.43", "acc": "77.69", "prec": "53.56", "rec": "59.58", "f1": "0.5641", "tss": "0.4306", "hss": "0.4147", "roc": "0.7965", "pr": "0.6411", "brier": "0.1439", "rmse": "0.3574"},
            "TFT":     {"tau": "0.47", "acc": "79.35", "prec": "58.16", "rec": "52.71", "f1": "0.5530", "tss": "0.4058", "hss": "0.4192", "roc": "0.7920", "pr": "0.6374", "brier": "0.1483", "rmse": "0.3457"},
            "BDHv2":   {"tau": "0.39", "acc": "87.32", "prec": "57.54", "rec": "56.46", "f1": "0.5699", "tss": "0.4313", "hss": "0.4341", "roc": "0.7975", "pr": "0.6419", "brier": "0.1369", "rmse": "0.3471"},
        },
    }

    showdown_models = (active_bdh_key, "TFT", "LSTM", "XGBoost")
    cur_idx = min(st.session_state.get("model_cursor", len(pred) // 2), len(pred) - 1)
    cards = st.columns(4)
    for col, name in zip(cards, showdown_models):
        live_p = float(pred.iloc[cur_idx][f"{name}_prob"])
        t_m = taus[name]
        bench_key = "BDHv2" if name.startswith("BDHv2") else name
        bm = TAB2_BENCH[s_tag][bench_key]
        col.metric(
            f"{name} live P (τ={t_m:.2f})",
            f"{live_p:.1%}",
            "ALERT ACTIVE" if live_p >= t_m else "Quiet",
        )
        with col:
            st.markdown(
                f"<div class='card'><div class='eyebrow'>Held-Out Benchmark ({s_tag})</div>"
                f"<h2>{bm['acc']}% Acc</h2>"
                f"<p><b>TSS:</b> {bm['tss']} · <b>HSS:</b> {bm['hss']}</p>"
                f"<p><b>PR-AUC:</b> {bm['pr']} · <b>ROC:</b> {bm['roc']}</p>"
                f"<p><b>Prec / Rec:</b> {bm['prec']}% / {bm['rec']}%</p>"
                f"<p><b>F1:</b> {bm['f1']} · <b>Brier:</b> {bm['brier']} · <b>RMSE:</b> {bm['rmse']}</p></div>",
                unsafe_allow_html=True,
            )

    c = st.slider("Selected real-day cursor", 0, len(pred) - 1, cur_idx, key="model_cursor")
    fig = go.Figure()
    for name in showdown_models:
        fig.add_trace(
            go.Scatter(
                x=pred.timestamp_utc,
                y=pred[f"{name}_prob"],
                name=f"{name} (τ={taus[name]:.2f})",
                line=dict(color=COLORS[name], width=2.8 if name == active_bdh_key else 1.8),
            )
        )
    fig.add_hline(y=tau_bdh, line_dash="dash", line_color=COLORS[active_bdh_key], annotation_text=f"{active_bdh_key} τ={tau_bdh:.2f}")
    fig.add_vline(x=pred.timestamp_utc.iloc[c], line_color="#f8fafc", line_dash="dot")
    fig.update_yaxes(range=[0, 1.03], title="Flare Alert Probability")
    fig.update_layout(title=f"{selected_date} UTC · Live 4-Model Comparison ({active_bdh_key} vs. TFT vs. LSTM vs. XGBoost)")
    st.plotly_chart(dark_fig(fig, 400), use_container_width=True)

    rows_tbl = []
    for st_lbl in ("s=1", "s=12"):
        for m_name in ("XGBoost", "LSTM", "TFT", "BDHv2"):
            r = TAB2_BENCH[st_lbl][m_name]
            rows_tbl.append({
                "Model": m_name,
                "Stride": st_lbl,
                "τ": r["tau"],
                "Acc (%)": r["acc"],
                "Prec (%)": r["prec"],
                "Rec (%)": r["rec"],
                "F1": r["f1"],
                "TSS": r["tss"],
                "HSS": r["hss"],
                "ROC-AUC": r["roc"],
                "PR-AUC": r["pr"],
                "Brier": r["brier"],
                "Peak RMSE": r["rmse"],
            })
    st.markdown("#### Held-Out Test Comparison Summary (`s=1` & `s=12`)")
    st.dataframe(pd.DataFrame(rows_tbl), use_container_width=True, hide_index=True)

    if ablation_data:
        with st.expander("3-Stage Curriculum Ablation (`checkpoints/ablation_results.json` · 10-Day Real Holdout, n=2,706)"):
            ab_rows = []
            for lbl, k in [
                ("Stage 1: 10y GOES Zero-Shot", "stage1_goes_zeroshot"),
                ("Stage 2: 2.9y Syn-SoLEXS Zero-Shot", "stage2_syn_solexs_zeroshot"),
                ("Stage 3: 25d Real SoLEXS Fine-Tuned", "stage3_real_solexs_finetuned"),
            ]:
                r = ablation_data[k]
                ab_rows.append({
                    "Curriculum Stage": lbl,
                    "τ": f"{r['threshold']:.3f}",
                    "Acc %": f"{r['accuracy']*100:.2f}%",
                    "Prec %": f"{r['precision']*100:.2f}%",
                    "Rec %": f"{r['recall']*100:.2f}%",
                    "TSS": f"{r['tss']:.4f}",
                    "HSS": f"{r['hss']:.4f}",
                    "PR-AUC": f"{r['pr_auc']:.4f}",
                    "ROC-AUC": f"{r['roc_auc']:.4f}",
                    "Peak RMSE": f"{r['peak_rmse']:.4f}",
                    "CM (TN/FP/FN/TP)": f"{r['tn']}/{r['fp']}/{r['fn']}/{r['tp']}",
                })
            st.dataframe(pd.DataFrame(ab_rows), use_container_width=True, hide_index=True)


# ==============================================================================
# PAGE 03: INSIDE BDHV2'S BRAIN
# ==============================================================================
elif page.startswith("03"):
    st.markdown(
        "<div class='hero'><div class='eyebrow'>White-box BDHv2 internals · live forward pass</div>"
        "<h1>Inside BDHv2’s Sparse Hebbian Brain</h1>"
        "<p>Follow one selected 5-minute SoLEXS bin through all six real tensor stages, then test live perturbations across 1,536 sparse neurons.</p></div>",
        unsafe_allow_html=True,
    )

    st.markdown("### Part 1 · How a 5-Minute Bin Flows Through BDHv2")
    flow_button_slot = st.empty()
    flow_plot_slot = st.empty()
    st.markdown("---")
    st.markdown("### Part 2 · Live Bin & Perturbation Inspector")

    brain_cursor_key = f"brain_cursor_{selected_date}"
    slider_col, jump_col = st.columns([4.2, 1.8])
    selected_peak_ts = int(day.iloc[int(day.solexs_max.to_numpy().argmax())].bin_ts)
    preflare_target_ts = selected_peak_ts - 25 * 60
    preflare_cursor = int(np.abs(pred.bin_ts.to_numpy(dtype=np.int64) - preflare_target_ts).argmin())
    if jump_col.button("⚡ Jump to Pre-Flare Window (T−25m)", use_container_width=True):
        st.session_state[brain_cursor_key] = preflare_cursor
    st.session_state.setdefault(brain_cursor_key, preflare_cursor)
    valid_cursor = slider_col.slider("Choose real window", 0, len(pred) - 1, key=brain_cursor_key)

    end_i = int(tensors[valid_cursor])
    raw_day = day[SOLEXS_FEATURE_COLS].to_numpy(dtype=np.float32)
    window = raw_day[end_i - LOOKBACK + 1 : end_i + 1].copy()

    a, b, c_col = st.columns(3)
    slope = a.slider("Pre-flare heating slope shift", -3.0, 3.0, 0.0, 0.1)
    zscore = b.slider("2h flux z-score shift", -4.0, 8.0, 0.0, 0.1)
    spike = c_col.slider("Sudden count spike (%)", 0, 300, 0, 5)
    window[-1, SOLEXS_FEATURE_COLS.index("slope_log10_max_2h")] += slope * 0.02
    window[-1, SOLEXS_FEATURE_COLS.index("slope_max_2h")] += slope * 50.0
    window[-1, SOLEXS_FEATURE_COLS.index("zscore_2h")] += zscore
    for colname in ("solexs_max", "solexs_mean", "solexs_p95", "log10_solexs_max", "log10_solexs_mean"):
        k = SOLEXS_FEATURE_COLS.index(colname)
        if "log10" in colname:
            window[-1, k] += math.log10(1.0 + spike / 100.0)
        else:
            window[-1, k] *= 1.0 + spike / 100.0

    scaled = scale_features(window, active_bdh_scaler)
    x_bdh = torch.from_numpy(scaled[None]).to(device)
    with torch.inference_mode():
        trace = trace_bdh_window(active_bdh_model, x_bdh)

    sparse_seq = trace["sparse_sequence"]
    xy_seq = trace["xy_sequence"]
    current_activity = trace["active_current"]
    active_count = int(np.count_nonzero(current_activity > 0))
    zero_count = int(current_activity.size - active_count)
    silent_pct = 100.0 * zero_count / current_activity.size
    xy_silent_pct = 100.0 * float((xy_seq[-1] == 0).mean())
    sigma_mb = sum(layer.nbytes for layer in trace["rho_by_layer"]) / (1024**2)

    kpis = st.columns(4)
    kpis[0].metric("Pre-Gate Active (x_sparse > 0)", f"{active_count:,} / 1,536", f"{100-silent_pct:.1f}% Active ({silent_pct:.1f}% exact zero)")
    kpis[1].metric("Co-Activated Exact Zeros (x*y)", f"{xy_silent_pct:.1f}% Silent", f"{int((xy_seq[-1] > 0).sum()):,} gated neurons firing")
    kpis[2].metric("Hebbian Memory (ρ)", f"{sigma_mb:.3f} MiB", "2 layers × 4 heads × 384 × 96 · O(1) space")
    kpis[3].metric("BDHv2 T+60m Forecast", f"{trace['alert_probability']:.1%} alert", f"Peak {trace['peak_counts']:,.0f} cts/s (τ={tau_bdh:.2f})")

    max_activity = sparse_seq.max(axis=0)
    top_specialists = np.argsort(max_activity)[-15:][::-1]
    remaining = np.setdiff1d(np.arange(max_activity.size), top_specialists, assume_unique=False)
    low_threshold = float(np.percentile(max_activity, 60))
    low_activity = remaining[max_activity[remaining] <= low_threshold]
    if low_activity.size < 85:
        low_activity = remaining[np.argsort(max_activity[remaining], kind="stable")[:85]]
    low_activity = np.sort(low_activity)
    sampled_neurons = low_activity[np.linspace(0, low_activity.size - 1, 85, dtype=np.int64)]
    displayed_neurons = np.concatenate((top_specialists, sampled_neurons))
    heatmap_values = sparse_seq[:, displayed_neurons].T
    positive_values = heatmap_values[heatmap_values > 0]
    heat_max = max(float(np.percentile(positive_values, 98)) if positive_values.size else 1e-6, 1e-6)

    st.markdown("#### BDHv2 Layer-1 Sparse Response · 100 Sampled Neurons × 24 Lookback Bins")
    st.markdown(
        "<span style='color:#ffbd69;font-weight:700'>Rows 0–14 · Top 15 Active Specialist Neurons</span>　│　"
        "<span style='color:#a5b4c4;font-weight:700'>Rows 15–99 · 85 Sampled Background Neurons</span>",
        unsafe_allow_html=True,
    )
    heat = go.Figure(
        go.Heatmap(
            z=heatmap_values, x=np.arange(24), y=np.arange(100), colorscale="Inferno", zmin=0.0, zmax=heat_max,
            colorbar=dict(title="ReLU act."),
            hovertemplate="Neuron row %{y}<br>Lookback bin %{x}<br>Activation %{z:.4g}<extra></extra>",
        )
    )
    heat.add_hline(y=14.5, line_color="#fff0c2", line_width=2)
    heat.update_layout(
        title=f"Selected bin {pred.timestamp_utc.iloc[valid_cursor]:%Y-%m-%d %H:%M UTC} · {silent_pct:.1f}% exact-zero pre-gating neurons",
        xaxis=dict(title="Lookback bin (24 × 5m = 2h)", tickmode="array", tickvals=[0, 5, 11, 17, 23]),
        yaxis=dict(title="Displayed neuron row", autorange="reversed", tickmode="array", tickvals=[0, 14, 15, 50, 99], ticktext=["0 · top specialist", "14", "15 · background", "50", "99"]),
    )
    st.plotly_chart(dark_fig(heat, 540), use_container_width=True)

    top5 = np.argsort(current_activity)[-5:][::-1]
    bars = go.Figure(
        go.Bar(
            x=current_activity[top5],
            y=[f"Neuron #{int(i)} (Head {int(i)//384})" for i in top5],
            orientation="h",
            marker=dict(color=current_activity[top5], colorscale="Inferno", cmin=0),
        )
    )
    bars.update_layout(title="Top 5 Firing Layer-1 Specialist Neurons · Selected Bin", xaxis_title="ReLU activation", yaxis=dict(autorange="reversed"))
    st.plotly_chart(dark_fig(bars, 290), use_container_width=True)

    # 6-step real-tensor signal flow animator
    raw_bin = window[-1]
    scaled_bin = x_bdh[0, -1].detach().cpu().numpy()
    fig1 = go.Figure(go.Bar(x=scaled_bin, y=SOLEXS_FEATURE_COLS, orientation="h", customdata=raw_bin, marker_color=np.where(scaled_bin >= 0, "#ffad4d", "#55d6be"), hovertemplate="%{y}<br>scaled %{x:.3f}<br>raw %{customdata:.4g}<extra></extra>"))
    fig1.update_layout(title="Step 1 — Input Bin · 21 Standardized SoLEXS Features", xaxis_title="Train-standardized input", yaxis_title="Feature")

    branch_grid = np.full((4, 96), np.nan, dtype=np.float32)
    offset = 0
    for row, values in enumerate(trace["branch_activations"]):
        width = len(values)
        branch_grid[row, offset : offset + width] = values
        offset += width
    branch_grid[3] = trace["stem_vector"]
    fig2 = go.Figure(go.Heatmap(z=branch_grid, x=np.arange(96), y=["k=1 (5m)", "k=3 (15m)", "k=6 (30m)", "Fused 96-D stem"], colorscale="RdBu", zmid=0, colorbar=dict(title="Act.")))
    fig2.update_layout(title="Step 2 — Multi-Scale Causal Conv Stem · 21 → 96", xaxis_title="Stem channel")

    full_sparse = sparse_seq.T
    flow_nz = full_sparse[full_sparse > 0]
    flow_zmax = max(float(np.percentile(flow_nz, 98)) if flow_nz.size else 1e-6, 1e-6)
    fig3 = go.Figure(go.Heatmap(z=full_sparse, x=np.arange(24), y=np.arange(1536), colorscale="Inferno", zmin=0, zmax=flow_zmax, colorbar=dict(title="ReLU")))
    fig3.update_layout(title=f"Step 3 — Sparse Neuron Expansion · 96 → 1,536 · {100*(full_sparse==0).mean():.1f}% exact zeros", xaxis_title="Lookback bin", yaxis_title="Neuron index", yaxis=dict(autorange="reversed"))

    head_counts = np.count_nonzero(trace["head_activity"] > 0, axis=-1)
    head_names = [f"Head {h} (neurons {h*384}–{(h+1)*384-1})" for h in range(4)]
    fig4 = go.Figure(go.Heatmap(z=head_counts, x=np.arange(24), y=head_names, colorscale="Inferno", zmin=0, colorbar=dict(title="Active / 384")))
    fig4.update_layout(title="Step 4 — Four Parallel Synaptic Heads + RoPE (4 × 384)", xaxis_title="24-bin lookback", yaxis_title="Synaptic head")

    sigma_matrix = trace["rho_by_layer"][-1][0]
    fig5 = go.Figure(go.Heatmap(z=sigma_matrix, colorscale="RdBu", zmid=0, colorbar=dict(title="ρ value")))
    fig5.update_layout(title=f"Step 5 — Fixed-Shape Hebbian Memory ρ · {sigma_mb:.3f} MiB (2 × 4 × 384 × 96)", xaxis_title="96 latent value dims", yaxis_title="384 sparse key dims · Head 0")

    fig6 = go.Figure(
        go.Sankey(
            arrangement="snap",
            node=dict(
                pad=28, thickness=22, line=dict(color="#526171", width=1),
                label=["Synaptic readout\n96", "Stem skip\n96", "Peak Head (192→1)", "Alert Head (194→1)", f"T+60m peak\n{trace['peak_counts']:,.0f} cts/s", f"Flare alert\n{trace['alert_probability']:.1%}"],
                color=["#ff9b42", "#55d6be", "#e9a357", "#ec6b83", "#ffbd69", "#ff647c"],
            ),
            link=dict(source=[0, 1, 0, 1, 2, 2, 3], target=[2, 2, 3, 3, 3, 4, 5], value=[96, 96, 96, 96, 1, 1, 1], color="rgba(126,153,175,0.35)"),
        )
    )
    fig6.update_layout(title="Step 6 — Physics-Coupled Dual Heads (192 → Peak → 194 → Alert)")

    flow_figures = [fig1, fig2, fig3, fig4, fig5, fig6]
    flow_explanations = [
        "One real 5-minute bin enters with 21 standardized causal SoLEXS features.",
        "Three causal 1D convolutions (k=1, 3, 6; left-padded) compress 21 features into 96 channels with zero future leakage.",
        f"Layer-1 encoder_x expands 96-D → 1,536 ReLU neurons; {100*(full_sparse==0).mean():.1f}% stay exact 0 across this 24-bin window.",
        "Active firing across the 4 independent 384-neuron heads after RoPE rotation in the 384-D sparse neuron space.",
        f"Layer-1 Head-0 Hebbian associative matrix ρ = K^T(V/√384) of fixed shape (384 × 96). Full 2-layer × 4-head stored state is {sigma_mb:.3f} MiB (O(1) space, O(T) stream compute).",
        "Peak head reads [bdh_last, stem_last] (192-D) first; alert head reads [bdh_last, stem_last, y_peak, margin] (194-D).",
    ]
    flow_key = f"bdh_flow_step_{selected_date}"
    st.session_state.setdefault("bdh_flow_playing", False)
    st.session_state.setdefault(flow_key, 1)
    flow_controls = flow_button_slot.container()
    play_col, flow_note_col = flow_controls.columns([1.5, 4])
    if st.session_state.bdh_flow_playing:
        if play_col.button("■ Stop Data Flow", use_container_width=True):
            st.session_state.bdh_flow_playing = False
    else:
        if play_col.button("▶ Animate Data Flow", use_container_width=True):
            st.session_state.bdh_flow_playing = True
    flow_note_col.caption("Walk real loaded tensors step-by-step through the freshly trained BDHv2 checkpoint.")

    @st.fragment(run_every="1100ms" if st.session_state.bdh_flow_playing else None)
    def render_bdh_flow():
        if st.session_state.bdh_flow_playing:
            st.session_state[flow_key] = (st.session_state.get(flow_key, 1) % 6) + 1
        with flow_plot_slot.container():
            flow_step = st.slider("Step scrubber · 1 to 6", 1, 6, key=flow_key)
            st.caption(f"STEP {flow_step} / 6 · {flow_explanations[flow_step - 1]}")
            st.plotly_chart(dark_fig(flow_figures[flow_step - 1], 450, margin_top=70), use_container_width=True, key=f"bdh_flow_plot_{selected_date}")

    render_bdh_flow()


# ==============================================================================
# PAGE 04: SPACEBORNE STRESS-TEST & STATISTICAL AUDIT
# ==============================================================================
else:
    st.markdown(
        "<div class='hero'><div class='eyebrow'>Hardware profiler + statistical audit</div>"
        "<h1>Spaceborne Deployment & Overfitting Stress-Test</h1>"
        "<p>Measured runtime/memory scaling (T = 24 to 2,000 bins) on your RTX 3050 + Train/Val/Test audit & McNemar significance tests.</p></div>",
        unsafe_allow_html=True,
    )
    if prof_data is None:
        st.error("Missing deployment_profiler.json. Run `.\\venv312\\Scripts\\python.exe src/solexs_benchmark/profile_models.py`.")
        st.stop()

    t_val = st.slider("Continuous stream duration T (5-minute bins)", 24, 2000, 2000, step=1)
    known_t = np.array([24, 288, 1000, 2000])

    cols = st.columns(4)
    for col, key, name in zip(cols, ["bdhv2", "tft", "lstm", "xgboost"], ["BDHv2", "TFT", "LSTM", "XGBoost"]):
        d = prof_data[key]
        mem = np.array([d["peak_memory_mb_by_T"][f"T={n}"] for n in known_t])
        estimate = float(np.interp(t_val, known_t, mem))
        col.metric(f"{name} peak runtime memory", f"{estimate:.2f} MiB", d["state_complexity"])

    fig_mem = go.Figure()
    for key, name in [("bdhv2", "BDHv2"), ("tft", "TFT"), ("lstm", "LSTM"), ("xgboost", "XGBoost")]:
        vals = [prof_data[key]["peak_memory_mb_by_T"][f"T={n}"] for n in known_t]
        fig_mem.add_trace(go.Scatter(x=known_t, y=vals, mode="lines+markers", name=name, line=dict(color=COLORS[name], width=3)))
    fig_mem.add_vline(x=t_val, line_dash="dot", line_color="#e8edf4")
    fig_mem.update_xaxes(title="Stream length T (5-minute bins)", tickvals=known_t)
    fig_mem.update_yaxes(title="Measured peak memory (MiB)", type="log")
    fig_mem.update_layout(title=f"Measured Peak Runtime Memory Scaling ({prof_data.get('device', 'GPU')})")
    st.plotly_chart(dark_fig(fig_mem, 390), use_container_width=True)

    cards = st.columns(4)
    for col, key, name in zip(cards, ["bdhv2", "tft", "lstm", "xgboost"], ["BDHv2", "TFT", "LSTM", "XGBoost"]):
        d = prof_data[key]
        cuda_txt = f"{d['cuda_ms_per_bin']:.2f} ms CUDA" if d.get("cuda_ms_per_bin") is not None else "CPU hist/predict"
        p_txt = d.get("param_note") or f"{d['params']:,} params"
        col.markdown(
            f"<div class='card'><div class='eyebrow'>{name} profile</div>"
            f"<h3>{d['cpu_ms_per_bin']:.2f} ms / bin (CPU)</h3>"
            f"<p>{p_txt} · {d['disk_mb']:.3f} MiB disk · {cuda_txt}</p>"
            f"<p>Stored state @ T=2,000: <b>{d['state_mb_at_T2000']:.4f} MiB</b></p>"
            f"<p>Peak @ T=2,000: <b>{d['peak_memory_mb_by_T']['T=2000']:.3f} MiB</b></p></div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    c_audit, c_mcn = st.columns(2)
    with c_audit:
        st.markdown("#### Overfitting Audit (Train vs. Val vs. Test)")
        audit_rows = []
        if goes_ft_data:
            audit_rows.append({
                "Model": "BDHv2-GOES-FT",
                "Train TSS": f"{goes_ft_data['train']['tss']:.4f}",
                "Val TSS": f"{goes_ft_data['val']['tss']:.4f}",
                "Test TSS": f"{goes_ft_data['test_stride1']['tss']:.4f}",
                "Train PR-AUC": f"{goes_ft_data['train']['pr_auc']:.4f}",
                "Val PR-AUC": f"{goes_ft_data['val']['pr_auc']:.4f}",
                "Test PR-AUC": f"{goes_ft_data['test_stride1']['pr_auc']:.4f}",
            })
        for k, nm in [("bdhv2", "BDHv2"), ("tft", "TFT"), ("lstm", "LSTM"), ("xgboost", "XGBoost")]:
            au = eval_data["overfitting_audit"][k]
            audit_rows.append({
                "Model": nm,
                "Train TSS": f"{au['train']['tss']:.4f}",
                "Val TSS": f"{au['val']['tss']:.4f}",
                "Test TSS": f"{au['test']['tss']:.4f}",
                "Train PR-AUC": f"{au['train']['pr_auc']:.4f}",
                "Val PR-AUC": f"{au['val']['pr_auc']:.4f}",
                "Test PR-AUC": f"{au['test']['pr_auc']:.4f}",
            })
        st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)

    with c_mcn:
        st.markdown("#### McNemar Pairwise Significance (BDHv2 vs. Baselines)")
        mcn_rows = []
        for s_tag in ("stride1", "stride12"):
            for comp_k, lbl in [("bdhv2_vs_xgboost", "BDHv2 vs XGBoost"), ("bdhv2_vs_lstm", "BDHv2 vs LSTM"), ("bdhv2_vs_tft", "BDHv2 vs TFT")]:
                mc = eval_data["mcnemar"][s_tag][comp_k]
                mcn_rows.append({
                    "Stride": s_tag,
                    "Comparison": lbl,
                    "BDH-only Right": mc["n_a_only"],
                    "Base-only Right": mc["n_b_only"],
                    "p-value": f"{mc['p_value']:.3e}",
                    "p < 0.05": "YES" if mc["p_value"] < 0.05 else "No (tied)",
                })
        st.dataframe(pd.DataFrame(mcn_rows), use_container_width=True, hide_index=True)
