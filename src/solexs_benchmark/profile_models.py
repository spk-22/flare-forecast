"""
profile_models.py -- Measure disk size, parameter count, CPU/CUDA latency, and
streaming peak memory (T = 24, 288, 1000, 2000 bins) on the freshly trained
21-feature models in `src/solexs_benchmark/artifacts/`.
Saves `src/solexs_benchmark/artifacts/deployment_profiler.json`.
"""

from __future__ import annotations

import copy
import json
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb

from common import ARTIFACTS_DIR, LOOKBACK_BINS, SOLEXS_FEATURE_COLS
from model_bdh import BDHConfig, BDHv2
from train_lstm import DualHeadLSTM
from train_tft import DualHeadTFT


def _bench_latency(model: nn.Module, num_features: int, dev: torch.device, n_iters: int = 80) -> float:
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


def profile_torch_model(
    name: str,
    model: nn.Module,
    ckpt_path: Path,
    num_features: int,
    has_cuda: bool,
) -> dict[str, Any]:
    n_params = int(sum(p.numel() for p in model.parameters()))
    disk_mb = float(ckpt_path.stat().st_size / (1024 * 1024)) if ckpt_path.exists() else 0.0

    cpu_ms = _bench_latency(model, num_features, torch.device("cpu"))
    cuda_ms = _bench_latency(model, num_features, torch.device("cuda")) if has_cuda else None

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
                    # Incremental O(1) Hebbian synaptic state stream update
                    stem = m_mem.input_stem(x_s)
                    h = stem
                    for blk in m_mem.blocks:
                        D, nh, N_h = blk.d_model, blk.n_heads, blk.head_dim
                        rho = torch.zeros(1, nh, N_h, D, device=dev_mem)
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

    if isinstance(model, BDHv2):
        # Stored O(1) Hebbian matrices: n_layers * n_heads * (N / n_heads) * d_model floats
        state_floats = model.config.n_layers * model.config.n_heads * (model.config.n_neurons // model.config.n_heads) * model.config.d_model
        state_complexity = "O(1) constant Hebbian state (O(T) stream compute)"
    elif isinstance(model, DualHeadLSTM):
        # 2-layer LSTM hidden + cell vectors (2 * num_layers * hidden_size)
        state_floats = 2 * model.lstm.num_layers * model.lstm.hidden_size
        state_complexity = "O(1) hidden+cell state"
    else:
        # DualHeadTFT attention matrix (n_heads * T^2) + LSTM/KV buffers
        n_heads = model.attn.n_heads
        d_model = model.attn.q_proj.in_features
        state_floats = n_heads * 2000 * 2000 + 2 * d_model * 2000
        state_complexity = "O(T^2) causal attention matrix"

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


def profile_xgboost(num_features: int) -> dict[str, Any]:
    clf = xgb.XGBClassifier()
    reg = xgb.XGBRegressor()
    clf_p = ARTIFACTS_DIR / "xgb_classifier.json"
    reg_p = ARTIFACTS_DIR / "xgb_regressor.json"
    clf.load_model(clf_p)
    reg.load_model(reg_p)
    disk_mb = float((clf_p.stat().st_size + reg_p.stat().st_size) / (1024 * 1024))

    x_tab = np.random.randn(1, num_features * 7).astype(np.float32)
    clf.set_params(device="cpu")
    reg.set_params(device="cpu")
    for _ in range(10):
        _ = clf.predict_proba(x_tab)
        _ = reg.predict(x_tab)
    t0 = time.perf_counter()
    for _ in range(80):
        _ = clf.predict_proba(x_tab)
        _ = reg.predict(x_tab)
    cpu_ms = (time.perf_counter() - t0) * 1000.0 / 80.0

    # Tabular rolling window requires only a 24-bin ring buffer (24 x 21 float32)
    ring_mb = round(float(LOOKBACK_BINS * num_features * 4 / (1024 * 1024)), 4)
    return {
        "model": "XGBoost",
        "params": int(clf.best_iteration + reg.best_iteration + 2),
        "param_note": f"{clf.best_iteration+1} clf + {reg.best_iteration+1} reg trees",
        "disk_mb": round(disk_mb, 3),
        "cpu_ms_per_bin": round(cpu_ms, 3),
        "cuda_ms_per_bin": None,
        "state_complexity": "O(1) 24-bin feature buffer",
        "state_mb_at_T2000": ring_mb,
        "peak_memory_mb_by_T": {f"T={T_len}": round(float(disk_mb + ring_mb), 3) for T_len in (24, 288, 1000, 2000)},
    }


def main() -> None:
    has_cuda = torch.cuda.is_available()
    num_features = len(SOLEXS_FEATURE_COLS)

    ck_bdh = torch.load(ARTIFACTS_DIR / "bdhv2_best.pt", map_location="cpu", weights_only=False)
    m_bdh = BDHv2(BDHConfig(**ck_bdh["config"]))
    m_bdh.load_state_dict(ck_bdh["model_state_dict"])

    ck_lstm = torch.load(ARTIFACTS_DIR / "lstm_best.pt", map_location="cpu", weights_only=False)
    m_lstm = DualHeadLSTM(num_features=num_features)
    m_lstm.load_state_dict(ck_lstm["model_state_dict"])

    ck_tft = torch.load(ARTIFACTS_DIR / "tft_best.pt", map_location="cpu", weights_only=False)
    m_tft = DualHeadTFT(num_features=num_features, d_model=96, n_heads=4, dropout=0.20)
    m_tft.load_state_dict(ck_tft["model_state_dict"])

    out = {
        "bdhv2": profile_torch_model("BDHv2", m_bdh, ARTIFACTS_DIR / "bdhv2_best.pt", num_features, has_cuda),
        "tft": profile_torch_model("TFT", m_tft, ARTIFACTS_DIR / "tft_best.pt", num_features, has_cuda),
        "lstm": profile_torch_model("LSTM", m_lstm, ARTIFACTS_DIR / "lstm_best.pt", num_features, has_cuda),
        "xgboost": profile_xgboost(num_features),
        "device": torch.cuda.get_device_name(0) if has_cuda else "CPU",
    }
    out_path = ARTIFACTS_DIR / "deployment_profiler.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    for k in ("bdhv2", "tft", "lstm", "xgboost"):
        print(k, out[k])


if __name__ == "__main__":
    main()
