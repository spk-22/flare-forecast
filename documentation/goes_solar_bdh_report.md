# Solar Flare Forecasting with Pathway's Baby Dragon Hatchling (BDH) on GOES-R Data (2017–2026)

> **Note on Earlier SUIT Work:** All prior Aditya-L1 SUIT models, datasets, metrics, and plots remain preserved untouched in `models/`, `documentation/`, `Sequences/`, and `scripts/` (e.g., `models/bdh_v4.pt`, `documentation/results.md`).

---

## 1. Dataset Ingestion & Vertical Stacking (`data_pipeline.py`)

- **X-ray Flux Inputs (1-minute average NetCDF `.nc`):**
  - `GOES-16`: `2017-02-07 00:00` to `2025-04-06 23:59` (`4,292,640` rows; `97.36%` valid after quality cleaning + `ffill(limit=5)`)
  - `GOES-18`: `2022-06-17 00:00` to `2026-12-01 00:00` (`2,344,321` rows; `97.01%` valid after quality cleaning + `ffill(limit=5)`)
  - Bad quality flags (`xrsa_flag != 0` or `xrsb_flag != 0`) were set to `NaN` and filled only across short gaps (`limit=5` minutes).
- **Flare Catalog (`sci_xrsf-l2-flrpt_geo_s19950103_e20261127_v1-0-1.csv`):**
  - `22,801` flares from `2017-01-01` onward (`15,678` associated with a `noaa_ar` across `1,268` contiguous active region episodes; `7,123` unassociated assigned `noaa_ar = 0`).
- **Zero-Row-Drop Active Region Grouping:**
  - Concurrent active regions receive replicated satellite rows isolated per `(sat_id, noaa_ar, ep_id)`.
  - Quiet-Sun timestamps with no active region receive `noaa_ar = 0`, `ar_lat = 0.0`, `ar_lon = 0.0`.
  - **Total stacked 1-minute rows:** `17,469,288` (`15,525,940` AR rows + `1,943,348` quiet-Sun rows).

### 11 Causal Input Features (computed per `(sat_id, noaa_ar, ep_id)` group)
1. `log_xrsa`: $\log_{10}(\text{clip}(\text{xrsa\_flux}, 10^{-9}, \text{None}))$
2. `log_xrsb`: $\log_{10}(\text{clip}(\text{xrsb\_flux}, 10^{-9}, \text{None}))$
3. `d_log_xrsa`: 1-minute first difference of `log_xrsa`
4. `d_log_xrsb`: 1-minute first difference of `log_xrsb`
5. `temp_ratio`: $\text{xrsa\_flux} / \text{clip}(\text{xrsb\_flux}, 10^{-9}, \text{None})$ (clipped to `[0, 5]`)
6. `cum_M_12h`: trailing 12-hour (`720` min) count of M-class flares in the same `noaa_ar` (`start_min < t`)
7. `cum_X_12h`: trailing 12-hour (`720` min) count of X-class flares in the same `noaa_ar` (`start_min < t`)
8. `mins_since_last_flare`: minutes elapsed since last $\ge$ C1.0 flare in the same `noaa_ar` (capped at 7 days, normalized to days)
9. `sin_lat`: $\sin(\text{ar\_lat})$
10. `cos_lon`: $\cos(\text{ar\_lon})$
11. `is_ar_present`: `1.0` if `noaa_ar > 0` else `0.0`

---

## 2. Windowing (`12h` Lookback $\rightarrow$ `6h` Forecast) & Chronological Splits

- **Window length:** `720` minutes (`12h`), **Stride:** `30` minutes, **Forecast horizon:** `[t + 1 min, t + 360 mins]` (`6h`).
- **Targets:** `max_flux_next_6h = max(log_xrsb[t+1..t+360])`, `is_flare_next_6h = 1.0 if max_flux_next_6h >= -5.0 else 0.0`.
- **Standardization:** `StandardScaler` fit strictly on finite training rows (`< 2024-01-01`).

| Split | Date Range | Total Windows | M+ Positives | Negatives | Positive Rate | X-Class Windows |
|---|---|---|---|---|---|---|
| **Train** | `2017-02-07` to `2023-12-31` | 204,356 | 28,474 | 175,882 | 13.934% | 1,160 |
| **Val (2024 Slice)** | `2024-01-01` to `2024-12-31` | 90,106 | 39,583 | 50,523 | 43.929% | 2,887 |
| **Holdout Test** | `2025-01-01` to `2026-11-28` | 79,808 | 14,945 | 64,863 | 18.726% | 1,285 |

---

## 3. Model Architecture & Training (`solar_bdh.py`, `train.py`)

- **Model:** `SolarBDH` (`1,591,682` trainable parameters) preserving Pathway BDH's internal neuron-space projections (`encoder`, `encoder_v`, `decoder`), `F.relu` positive sparse activations, RoPE causal linear attention (`Q = K`, Hebbian co-activation `x_sparse * y_sparse`), and non-affine `LayerNorm` residual blocks.
- **Adapted I/O:** `sensor_encoder` MLP (`11 -> 128 -> 128`) + dual heads (`flux_head`, `alert_head`) on final timestep state `h[:, 0, -1, :]`.
- **Hyperparameters:** `n_layer=4`, `n_embd=128`, `n_head=4`, `mlp_internal_dim_multiplier=32`, `dropout=0.2`, `block_size=720`.
- **Training Setup:** `WeightedRandomSampler` (5x positive oversampling, `384` samples/epoch for `6` epochs on CPU), `HuberLoss(delta=0.5) + 2.0 * FocalLoss(alpha=0.85, gamma=2.0)`, `AdamW(lr=3e-4, weight_decay=1e-2)`, `CosineAnnealingLR`, gradient clipping (`max_norm=1.0`). Best checkpoint selected at **Epoch 4** on 2024 validation slice (`Val ROC-AUC = 0.7945`, `Val PR-AUC = 0.7476`, `Val TSS = 0.4524`).

---

## 4. Holdout Test Results (`2025–2026`, `evaluate.py`)

Evaluated across `1,996` uniformly strided chronological test windows (`372` M+ positives, `18.64%` positive rate), with threshold $\tau = 0.730$ tuned strictly on the `2024` validation slice (`N=2,003`, `Val RMSE=0.4536`, `Val TSS=0.3810`).

| Model / Baseline | TSS | HSS | ROC-AUC | PR-AUC | Precision | Recall | F1 | RMSE (`max_flux_next_6h`) | Confusion Matrix (TN / FP / FN / TP) |
|---|---|---|---|---|---|---|---|---|---|
| **SolarBDH (`alert_head`, $\tau=0.73$)** | 0.3661 | 0.3857 | 0.7843 | 0.5279 | 0.5294 | 0.4597 | 0.4921 | **0.4913** | 1,472 / 152 / 201 / 171 |
| **SolarBDH (`flux_head >= -5.0`)** | 0.4127 | 0.2743 | 0.7867 | 0.5208 | 0.3318 | **0.7661** | 0.4630 | **0.4913** | 1,050 / 574 / 87 / 285 |
| **Persistence (12h M/X lookback)** | 0.4213 | 0.3508 | 0.7699 | 0.4515 | 0.4117 | 0.6263 | 0.4968 | — | 1,291 / 333 / 139 / 233 |
| **Logistic Regression (summary)** | 0.3438 | 0.4056 | 0.8087 | 0.5851 | 0.6489 | 0.3925 | 0.4891 | — | 1,545 / 79 / 226 / 146 |
| **Constant Zero (Base Rate)** | 0.0000 | 0.0000 | — | — | 0.0000 | 0.0000 | 0.0000 | — | 1,624 / 0 / 372 / 0 |
| **Sanity Check (Shuffled Labels)** | 0.0258 | 0.0272 | 0.5048 | 0.1984 | 0.2105 | 0.1828 | 0.1957 | — | 1,369 / 255 / 304 / 68 |

Plot saved to [`documentation/goes_flux_eval.svg`](file:///d:/flare-forecast/flare-forecast/documentation/goes_flux_eval.svg).
