# IV. EXPERIMENTAL RESULTS AND DISCUSSION

All models are evaluated strictly out-of-sample on the **10-day held-out real Aditya-L1 SoLEXS test split** (`segments [3, 11, 12]`, **2,706 5-minute windows**, positive flare-alert base rate **12.16%**), which includes the real March 28, 2025 M-class solar eruption (`8,084` counts/s). Decision thresholds ($\tau$) for all SoLEXS-adapted models are calibrated strictly on the non-test 25-day split ($\tau \in [0.45, 0.70]$ maximizing $\mathrm{TSS}+\mathrm{HSS}$) with zero test-set leakage.

## IV-A. Cross-Calibration Against NOAA GOES-16/18 XRSF
To bridge the scarcity of publicly archived 1-second Aditya-L1 SoLEXS days (35 UTC days) to the full 2024--2026 solar maximum operational timeline, we fit a 12-knot isotonic piecewise log-linear transfer spline coupled with a regime-calibrated Gamma-Poisson overdispersion model across **46,043** overlapping 1-minute samples and **9,235** 5-minute bins. On 5-minute aggregations (Fig. 1), synthetic SoLEXS reproduces real SoLEXS `mean`, `max`, `std`, and `p95` counts with $\log_{10}$ $R^2$ of **0.9782**, **0.9686**, **0.9650**, and **0.9779**, respectively, achieving **98.62%** exact 5-class A/B/C/M/X agreement (100% M-class recall: 8/8). Low-flux ($\le 2\times 10^{-6}\,\mathrm{W/m^2}$) and flare-regime ($\ge 10^{-5}\,\mathrm{W/m^2}$) slopes are `1.4929` and `1.1586`, reflecting the physical shift of hot flare plasma into SoLEXS's 2--22 keV passband.

## IV-B. Three-Stage Curriculum Ablation (BDHv2)
Table I quantifies the progressive impact of our 3-stage transfer curriculum on BDHv2 (`908,209` parameters; `D=96`, `N=1536`, `2` layers):
- **Stage 1 (10-Year GOES Pre-Training, Zero-Shot):** Evaluated on `2,397` timestamp-aligned GOES test windows, Stage 1 achieves high recall (**63.42%**) and PR-AUC (**0.3373**) but suffers severe domain calibration mismatch (`1,061` false positives, Accuracy **51.19%**, PeakRMSE **0.4425**).
- **Stage 2 (2.9-Year Synthetic SoLEXS Adaptation, Zero-Shot):** Swapping the `MultiScaleCausalConvStem` onto 285,515 synthetic SoLEXS bins eliminates cross-sensor domain bias, jumping Accuracy to **86.62%**, Precision to **42.03%**, TSS to **0.2140**, HSS to **0.2546**, and reducing PeakRMSE by **16.3%** (to **0.3702**).
- **Stage 3 (25-Day Real SoLEXS Regularized Fine-Tuning):** Applying L2 anchor regularization ($\lambda=0.02$) and gentle `pos_weight=2.5` further reduces false alarms from `120` down to **94** out of 2,377 quiet windows (**96.05%** specificity), reaching **87.32%** Accuracy, **45.98%** Precision, and **HSS = 0.2555** while maintaining sparse neuron firing at **13.11%**.

## IV-C. Parameter-Matched Benchmark: BDHv2 vs. LSTM vs. TFT
Table I also compares BDHv2 (`908k` params) against parameter-matched **LSTM** (`891k` params) and **TFT** (`958k` params) trained under the exact same 3-stage curriculum and identical `MultiScaleCausalConvStem` and physics-coupled heads.

| Model & Stage | $\tau$ | Acc % | Prec % | Rec % | ROC-AUC | PR-AUC | TSS | HSS | PeakRMSE | CM (`TN/FP/FN/TP`) | M-Flare Lead | C-Flares Detected (Mean Lead) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BDHv2 (Stage 1 GOES Zero-Shot) | 0.61 | 51.19% | 15.12% | 63.42% | 0.6313 | 0.3373 | 0.1287 | 0.0543 | 0.4425 | `1038/1061/109/189` | -- | -- |
| BDHv2 (Stage 2 Syn-SoLEXS) | 0.64 | 86.62% | 42.03% | 26.44% | 0.6186 | 0.3095 | 0.2140 | 0.2546 | 0.3702 | `2257/120/242/87` | 20 min | 12/14 (32.5m) |
| BDHv2 (Stage 3 Real-Tuned) | 0.45 | 87.32% | 45.98% | 24.32% | 0.5944 | 0.3158 | 0.2036 | 0.2555 | 0.3732 | `2283/94/249/80` | 20 min | 12/14 (28.8m) |
| LSTM (Stage 2 Syn-SoLEXS) | 0.54 | 74.39% | 21.83% | 42.86% | 0.6468 | 0.3355 | 0.2161 | 0.1527 | 0.3549 | `1872/505/188/141` | -- | -- |
| LSTM (Stage 3 Real-Tuned) | 0.45 | 85.33% | 36.07% | 26.75% | 0.5932 | 0.2913 | 0.2018 | 0.2271 | 0.3687 | `2221/156/241/88` | 20 min | 12/14 (35.4m) |
| TFT (Stage 2 Syn-SoLEXS) | 0.56 | 81.45% | 29.06% | 36.47% | 0.6230 | 0.3381 | 0.2415 | 0.2175 | 0.3438 | `2084/293/209/120` | -- | -- |
| TFT (Stage 3 Real-Tuned) | 0.45 | 87.55% | 47.80% | 26.44% | 0.5944 | 0.3355 | 0.2245 | 0.2780 | 0.3553 | `2282/95/242/87` | 20 min | 12/14 (30.4m) |

After Stage 3 fine-tuning (Fig. 3), **BDHv2 achieves the lowest false-alarm count of all architectures (94 FP, 96.05% specificity)**, outperforms **LSTM** in Accuracy (**87.32%** vs. **85.33%**), Precision (**45.98%** vs. **36.07%**), PR-AUC (**0.3158** vs. **0.2913**), and HSS (**0.2555** vs. **0.2271**), and closely tracks quadratic-complexity **TFT** (**87.55%** Acc, **0.2780** HSS).

## IV-D. Case Study: March 28, 2025 M-Class Eruption Lead Time
On the real March 28, 2025 M-class eruption (`8,084` counts/s at `15:20 UTC`; Fig. 4), BDHv2 crosses its decision threshold **20 minutes prior to peak X-ray emission**, matching both TFT and LSTM (**20 min**). Across all **14 distinct C-class flare episodes** in the 10-day held-out test set, BDHv2 detects **12/14 (85.7%)** prior to peak with a mean advance lead time of **32.5 minutes** (Stage 2) and **28.8 minutes** (Stage 3).

## IV-E. White-Box Sparse Neuron Interpretability
Unlike LSTM's dense, superimposed hidden state, BDHv2 enforces non-negative ReLU activations across `1,536` synaptic neurons (`384`/head × `4` heads) regularized by $0.05\,\mathcal{L}_{\mathrm{sparse}}$. Across held-out test telemetry, **~87% of neurons remain exact zero** (`13.11%` active firing), isolating monosemantic **Pre-Flare Specialist Neurons** whose firing ramps coherently alongside `zscore_2h` and `slope_log10_max_2h` prior to the March 28 eruption (Fig. 5).

## IV-F. Operational Spaceborne Deployment & $O(1)$ Memory Scaling
Because BDHv2 maintains a fixed-size Hebbian synaptic matrix $\rho_t \in \mathbb{R}^{n_h \times N_h \times D}$ rather than an expanding attention cache (Fig. 6), its internal state remains strictly **$O(1)$ at 1.125 MB** regardless of telemetry duration. At $T=2,000$ continuous 5-minute bins (~7 days), peak runtime memory is **3.11 MB** for BDHv2 versus **290.16 MB** for TFT (**93.4× reduction**; TFT state = 125.0 MB $O(T^2)$), while CPU single-step latency is **7.29 ms/bin** (vs. **12.29 ms/bin** for TFT).

| Architecture | Params | Disk (MB) | CPU (ms/bin) | CUDA (ms/bin) | State Complexity | State @ T=2000 | Peak Mem @ T=24 | Peak Mem @ T=2000 |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **BDHv2 (Ours)** | 908,209 | 3.48 | **7.29** | 8.15 | O(1) constant Hebbian synaptic state | **1.125 MB** | **1.85 MB** | **3.11 MB** |
| **LSTM** | 891,233 | 3.41 | 6.08 | 4.72 | O(1) hidden+cell state | 0.004 MB | 3.41 MB | 9.51 MB |
| **TFT** | 958,129 | 3.68 | 12.29 | 7.13 | O(T^2) attention / O(T) KV cache | 125.0 MB | 2.37 MB | 290.16 MB |

## IV-G. Honest Limitations
Two operational limitations govern current performance: (1) only 35 days of public 1-second SoLEXS telemetry were available in our archive (with zero X-class flares in the 35-day subset, necessitating GOES cross-calibration for Stage 2), and (2) raw HEL1OS hard X-ray FITS streams were unavailable across the full timeline, restricting operational inputs to soft X-ray (2--22 keV) light-curve dynamics. Future integration of live PRADAN HEL1OS hard X-ray rates and SUIT UV active-region imagery is expected to further lift precursor recall above 24--26% without sacrificing specificity.
