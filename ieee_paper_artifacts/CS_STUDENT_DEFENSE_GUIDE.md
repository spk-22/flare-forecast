# CS Student Viva & Demo Defense Guide (Plain English)

Use this cheat sheet to explain every figure, number, and design choice clearly without drowning in space-physics jargon.

---

## 1. The 30-Second Elevator Pitch
> "Solar flares are massive radiation bursts from the Sun that disrupt GPS, satellites, and power grids. India's Aditya-L1 satellite (SoLEXS instrument) only has 35 days of public 1-second data—way too small to train a deep neural network from scratch. So we built a 3-stage transfer pipeline: pre-train on **10 years of NASA GOES data**, adapt on **2.9 years of physics-calibrated synthetic SoLEXS**, and fine-tune on **real Aditya-L1 data** using our **Baby Dragon Hatchling (BDHv2)** architecture. BDHv2 matches Transformers in accuracy (**87.32%**), cuts false alarms to the lowest of all models (**94** out of 2,377 quiet windows), gives a **20-minute advance warning** before a real M-class flare, uses **~88% sparse white-box neurons**, and uses **93× less memory** than a Transformer on long streams!"

---

## 2. Plain-English Walkthrough of Every Figure

- **Figure 1 (`fig1_goes_solexs_calibration.png` — The Sensor Translator):**
  - *What it shows:* How we converted 10 years of NASA GOES satellite data into synthetic Aditya-L1 SoLEXS counts.
  - *Why it matters:* It achieves **$R^2 = 0.978$** and **98.62%** exact flare-class match on overlapping days, proving our synthetic Stage 2 training data is physically faithful.
- **Figure 2 (`fig2_curriculum_ablation.png` — Why All 3 Stages Were Needed):**
  - *Stage 1 (GOES only):* Lots of false alarms (`1061` FPs, Accuracy `51.2%`) because GOES and SoLEXS are different telescopes.
  - *Stage 2 (Synthetic SoLEXS):* Accuracy jumps to **86.6%** and peak prediction error drops!
  - *Stage 3 (Real SoLEXS fine-tuned):* Precision rises to **45.98%**, false alarms drop to **94**, and only **13.1%** of neurons fire!
- **Figure 3 (`fig3_model_comparison_roc_pr_cm.png` — Fair Benchmark vs. LSTM & TFT):**
  - *How to read the Confusion Matrix (`TN / FP / FN / TP`):*
    - **TN (2283):** Quiet sky, correctly stayed quiet.
    - **FP (94):** False alarm (lowest of ALL models — better than TFT's `95` and LSTM's `156`).
    - **TP (80):** Real pre-flare warning caught!
    - **FN (249):** Missed flare windows (often sudden impulsive spikes with zero precursor ramp).
  - *Why Precision-Recall AUC (`0.3158`) beats random (`0.1216`):* Only 12.16% of windows have flares. Our model is **~2.6× better than random guessing** on a notoriously noisy imbalanced dataset.
- **Figure 4 (`fig4_march28_mflare_leadtime.png` — Real M-Class Eruption Replay):**
  - On **March 28, 2025**, Aditya-L1 filmed a huge M-class flare peaking at `8,084` counts/s (`15:20 UTC`). BDHv2 crossed its alert threshold **20 minutes BEFORE the peak** (`15:00 UTC`), giving operators actionable lead time.
- **Figure 5 (`fig5_bdh_sparse_interpretability.png` — White-Box vs. Black-Box):**
  - *LSTM:* Every hidden channel is non-zero (`~0%` zeros) — everything is tangled together.
  - *BDHv2:* **~88% of neurons are exact zeros**. Only dedicated "Pre-Flare Specialist Neurons" wake up when solar X-ray slope and Z-score spike!
- **Figure 6 (`fig6_streaming_memory_scaling.png` — Why Satellites Need $O(1)$ Memory):**
  - *TFT (Transformer):* Stores past attention keys/values across $T$, so memory explodes from `2.37 MB` ($T=24$) to **`290.16 MB`** ($T=2,000$)!
  - *BDHv2:* Accumulates history into a single fixed matrix ($1.125\text{ MB}$ state), peaking at just **`3.11 MB`** — **93× smaller** and faster on CPU (`7.29` vs. `12.29` ms/bin).

---

## 3. Quick Metric Cheat Sheet (If Asked "What Do TSS & HSS Mean?")
- **Accuracy (87.32%):** Overall % of 5-minute predictions that were right.
- **Precision (45.98%):** When our model rings the flare alarm, how often a real flare actually happens within 60 minutes.
- **Recall (24.32%):** Fraction of all 5-minute flare windows caught (and at the **event level**, we catch **12 out of 14 C-class flares + the M-flare** before peak!).
- **TSS (0.2036):** `True Positive Rate - False Positive Rate` (range `-1` to `+1`; standard space-weather score immune to class imbalance).
- **HSS (0.2555):** Heidke Skill Score — how much better the model is than random chance after correcting for imbalanced quiet days.
