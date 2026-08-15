# 6G-Modulation-KNN: AMC + BER Analysis Pipeline

A complete, validated pipeline: random bit generation → BPSK/QPSK/16-QAM
modulation → channel (No Channel / AWGN / Rayleigh) → KNN-based automatic
modulation classification, one model per channel → Monte Carlo BER vs.
closed-form theory → constellation diagrams. Every number in this README
is reproducible with one command.

**Read [`REPORT.md`](./REPORT.md) for the full technical writeup with
every mathematical formula used, all results, and an honest discussion
of limitations.**

## Quickstart

```bash
pip install -r requirements.txt
python run_pipeline.py          # runs all 6 steps end-to-end, ~30-60s
python -m pytest tests/ -v      # 19 unit tests covering every stage
```

## Results at a glance

**KNN modulation classification** (BPSK vs QPSK vs 16-QAM), one CV-tuned
classifier per channel:

| Channel | Test accuracy | Macro-F1 | Best config |
|---|---|---|---|
| No Channel | 100.0% | 100.0% | k=1, euclidean, distance |
| AWGN | 97.6% | 97.6% | k=10, manhattan, distance |
| Rayleigh | 70.7% | 70.6% | k=13, manhattan, distance |

**BER @ Eb/N0 = 10 dB** (empirical, validated against closed-form theory
to within Monte Carlo noise — see `results/plots/ber_curve_*.png`):

| Channel | BPSK | QPSK | 16-QAM |
|---|---|---|---|
| No Channel | 0 | 0 | 0 |
| AWGN | 2.5×10⁻⁶ | 5.0×10⁻⁶ | 1.75×10⁻³ |
| Rayleigh | 2.30×10⁻² | 2.33×10⁻² | 4.23×10⁻² |

## Repo layout

```
6g-modulation-knn/
├── src/
│   ├── bitgen.py             # Step 1: random bit generation
│   ├── modulators.py         # Step 2: BPSK/QPSK/16-QAM mod/demod
│   ├── channels.py           # Step 3: No Channel / AWGN / Rayleigh
│   ├── features.py           # Step 4a: cumulant-based feature extraction
│   ├── knn.py                # Step 4b: vectorized, CV-tuned KNN engine
│   ├── classification.py     # Step 4c: train+eval one KNN per channel
│   ├── ber.py                 # Step 5: Monte Carlo BER + theory
│   ├── dataset_generation.py # writes Step 2 & Step 3 deliverable datasets
│   └── plotting.py            # Step 6: all plots
├── data/
│   ├── modulated/             # Step 2 deliverable: *_modulated.npz
│   └── channel_datasets/      # Step 3 deliverable: *_dataset.csv
├── results/
│   ├── metrics/               # classification_report.json, ber_report.json
│   └── plots/                 # constellations, BER curves, confusion, k-sweeps
├── tests/test_pipeline.py     # 19 unit tests
├── run_pipeline.py            # orchestrates all 6 steps
├── REPORT.md                  # full technical report with formulas
├── requirements.txt
└── LICENSE
```

## Plots produced (`results/plots/`)

- `constellation_grid.png` — all 9 (modulation × channel) combos at one SNR
- `constellation_snr_sweep_*.png` — one modulation/channel across 4 SNRs
- `ber_curve_{channel}.png` — empirical vs. theoretical BER, all modulations
- `ber_all_channels_{scheme}.png` — one modulation across all channels
- `accuracy_vs_snr.png` — KNN accuracy vs Eb/N0, per channel
- `confusion_{channel}.png` — confusion matrix per channel's classifier
- `k_sweep_{channel}.png` — CV accuracy vs k/metric/weighting per channel

## Design choices worth knowing before you read the numbers

- All modulations are normalized to unit average symbol energy so BER
  and classification comparisons across modulation orders are fair.
- Noise is calibrated to **Eb/N0** (per-bit), not per-symbol SNR, for the
  same reason.
- Rayleigh fading uses perfect-CSI zero-forcing equalization — an
  idealized best case, not a claim about real channel-estimation error.
- 16-QAM/Rayleigh BER has no theoretical overlay by design (no closed
  form is used to avoid presenting an oversimplified formula) — see
  `REPORT.md` §6.1.
- The KNN classifier operates on 7 interpretable statistical features
  (cumulants, amplitude/phase statistics, PAPR) per frame, not raw IQ
  samples — the standard classical-AMC approach, validated against known
  literature theoretical cumulant values in `tests/test_pipeline.py`.
