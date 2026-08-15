# -*- coding: utf-8 -*-
"""
run_pipeline.py -- runs the complete 6-step pipeline end-to-end:

  1. Random 6G bit generation
  2. BPSK / QPSK / 16-QAM modulation      -> data/modulated/*.npz
  3. No-Channel / AWGN / Rayleigh         -> data/channel_datasets/*.csv
  4. KNN modulation classification (one CV-tuned model per channel)
  5. Monte Carlo BER vs Eb/N0 (+ theoretical validation curves)
  6. Constellation diagrams + every supporting plot

Usage:
    python run_pipeline.py
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import dataset_generation
import classification
import plotting
from modulators import MODULATIONS
from channels import CHANNELS
from ber import run_ber_sweep

ROOT = os.path.dirname(os.path.abspath(__file__))
METRICS_DIR = os.path.join(ROOT, "results", "metrics")

BER_SNR_GRID = list(range(-10, 21, 2))   # -10 .. 20 dB, step 2
BER_N_BITS_PER_POINT = 400_000


def step_1_2_3():
    print("=" * 70)
    print("STEP 1-3: bit generation, modulation, channel datasets")
    print("=" * 70)
    dataset_generation.generate_step2_modulated_datasets()
    dataset_generation.generate_step3_channel_datasets()


def step_4():
    print("\n" + "=" * 70)
    print("STEP 4: KNN modulation classification (per channel)")
    print("=" * 70)
    return classification.run_all()


def step_5():
    print("\n" + "=" * 70)
    print("STEP 5: Monte Carlo BER vs Eb/N0 (+ theoretical validation)")
    print("=" * 70)
    ber_results = {}
    for channel in CHANNELS:
        ber_results[channel] = {}
        for scheme in MODULATIONS:
            emp, theory = run_ber_sweep(scheme, channel, BER_SNR_GRID, BER_N_BITS_PER_POINT, seed=2000)
            ber_results[channel][scheme] = {
                "snr_db": BER_SNR_GRID,
                "empirical": emp.tolist(),
                "theory": None if theory is None else np.asarray(theory, dtype=float).tolist(),
            }
            th_str = "n/a (no closed form used, see ber.py)" if theory is None else f"{theory[-1]:.2e} (theory @ {BER_SNR_GRID[-1]}dB)"
            print(f"  {channel:10s} {scheme:6s}  BER@{BER_SNR_GRID[-1]}dB = {emp[-1]:.2e}   theory: {th_str}")
    os.makedirs(METRICS_DIR, exist_ok=True)
    with open(os.path.join(METRICS_DIR, "ber_report.json"), "w") as f:
        json.dump(ber_results, f, indent=2)
    print(f"\nWrote {os.path.join(METRICS_DIR, 'ber_report.json')}")
    return ber_results


def step_6(classification_results, ber_results):
    print("\n" + "=" * 70)
    print("STEP 6: plots (constellations, BER curves, accuracy vs SNR, confusion, k-sweep)")
    print("=" * 70)

    plotting.plot_constellation_grid(eb_n0_db=10)
    plotting.plot_constellation_snr_sweep(scheme="16QAM", channel="Rayleigh", snr_list=(-5, 5, 15, 25))
    plotting.plot_constellation_snr_sweep(scheme="16QAM", channel="AWGN", snr_list=(-5, 5, 15, 25))
    plotting.plot_constellation_snr_sweep(scheme="QPSK", channel="Rayleigh", snr_list=(-5, 5, 15, 25))

    snr_grid = np.array(BER_SNR_GRID)
    for channel in CHANNELS:
        results_by_scheme = {}
        for scheme in MODULATIONS:
            d = ber_results[channel][scheme]
            theory = None if d["theory"] is None else np.array(d["theory"])
            results_by_scheme[scheme] = (np.array(d["empirical"]), theory)
        plotting.plot_ber_curve(channel, snr_grid, results_by_scheme)

    for scheme in MODULATIONS:
        results_by_channel = {ch: np.array(ber_results[ch][scheme]["empirical"]) for ch in CHANNELS}
        plotting.plot_ber_all_channels(scheme, snr_grid, results_by_channel)

    acc_by_channel = {ch: {int(k): v for k, v in classification_results[ch]["accuracy_by_snr_db"].items()}
                       for ch in CHANNELS}
    plotting.plot_accuracy_vs_snr(acc_by_channel)

    for channel in CHANNELS:
        r = classification_results[channel]
        plotting.plot_confusion(r["test_metrics"]["confusion_matrix"], r["test_metrics"]["class_labels"],
                                 channel, r["test_metrics"]["accuracy"])
        plotting.plot_k_sweep(r["cv_results_full"], channel)

    print(f"Wrote plots -> {plotting.PLOT_DIR}")


def print_summary(classification_results, ber_results):
    print("\n" + "=" * 70)
    print("PIPELINE SUMMARY")
    print("=" * 70)
    print("\nKNN modulation classification (test accuracy, macro-F1):")
    for ch in CHANNELS:
        m = classification_results[ch]["test_metrics"]
        cfg = classification_results[ch]["best_config"]
        print(f"  {ch:10s}  acc={m['accuracy']:.4f}  macroF1={m['macro_f1']:.4f}  "
              f"(k={cfg['k']}, metric={cfg['metric']}, weights={cfg['weights']})")

    print("\nBER @ Eb/N0 = 10 dB (empirical):")
    idx10 = BER_SNR_GRID.index(10)
    for ch in CHANNELS:
        row = "  " + f"{ch:10s} "
        for scheme in MODULATIONS:
            row += f"{scheme}={ber_results[ch][scheme]['empirical'][idx10]:.2e}  "
        print(row)


def main():
    step_1_2_3()
    classification_results = step_4()
    ber_results = step_5()
    step_6(classification_results, ber_results)
    print_summary(classification_results, ber_results)


if __name__ == "__main__":
    main()
