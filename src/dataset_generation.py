# -*- coding: utf-8 -*-
"""
dataset_generation.py -- STEP 2 and STEP 3 deliverables.

STEP 2: For each modulation (BPSK, QPSK, 16-QAM), generate a standalone
"modulated dataset" (bits + unit-energy symbols, no channel applied yet)
and save to data/modulated/<scheme>_modulated.npz.

STEP 3: For each channel (No Channel, AWGN, Rayleigh), sweep a grid of
Eb/N0 operating points, and for every (modulation, Eb/N0) pair generate
many independent frames of FRAME_LEN received symbols, reduce each frame
to its 7 classification features (features.py), and stack everything
into one CSV per channel: data/channel_datasets/<channel>_dataset.csv.
These three CSVs are simultaneously (a) the Step 3 deliverable and (b)
the exact training data consumed by the Step 4 KNN classifiers -- one
classifier is trained per channel, as specified.
"""
import os
import numpy as np
import pandas as pd

from bitgen import bits_for_symbols
from modulators import MODULATIONS, BITS_PER_SYMBOL, modulate
from channels import CHANNELS, apply_channel
from features import extract_features, FEATURE_NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODULATED_DIR = os.path.join(ROOT, "data", "modulated")
CHANNEL_DIR = os.path.join(ROOT, "data", "channel_datasets")

FRAME_LEN = 256          # symbols per frame fed to feature extraction
FRAMES_PER_POINT = 200   # independent frames per (modulation, Eb/N0)
SNR_GRID_DB = [-10, -5, 0, 5, 10, 15, 20]  # Eb/N0 operating points for classification


def generate_step2_modulated_datasets(n_symbols=20000, seed=100):
    os.makedirs(MODULATED_DIR, exist_ok=True)
    summary = {}
    for scheme in MODULATIONS:
        k = BITS_PER_SYMBOL[scheme]
        bits = bits_for_symbols(n_symbols, k, seed=seed)
        symbols = modulate(scheme, bits)
        path = os.path.join(MODULATED_DIR, f"{scheme.lower()}_modulated.npz")
        np.savez(path, bits=bits, symbols_real=symbols.real, symbols_imag=symbols.imag,
                 bits_per_symbol=k, n_symbols=n_symbols)
        summary[scheme] = {"path": path, "n_symbols": n_symbols,
                            "avg_symbol_energy": float(np.mean(np.abs(symbols) ** 2))}
        print(f"[Step 2] {scheme}: {n_symbols} symbols -> {path}  "
              f"(avg E_s={summary[scheme]['avg_symbol_energy']:.4f})")
    return summary


def _generate_channel_dataset(channel: str, seed_base: int) -> pd.DataFrame:
    rows = []
    seed_counter = seed_base
    for scheme in MODULATIONS:
        k = BITS_PER_SYMBOL[scheme]
        for snr_db in SNR_GRID_DB:
            for _ in range(FRAMES_PER_POINT):
                bits = bits_for_symbols(FRAME_LEN, k, seed=seed_counter)
                symbols = modulate(scheme, bits)
                received, _ = apply_channel(channel, symbols, snr_db, k, seed=seed_counter + 1)
                feats = extract_features(received)
                rows.append(list(feats) + [scheme, snr_db, channel])
                seed_counter += 2
    cols = FEATURE_NAMES + ["modulation", "snr_db", "channel"]
    return pd.DataFrame(rows, columns=cols)


def generate_step3_channel_datasets():
    os.makedirs(CHANNEL_DIR, exist_ok=True)
    summary = {}
    for i, channel in enumerate(CHANNELS):
        df = _generate_channel_dataset(channel, seed_base=1000 + i * 100000)
        path = os.path.join(CHANNEL_DIR, f"{channel.lower().replace(' ', '_')}_dataset.csv")
        df.to_csv(path, index=False)
        summary[channel] = {"path": path, "n_rows": len(df)}
        print(f"[Step 3] {channel}: {len(df)} frames -> {path}")
    return summary


if __name__ == "__main__":
    generate_step2_modulated_datasets()
    generate_step3_channel_datasets()
