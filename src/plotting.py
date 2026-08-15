# -*- coding: utf-8 -*-
"""
plotting.py -- STEP 6: constellation diagrams and every supporting graph.

Produces, into results/plots/:
  constellation_grid.png        3 modulations x 3 channels, fixed Eb/N0
  constellation_snr_sweep_<scheme>.png   one modulation across several Eb/N0 (per channel)
  ber_curve_<channel>.png       empirical vs theoretical BER, all 3 modulations
  ber_all_channels_<scheme>.png BER across channels for one modulation
  accuracy_vs_snr.png           KNN classification accuracy vs Eb/N0, per channel
  confusion_<channel>.png       confusion matrix heatmap for each channel's classifier
  k_sweep_<channel>.png         CV accuracy vs k for each channel
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bitgen import bits_for_symbols
from modulators import MODULATIONS, BITS_PER_SYMBOL, modulate
from channels import CHANNELS, apply_channel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLOT_DIR = os.path.join(ROOT, "results", "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

COLORS = {"BPSK": "#2563eb", "QPSK": "#16a34a", "16QAM": "#dc2626"}
CHANNEL_COLORS = {"No Channel": "#6b7280", "AWGN": "#2563eb", "Rayleigh": "#dc2626"}


# --------------------------------------------------------------- Step 6a
def plot_constellation_grid(eb_n0_db=10, n_points=500, seed=99):
    fig, axes = plt.subplots(3, 3, figsize=(11, 11))
    for i, scheme in enumerate(MODULATIONS):
        k = BITS_PER_SYMBOL[scheme]
        bits = bits_for_symbols(n_points, k, seed=seed)
        symbols = modulate(scheme, bits)
        for j, channel in enumerate(CHANNELS):
            received, _ = apply_channel(channel, symbols, eb_n0_db, k, seed=seed + 1)
            ax = axes[i, j]
            ax.scatter(received.real, received.imag, s=6, alpha=0.5, color=COLORS[scheme])
            ax.scatter(symbols.real, symbols.imag, s=60, marker="x", color="black", linewidths=1.5)
            ax.set_title(f"{scheme} / {channel}", fontsize=10)
            ax.set_xlim(-2.2, 2.2); ax.set_ylim(-2.2, 2.2)
            ax.axhline(0, color="gray", lw=0.5); ax.axvline(0, color="gray", lw=0.5)
            ax.set_aspect("equal")
    fig.suptitle(f"Constellation Diagrams at Eb/N0 = {eb_n0_db} dB\n"
                 f"(black x = ideal symbol, colored dots = received samples)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "constellation_grid.png"), dpi=150)
    plt.close(fig)


def plot_constellation_snr_sweep(scheme="16QAM", channel="Rayleigh", snr_list=(-5, 5, 15, 25), n_points=400, seed=99):
    fig, axes = plt.subplots(1, len(snr_list), figsize=(4.2 * len(snr_list), 4.2))
    k = BITS_PER_SYMBOL[scheme]
    bits = bits_for_symbols(n_points, k, seed=seed)
    symbols = modulate(scheme, bits)
    for ax, snr in zip(axes, snr_list):
        received, _ = apply_channel(channel, symbols, snr, k, seed=seed + 1)
        ax.scatter(received.real, received.imag, s=6, alpha=0.5, color=COLORS[scheme])
        ax.scatter(symbols.real, symbols.imag, s=60, marker="x", color="black", linewidths=1.5)
        ax.set_title(f"Eb/N0 = {snr} dB")
        ax.set_xlim(-2.2, 2.2); ax.set_ylim(-2.2, 2.2)
        ax.set_aspect("equal")
    fig.suptitle(f"{scheme} over {channel}: constellation vs Eb/N0", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, f"constellation_snr_sweep_{scheme}_{channel.replace(' ', '')}.png"), dpi=150)
    plt.close(fig)


# --------------------------------------------------------------- Step 6b (BER)
def plot_ber_curve(channel, snr_grid, results_by_scheme):
    """results_by_scheme: {scheme: (empirical_array, theory_array_or_None)}"""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for scheme, (emp, theory) in results_by_scheme.items():
        ax.semilogy(snr_grid, np.maximum(emp, 1e-6), "o-", color=COLORS[scheme], label=f"{scheme} (simulated)", markersize=4)
        if theory is not None:
            ax.semilogy(snr_grid, np.maximum(theory, 1e-6), "--", color=COLORS[scheme], alpha=0.6, label=f"{scheme} (theory)")
    ax.set_xlabel("Eb/N0 (dB)")
    ax.set_ylabel("Bit Error Rate")
    ax.set_title(f"BER vs Eb/N0 -- {channel}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_ylim(1e-6, 1)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, f"ber_curve_{channel.replace(' ', '_')}.png"), dpi=150)
    plt.close(fig)


def plot_ber_all_channels(scheme, snr_grid, results_by_channel):
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for channel, emp in results_by_channel.items():
        ax.semilogy(snr_grid, np.maximum(emp, 1e-6), "o-", color=CHANNEL_COLORS[channel], label=channel, markersize=4)
    ax.set_xlabel("Eb/N0 (dB)")
    ax.set_ylabel("Bit Error Rate")
    ax.set_title(f"BER vs Eb/N0 -- {scheme}, all channels")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9)
    ax.set_ylim(1e-6, 1)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, f"ber_all_channels_{scheme}.png"), dpi=150)
    plt.close(fig)


# --------------------------------------------------------------- Step 6c (classification)
def plot_accuracy_vs_snr(acc_by_channel):
    """acc_by_channel: {channel: {snr_db: accuracy}}"""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for channel, acc_dict in acc_by_channel.items():
        snrs = sorted(acc_dict.keys())
        accs = [acc_dict[s] for s in snrs]
        ax.plot(snrs, accs, "o-", color=CHANNEL_COLORS[channel], label=channel, markersize=5)
    ax.set_xlabel("Eb/N0 (dB)")
    ax.set_ylabel("KNN modulation classification accuracy")
    ax.set_title("Classification Accuracy vs Eb/N0, by Channel")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, "accuracy_vs_snr.png"), dpi=150)
    plt.close(fig)


def plot_confusion(cm, class_labels, channel, accuracy):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.8, 4.3))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_labels))); ax.set_yticks(range(len(class_labels)))
    ax.set_xticklabels(class_labels); ax.set_yticklabels(class_labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{channel} -- KNN Confusion Matrix\n(test accuracy = {accuracy:.3f})")
    for i in range(len(class_labels)):
        for j in range(len(class_labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, f"confusion_{channel.replace(' ', '_')}.png"), dpi=150)
    plt.close(fig)


def plot_k_sweep(cv_results, channel):
    by_cfg = {}
    for r in cv_results:
        key = (r["metric"], r["weights"])
        by_cfg.setdefault(key, []).append((r["k"], r["mean_cv_accuracy"]))
    fig, ax = plt.subplots(figsize=(7, 5))
    for key, pts in by_cfg.items():
        pts.sort()
        ks = [p[0] for p in pts]; accs = [p[1] for p in pts]
        ax.plot(ks, accs, marker="o", markersize=3, label=f"{key[0]}, {key[1]}")
    ax.set_xlabel("k"); ax.set_ylabel("Mean 5-fold CV accuracy")
    ax.set_title(f"{channel}: k / metric / weighting sweep")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, f"k_sweep_{channel.replace(' ', '_')}.png"), dpi=150)
    plt.close(fig)
