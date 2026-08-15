# -*- coding: utf-8 -*-
"""
channels.py -- STEP 3: Channel models.

Three channels, applied to unit-average-energy (E_s = 1) modulated
symbols:

1. No Channel (ideal):      r = s
2. AWGN:                    r = s + n
3. Rayleigh flat fading:    r = h*s + n,  equalized to  r_eq = r / h
                             (coherent detection, perfect CSI at receiver
                             -- the standard idealized baseline used to
                             isolate the effect of fading amplitude
                             statistics on performance)

Noise calibration (shared by AWGN and Rayleigh)
------------------------------------------------
Target operating point is E_b/N_0 (energy per BIT over noise PSD), the
standard axis for BER curves, not the raw per-symbol SNR -- this lets
BPSK/QPSK/16-QAM be compared fairly since they carry different numbers of
bits per symbol.

    (E_b/N0)_linear = 10^(EbN0_dB / 10)
    (E_s/N0)_linear = (E_b/N0)_linear * k          k = bits per symbol
    N0              = E_s / (E_s/N0)_linear = 1 / (E_s/N0)_linear   (E_s = 1)
    noise std / dim = sqrt(N0 / 2)                  (split across I and Q)

    n = std * (randn + j*randn),   n ~ CN(0, N0)

Rayleigh fading amplitude
--------------------------
    h = (randn + j*randn) / sqrt(2)   ->   h ~ CN(0, 1),  |h| ~ Rayleigh(1/sqrt2)

This is an i.i.d. block-per-symbol flat-fading model (a fresh, independent
fade per symbol) -- a standard simplifying assumption for BER analysis
when no specific Doppler/coherence-time profile is specified; it isolates
the effect of fading-induced SNR variability without adding a correlation
model that would require extra, unstated assumptions about UE mobility.
"""
import numpy as np


def eb_n0_db_to_noise_std(eb_n0_db: float, bits_per_symbol: int, es: float = 1.0) -> float:
    eb_n0_linear = 10 ** (eb_n0_db / 10.0)
    es_n0_linear = eb_n0_linear * bits_per_symbol
    n0 = es / es_n0_linear
    return np.sqrt(n0 / 2.0)


def no_channel(symbols: np.ndarray, **kwargs) -> np.ndarray:
    return symbols.copy()


def awgn_channel(symbols: np.ndarray, eb_n0_db: float, bits_per_symbol: int, seed: int = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    std = eb_n0_db_to_noise_std(eb_n0_db, bits_per_symbol)
    noise = std * (rng.standard_normal(symbols.shape) + 1j * rng.standard_normal(symbols.shape))
    return symbols + noise


def rayleigh_channel(symbols: np.ndarray, eb_n0_db: float, bits_per_symbol: int, seed: int = None):
    """Returns (equalized_received_symbols, raw_fading_gains_h)."""
    rng = np.random.default_rng(seed)
    std = eb_n0_db_to_noise_std(eb_n0_db, bits_per_symbol)
    h = (rng.standard_normal(symbols.shape) + 1j * rng.standard_normal(symbols.shape)) / np.sqrt(2)
    noise = std * (rng.standard_normal(symbols.shape) + 1j * rng.standard_normal(symbols.shape))
    r = h * symbols + noise
    r_eq = r / h  # zero-forcing equalization with perfect CSI
    return r_eq, h


CHANNELS = ["No Channel", "AWGN", "Rayleigh"]


def apply_channel(channel: str, symbols: np.ndarray, eb_n0_db: float, bits_per_symbol: int, seed: int = None):
    """Unified dispatch. Returns (received_symbols, extra) where extra is
    None for No Channel / AWGN and the fading-gain array h for Rayleigh."""
    if channel == "No Channel":
        return no_channel(symbols), None
    elif channel == "AWGN":
        return awgn_channel(symbols, eb_n0_db, bits_per_symbol, seed=seed), None
    elif channel == "Rayleigh":
        r_eq, h = rayleigh_channel(symbols, eb_n0_db, bits_per_symbol, seed=seed)
        return r_eq, h
    raise ValueError(f"unknown channel: {channel}")
