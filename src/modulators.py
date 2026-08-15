# -*- coding: utf-8 -*-
"""
modulators.py -- STEP 2: Digital modulation / demodulation.

Implements Gray-coded BPSK, QPSK, and 16-QAM, all normalized to unit
average symbol energy (E_s = 1) so that comparisons across modulation
orders at a given SNR are on equal footing. All operations are fully
vectorized (no Python-level loop over symbols), which matters here since
the BER simulation pushes hundreds of thousands of symbols per data point.

Mathematical mapping
---------------------
BPSK (1 bit/symbol):
    s = 2b - 1,                      s in {-1, +1},        E_s = 1

QPSK (2 bits/symbol, Gray-coded):
    I = 2*b0 - 1,  Q = 2*b1 - 1
    s = (I + jQ) / sqrt(2)                                  E_s = 1

16-QAM (4 bits/symbol, Gray-coded, square constellation):
    2-bit Gray-to-PAM4 map:  00 -> -3, 01 -> -1, 11 -> +1, 10 -> +3
    I = gray_map(b0, b1),   Q = gray_map(b2, b3)
    s = (I + jQ) / sqrt(10)                                 E_s = 1
    (normalization: E[I^2] = E[Q^2] = (9+1+1+9)/4 = 5, so E[|I+jQ|^2] = 10)

Demodulation is minimum-distance (maximum-likelihood for AWGN with equal
priors) hard decision on the (possibly channel-equalized) received symbol.
"""
import numpy as np

BITS_PER_SYMBOL = {"BPSK": 1, "QPSK": 2, "16QAM": 4}
MODULATIONS = list(BITS_PER_SYMBOL.keys())

# Gray-coded PAM4 level table used by 16-QAM (index = 2-bit value 0..3)
_GRAY_BITS_TO_LEVEL = {(0, 0): -3.0, (0, 1): -1.0, (1, 1): 1.0, (1, 0): 3.0}
_GRAY_LEVEL_TO_BITS = {v: k for k, v in _GRAY_BITS_TO_LEVEL.items()}
_GRAY_LEVELS_SORTED = np.array([-3.0, -1.0, 1.0, 3.0])


# --------------------------------------------------------------------- BPSK
def modulate_bpsk(bits: np.ndarray) -> np.ndarray:
    bits = np.asarray(bits, dtype=float)
    return (2 * bits - 1).astype(complex)


def demodulate_bpsk(symbols: np.ndarray) -> np.ndarray:
    return (np.real(symbols) > 0).astype(np.uint8)


# --------------------------------------------------------------------- QPSK
def modulate_qpsk(bits: np.ndarray) -> np.ndarray:
    bits = np.asarray(bits, dtype=float).reshape(-1, 2)
    I = 2 * bits[:, 0] - 1
    Q = 2 * bits[:, 1] - 1
    return (I + 1j * Q) / np.sqrt(2)


def demodulate_qpsk(symbols: np.ndarray) -> np.ndarray:
    b0 = (np.real(symbols) > 0).astype(np.uint8)
    b1 = (np.imag(symbols) > 0).astype(np.uint8)
    return np.column_stack([b0, b1]).reshape(-1)


# ------------------------------------------------------------------- 16QAM
def _gray_pair_to_level(bit_pairs: np.ndarray) -> np.ndarray:
    """bit_pairs: (N, 2) array of {0,1} -> (N,) array of Gray-mapped PAM4 levels."""
    levels = np.empty(bit_pairs.shape[0])
    for (b0, b1), lvl in _GRAY_BITS_TO_LEVEL.items():
        mask = (bit_pairs[:, 0] == b0) & (bit_pairs[:, 1] == b1)
        levels[mask] = lvl
    return levels


def _level_to_gray_pair(levels: np.ndarray) -> np.ndarray:
    """Nearest-level hard decision, then reverse Gray lookup -> (N, 2) bits."""
    idx = np.argmin(np.abs(levels[:, None] - _GRAY_LEVELS_SORTED[None, :]), axis=1)
    nearest_levels = _GRAY_LEVELS_SORTED[idx]
    out = np.empty((levels.shape[0], 2), dtype=np.uint8)
    for lvl, (b0, b1) in _GRAY_LEVEL_TO_BITS.items():
        mask = nearest_levels == lvl
        out[mask, 0] = b0
        out[mask, 1] = b1
    return out


def modulate_qam16(bits: np.ndarray) -> np.ndarray:
    bits = np.asarray(bits, dtype=np.uint8).reshape(-1, 4)
    I = _gray_pair_to_level(bits[:, 0:2])
    Q = _gray_pair_to_level(bits[:, 2:4])
    return (I + 1j * Q) / np.sqrt(10)


def demodulate_qam16(symbols: np.ndarray) -> np.ndarray:
    scaled = symbols * np.sqrt(10)
    I_bits = _level_to_gray_pair(np.real(scaled))
    Q_bits = _level_to_gray_pair(np.imag(scaled))
    return np.column_stack([I_bits, Q_bits]).reshape(-1)


# --------------------------------------------------------------- dispatch
MODULATORS = {"BPSK": modulate_bpsk, "QPSK": modulate_qpsk, "16QAM": modulate_qam16}
DEMODULATORS = {"BPSK": demodulate_bpsk, "QPSK": demodulate_qpsk, "16QAM": demodulate_qam16}


def modulate(scheme: str, bits: np.ndarray) -> np.ndarray:
    return MODULATORS[scheme](bits)


def demodulate(scheme: str, symbols: np.ndarray) -> np.ndarray:
    return DEMODULATORS[scheme](symbols)
