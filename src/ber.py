# -*- coding: utf-8 -*-
"""
ber.py -- STEP 5: Bit Error Rate, transmitted vs. received.

Monte Carlo BER
-----------------
For each (modulation, channel, Eb/N0) triple: generate bits -> modulate ->
push through the channel -> demodulate (hard decision) -> compare
recovered bits to the originally transmitted bits.

    BER_hat = (1 / N_bits) * sum_i  1[ b_i != b_hat_i ]

Theoretical (closed-form) BER, used only to validate the simulation
------------------------------------------------------------------------
Let gamma_b = E_b/N0 (linear) and Q(x) = 0.5*erfc(x/sqrt(2)).

BPSK / QPSK, AWGN (Gray-coded QPSK has the same per-bit error probability
as BPSK because the I and Q rails are independent, orthogonal BPSK
sub-channels):
    BER(gamma_b) = Q( sqrt(2 * gamma_b) )

BPSK / QPSK, Rayleigh flat fading (averaging the AWGN conditional BER over
the exponential distribution of the instantaneous SNR under Rayleigh
fading; classical closed form, e.g. Proakis, *Digital Communications*):
    BER(gamma_b) = 0.5 * ( 1 - sqrt( gamma_b / (1 + gamma_b) ) )

16-QAM, AWGN (Gray-coded square-QAM approximation, tight at moderate/high
SNR; M = 16):
    SER(gamma_b) ~= 4 * (1 - 1/sqrt(M)) * Q( sqrt( 3*log2(M)*gamma_b / (M-1) ) )
    BER(gamma_b) ~= SER(gamma_b) / log2(M)

16-QAM, Rayleigh: no compact closed form is used here. The exact
expression requires averaging the (already approximate) AWGN SER formula
over the Rayleigh SNR distribution, which does not reduce to an
elementary function for square QAM; rather than presenting an
oversimplified or silently wrong formula, this module reports Monte Carlo
BER only for that combination and says so explicitly in the report.
"""
import numpy as np
from scipy.special import erfc

from bitgen import bits_for_symbols
from modulators import BITS_PER_SYMBOL, modulate, demodulate
from channels import apply_channel


def q_function(x):
    return 0.5 * erfc(x / np.sqrt(2))


def theoretical_ber(scheme: str, channel: str, eb_n0_db_array: np.ndarray):
    gamma_b = 10 ** (np.asarray(eb_n0_db_array) / 10.0)
    if scheme in ("BPSK", "QPSK"):
        if channel == "No Channel":
            return np.zeros_like(gamma_b)  # no noise -> zero errors
        if channel == "AWGN":
            return q_function(np.sqrt(2 * gamma_b))
        if channel == "Rayleigh":
            return 0.5 * (1 - np.sqrt(gamma_b / (1 + gamma_b)))
    if scheme == "16QAM":
        M = 16
        if channel == "No Channel":
            return np.zeros_like(gamma_b)
        if channel == "AWGN":
            ser = 4 * (1 - 1 / np.sqrt(M)) * q_function(np.sqrt(3 * np.log2(M) * gamma_b / (M - 1)))
            return ser / np.log2(M)
        if channel == "Rayleigh":
            return None  # no closed form used -- see module docstring
    raise ValueError(f"no theoretical formula path for {scheme}/{channel}")


def simulate_ber_point(scheme: str, channel: str, eb_n0_db: float, n_bits: int, seed: int = None) -> float:
    k = BITS_PER_SYMBOL[scheme]
    n_bits = (n_bits // k) * k  # round down to a whole number of symbols
    bits = bits_for_symbols(n_bits // k, k, seed=seed)
    symbols = modulate(scheme, bits)
    received, _ = apply_channel(channel, symbols, eb_n0_db, k, seed=None if seed is None else seed + 1)
    bits_hat = demodulate(scheme, received)
    return float(np.mean(bits != bits_hat))


def run_ber_sweep(scheme: str, channel: str, eb_n0_db_array, n_bits_per_point: int, seed: int = 0):
    empirical = []
    for i, snr in enumerate(eb_n0_db_array):
        ber = simulate_ber_point(scheme, channel, snr, n_bits_per_point, seed=seed + i)
        empirical.append(ber)
    empirical = np.array(empirical)
    theory = theoretical_ber(scheme, channel, eb_n0_db_array)
    return empirical, theory
