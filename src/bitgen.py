# -*- coding: utf-8 -*-
"""
bitgen.py -- STEP 1: Random 6G bitstream generation.

Generates i.i.d. equiprobable bits (0/1) modeling an uncoded 6G payload
source. Using a seeded PCG64 generator (NumPy's default_rng) rather than
Python's random module gives a reproducible, high-quality bitstream and
vectorized generation for the large bit counts BER simulation needs
(hundreds of thousands of bits per SNR point x 26 SNR points x 3
modulations x 3 channels).
"""
import numpy as np


def generate_bits(n_bits: int, seed: int = None) -> np.ndarray:
    """Return an (n_bits,) array of i.i.d. Bernoulli(0.5) bits as uint8."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, size=n_bits, dtype=np.uint8)


def bits_for_symbols(n_symbols: int, bits_per_symbol: int, seed: int = None) -> np.ndarray:
    """Convenience wrapper: generate exactly enough bits for n_symbols
    at the given modulation order (bits_per_symbol)."""
    return generate_bits(n_symbols * bits_per_symbol, seed=seed)
