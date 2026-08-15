# -*- coding: utf-8 -*-
import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from bitgen import generate_bits, bits_for_symbols
from modulators import modulate, demodulate, BITS_PER_SYMBOL, MODULATIONS
from channels import apply_channel, eb_n0_db_to_noise_std
from features import extract_features, FEATURE_NAMES
from knn import KNNClassifier, k_fold_cross_validate
from ber import theoretical_ber, simulate_ber_point, q_function


# ---------------------------------------------------------------- bitgen
def test_generate_bits_shape_and_alphabet():
    bits = generate_bits(1000, seed=1)
    assert bits.shape == (1000,)
    assert set(np.unique(bits)).issubset({0, 1})


def test_bits_for_symbols_length():
    bits = bits_for_symbols(100, 4, seed=1)
    assert len(bits) == 400


# -------------------------------------------------------------- modulators
@pytest.mark.parametrize("scheme", MODULATIONS)
def test_unit_average_energy(scheme):
    k = BITS_PER_SYMBOL[scheme]
    bits = bits_for_symbols(50000, k, seed=5)
    symbols = modulate(scheme, bits)
    assert abs(np.mean(np.abs(symbols) ** 2) - 1.0) < 0.02


@pytest.mark.parametrize("scheme", MODULATIONS)
def test_noiseless_roundtrip_is_exact(scheme):
    k = BITS_PER_SYMBOL[scheme]
    bits = bits_for_symbols(10000, k, seed=6)
    symbols = modulate(scheme, bits)
    bits_hat = demodulate(scheme, symbols)
    assert np.array_equal(bits, bits_hat)


# -------------------------------------------------------------- channels
def test_no_channel_is_identity():
    from channels import no_channel
    s = np.array([1 + 1j, -1 - 1j])
    r, extra = apply_channel("No Channel", s, 10, 2)
    assert np.array_equal(r, s)
    assert extra is None


def test_awgn_adds_noise_with_expected_variance():
    s = np.ones(200000, dtype=complex)
    r, _ = apply_channel("AWGN", s, eb_n0_db=10, bits_per_symbol=1)
    expected_std = eb_n0_db_to_noise_std(10, 1)
    empirical_std = np.std(r.real - 1)
    assert abs(empirical_std - expected_std) / expected_std < 0.05


def test_rayleigh_returns_fading_gain():
    s = np.ones(500, dtype=complex)
    r, h = apply_channel("Rayleigh", s, eb_n0_db=15, bits_per_symbol=1)
    assert h is not None
    assert h.shape == s.shape


# -------------------------------------------------------------- features
def test_cumulant_features_match_literature_noiseless():
    expected = {"BPSK": 2.0, "QPSK": 1.0, "16QAM": 0.68}
    for scheme, target in expected.items():
        k = BITS_PER_SYMBOL[scheme]
        bits = bits_for_symbols(300000, k, seed=9)
        symbols = modulate(scheme, bits)
        feats = extract_features(symbols)
        c40n = feats[FEATURE_NAMES.index("C40n")]
        assert abs(c40n - target) < 0.03


def test_feature_vector_length():
    bits = bits_for_symbols(1000, 1, seed=1)
    symbols = modulate("BPSK", bits)
    feats = extract_features(symbols)
    assert feats.shape == (len(FEATURE_NAMES),)


# -------------------------------------------------------------- BER / theory
def test_q_function_known_value():
    assert abs(q_function(0) - 0.5) < 1e-9


def test_bpsk_awgn_matches_theory_closely():
    emp = simulate_ber_point("BPSK", "AWGN", 8, 500000, seed=42)
    theory = theoretical_ber("BPSK", "AWGN", np.array([8]))[0]
    assert abs(emp - theory) < 0.001


def test_16qam_rayleigh_theory_is_none_by_design():
    assert theoretical_ber("16QAM", "Rayleigh", np.array([10])) is None


def test_ber_decreases_with_snr():
    low = simulate_ber_point("QPSK", "AWGN", -5, 200000, seed=1)
    high = simulate_ber_point("QPSK", "AWGN", 15, 200000, seed=1)
    assert high < low


# -------------------------------------------------------------- KNN engine
def test_knn_perfect_separation():
    rng = np.random.default_rng(0)
    a = rng.normal([0, 0], 0.1, (30, 2))
    b = rng.normal([5, 5], 0.1, (30, 2))
    X = np.vstack([a, b]); y = np.array([0]*30 + [1]*30)
    clf = KNNClassifier(k=3).fit(X, y)
    assert np.mean(clf.predict(X) == y) == 1.0


def test_cv_returns_sorted_by_accuracy():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3)); y = rng.integers(0, 3, 60)
    results, best = k_fold_cross_validate(X, y, k_values=[1, 3, 5], n_folds=3)
    accs = [r["mean_cv_accuracy"] for r in results]
    assert accs == sorted(accs, reverse=True)
    assert best == results[0]
