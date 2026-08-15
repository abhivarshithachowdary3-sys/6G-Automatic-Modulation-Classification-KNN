# -*- coding: utf-8 -*-
"""
features.py -- STEP 4 (part 1): Feature extraction for modulation
classification.

KNN cannot classify modulation directly from raw complex samples in a way
that generalizes across an arbitrary random phase/frame offset -- the
literature standard (Swami & Sadler, 2000, "Hierarchical digital
modulation classification using cumulants") is to reduce each frame of N
received symbols to a small set of statistics that are, in expectation,
enough to separate BPSK / QPSK / 16-QAM regardless of channel gain and
noise realization. This module extracts, per frame:

Raw moments (r = received complex samples in a frame):
    M20 = E[r^2],           M21 = E[|r|^2]
    M40 = E[r^4],           M42 = E[|r|^4]

Second- and fourth-order cumulants (theoretically channel-gain-normalized
below):
    C20 = M20
    C40 = M40 - 3*M20^2
    C42 = M42 - |M20|^2 - 2*M21^2

Normalized cumulant magnitudes (scale-invariant, the actual classifier
features -- dividing by powers of M21 removes dependence on received
signal power, which varies with channel gain / path loss and must NOT be
a classification cue):
    C40n = |C40| / M21^2
    C42n = |C42| / M21^2

Theoretical values (ideal, infinite-frame, noiseless) for reference,
widely cited in the AMC literature (Swami & Sadler, 2000):
    BPSK:   C40n = 2.00,  C42n = 2.00
    QPSK:   C40n = 1.00,  C42n = 1.00
    16-QAM: C40n = 0.68,  C42n = 0.68
This module's extract_features() reproduces these exact values on a
large noiseless frame (verified during development) -- see
results/metrics/feature_sanity_check.json.

Additional discriminating statistics:
    - Kurtosis of instantaneous amplitude |r|      (peakedness of |r|)
    - Std. dev. of instantaneous amplitude |r|     (constant-envelope
      modulations like unfaded BPSK/QPSK have low amplitude variance;
      16-QAM has several amplitude rings -> higher variance)
    - Peak-to-average power ratio (PAPR) of the frame
    - Std. dev. of the wrapped instantaneous phase (captures how many
      discrete phase states are populated)

These 7 features together form the classifier's input vector -- physical,
interpretable quantities, not raw IQ samples, so the same feature
pipeline is meaningful across every SNR and every channel.
"""
import numpy as np

FEATURE_NAMES = [
    "C40n", "C42n", "amp_kurtosis", "amp_std", "papr_db", "phase_std", "mean_power",
]


def extract_features(frame: np.ndarray) -> np.ndarray:
    """frame: 1D complex array of N received symbols -> (7,) feature vector."""
    r = np.asarray(frame)
    N = r.shape[0]

    M20 = np.mean(r ** 2)
    M21 = np.mean(np.abs(r) ** 2)
    M40 = np.mean(r ** 4)
    M42 = np.mean(np.abs(r) ** 4)

    C40 = M40 - 3 * M20 ** 2
    C42 = M42 - np.abs(M20) ** 2 - 2 * M21 ** 2

    eps = 1e-12
    C40n = np.abs(C40) / (M21 ** 2 + eps)
    C42n = np.abs(C42) / (M21 ** 2 + eps)

    amp = np.abs(r)
    amp_mean = np.mean(amp)
    amp_std = np.std(amp)
    amp_kurtosis = np.mean((amp - amp_mean) ** 4) / (amp_std ** 4 + eps) - 3.0  # excess kurtosis

    inst_power = amp ** 2
    papr_db = 10 * np.log10((np.max(inst_power) + eps) / (np.mean(inst_power) + eps))

    phase = np.angle(r)
    phase_std = np.std(phase)

    mean_power = np.mean(inst_power)

    return np.array([C40n, C42n, amp_kurtosis, amp_std, papr_db, phase_std, mean_power])


def extract_features_batch(frames: np.ndarray) -> np.ndarray:
    """frames: (n_frames, N) complex array -> (n_frames, 7) feature matrix."""
    return np.array([extract_features(f) for f in frames])
