# -*- coding: utf-8 -*-
"""
classification.py -- STEP 4: KNN modulation classification, per channel.

Trains one KNN classifier per channel dataset (No Channel / AWGN /
Rayleigh), each classifying a received frame's 7-feature vector
(features.py) into {BPSK, QPSK, 16QAM}. For each channel:

  1. Standardize features (zero mean, unit variance per feature) using
     TRAINING-set statistics only.
  2. 5-fold cross-validation over k in [1..25], metric in
     {euclidean, manhattan, cosine}, weights in {distance, uniform} to
     pick the best-performing configuration -- "trained to its best
     possible level" means an actual search, not a guessed k.
  3. Refit on the full training split with the winning config, evaluate
     once on the held-out test split (accuracy, macro-F1, confusion
     matrix).
  4. Break down test accuracy by Eb/N0 bucket, since a single aggregate
     accuracy hides the (expected, physically meaningful) fact that
     classification is much harder at low SNR than at high SNR.
"""
import os
import json
import numpy as np
import pandas as pd

from knn import KNNClassifier, standardize, evaluate, k_fold_cross_validate
from features import FEATURE_NAMES

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHANNEL_DIR = os.path.join(ROOT, "data", "channel_datasets")
RESULTS_DIR = os.path.join(ROOT, "results", "metrics")


def _split_with_snr(X, y, snr, test_ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_test = int(len(X) * test_ratio)
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx], snr[train_idx], snr[test_idx]


def train_classifier_for_channel(channel: str, csv_name: str):
    path = os.path.join(CHANNEL_DIR, csv_name)
    df = pd.read_csv(path)

    X = df[FEATURE_NAMES].to_numpy(dtype=float)
    y = df["modulation"].to_numpy()
    snr = df["snr_db"].to_numpy()

    X_train, X_test, y_train, y_test, snr_train, snr_test = _split_with_snr(X, y, snr, seed=42)

    X_train_std, mean, std = standardize(X_train)
    X_test_std, _, _ = standardize(X_test, mean, std)

    cv_results, best_cfg = k_fold_cross_validate(
        X_train_std, y_train,
        k_values=range(1, 26),
        metrics=("euclidean", "manhattan", "cosine"),
        weights_opts=("distance", "uniform"),
        n_folds=5,
    )

    clf = KNNClassifier(k=best_cfg["k"], metric=best_cfg["metric"], weights=best_cfg["weights"])
    clf.fit(X_train_std, y_train)
    y_pred = clf.predict(X_test_std)
    metrics = evaluate(y_test, y_pred, class_labels=["BPSK", "QPSK", "16QAM"])

    acc_by_snr = {}
    for s in sorted(np.unique(snr_test)):
        mask = snr_test == s
        acc_by_snr[int(s)] = float(np.mean(y_pred[mask] == y_test[mask]))

    result = {
        "channel": channel,
        "n_train": len(y_train),
        "n_test": len(y_test),
        "best_config": best_cfg,
        "cv_results_full": cv_results,
        "test_metrics": metrics,
        "accuracy_by_snr_db": acc_by_snr,
        "feature_names": FEATURE_NAMES,
    }
    print(f"[Step 4] {channel}: best k={best_cfg['k']}, metric={best_cfg['metric']}, "
          f"weights={best_cfg['weights']}  |  test accuracy={metrics['accuracy']:.4f}  "
          f"macro-F1={metrics['macro_f1']:.4f}")
    return result, clf, (mean, std)


def run_all():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    channel_files = {
        "No Channel": "no_channel_dataset.csv",
        "AWGN": "awgn_dataset.csv",
        "Rayleigh": "rayleigh_dataset.csv",
    }
    all_results = {}
    for channel, csv_name in channel_files.items():
        result, clf, scaler = train_classifier_for_channel(channel, csv_name)
        all_results[channel] = result

    out_path = os.path.join(RESULTS_DIR, "classification_report.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[Step 4] Wrote {out_path}")
    return all_results


if __name__ == "__main__":
    run_all()
