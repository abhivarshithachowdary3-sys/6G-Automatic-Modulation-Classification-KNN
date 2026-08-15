# -*- coding: utf-8 -*-
"""
knn.py -- STEP 4 (part 2): the KNN engine used to classify modulation type.

Same vectorized-distance / distance-weighted / CV-tuned KNN engine used
elsewhere in this project: full pairwise distance matrix computed in one
batched NumPy operation (not a Python loop per query), inverse-distance
weighted voting, k selected by 5-fold cross-validation rather than a
guessed constant. See k_fold_cross_validate() below for the tuning
procedure actually used to pick k / metric / weighting per channel model.
"""
from __future__ import annotations
import numpy as np


class KNNClassifier:
    def __init__(self, k: int = 5, metric: str = "euclidean", weights: str = "distance"):
        if k < 1:
            raise ValueError("k must be >= 1")
        if metric not in ("euclidean", "manhattan", "cosine"):
            raise ValueError(f"unsupported metric: {metric}")
        if weights not in ("uniform", "distance"):
            raise ValueError(f"unsupported weights: {weights}")
        self.k, self.metric, self.weights = k, metric, weights
        self._X = self._y = self._classes = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.shape[0] < self.k:
            raise ValueError(f"k={self.k} exceeds n_train={X.shape[0]}")
        self._X, self._y = X, y
        self._classes = np.unique(y)
        return self

    def _pairwise_distances(self, Xq):
        if self.metric == "euclidean":
            q2 = np.sum(Xq ** 2, axis=1)[:, None]
            t2 = np.sum(self._X ** 2, axis=1)[None, :]
            cross = Xq @ self._X.T
            return np.sqrt(np.maximum(q2 + t2 - 2 * cross, 0.0))
        elif self.metric == "manhattan":
            return np.abs(Xq[:, None, :] - self._X[None, :, :]).sum(axis=2)
        elif self.metric == "cosine":
            qn = Xq / (np.linalg.norm(Xq, axis=1, keepdims=True) + 1e-12)
            tn = self._X / (np.linalg.norm(self._X, axis=1, keepdims=True) + 1e-12)
            return 1.0 - qn @ tn.T
        raise AssertionError

    def predict(self, Xq):
        Xq = np.asarray(Xq, dtype=float)
        if Xq.ndim == 1:
            Xq = Xq[None, :]
        dist = self._pairwise_distances(Xq)
        nn_idx = np.argpartition(dist, kth=self.k - 1, axis=1)[:, : self.k]
        preds = np.empty(Xq.shape[0], dtype=self._y.dtype)
        for i in range(Xq.shape[0]):
            idx = nn_idx[i]
            labels = self._y[idx]
            w = np.ones(self.k) if self.weights == "uniform" else 1.0 / (dist[i, idx] + 1e-6)
            scores = {}
            for lbl, weight in zip(labels, w):
                scores[lbl] = scores.get(lbl, 0.0) + weight
            preds[i] = max(scores.items(), key=lambda kv: kv[1])[0]
        return preds

    def score(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))


def train_test_split(X, y, test_ratio=0.2, seed=42):
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    idx = rng.permutation(n)
    n_test = int(n * test_ratio)
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def k_fold_indices(n, n_folds=5, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, n_folds)
    for i in range(n_folds):
        val_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(n_folds) if j != i])
        yield train_idx, val_idx


def k_fold_cross_validate(X, y, k_values, metrics=("euclidean",), weights_opts=("distance", "uniform"), n_folds=5, seed=42):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    results = []
    for metric in metrics:
        for weights in weights_opts:
            for k in k_values:
                accs = []
                for train_idx, val_idx in k_fold_indices(len(X), n_folds, seed):
                    if k > len(train_idx):
                        continue
                    clf = KNNClassifier(k=k, metric=metric, weights=weights).fit(X[train_idx], y[train_idx])
                    accs.append(clf.score(X[val_idx], y[val_idx]))
                if accs:
                    results.append({"k": k, "metric": metric, "weights": weights,
                                     "mean_cv_accuracy": float(np.mean(accs)), "std_cv_accuracy": float(np.std(accs))})
    results.sort(key=lambda r: r["mean_cv_accuracy"], reverse=True)
    return results, (results[0] if results else None)


def standardize(X, mean=None, std=None):
    X = np.asarray(X, dtype=float)
    if mean is None or std is None:
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std[std == 0] = 1.0
    return (X - mean) / std, mean, std


def evaluate(y_true, y_pred, class_labels=None):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if class_labels is None:
        class_labels = np.unique(np.concatenate([y_true, y_pred]))
    n = len(class_labels)
    label_to_i = {lbl: i for i, lbl in enumerate(class_labels)}
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[label_to_i[t], label_to_i[p]] += 1
    precisions, recalls, f1s = [], [], []
    for i in range(n):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        precisions.append(precision); recalls.append(recall); f1s.append(f1)
    accuracy = float(np.trace(cm) / cm.sum())
    return {
        "accuracy": accuracy,
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "confusion_matrix": cm.tolist(),
        "class_labels": list(class_labels),
    }
