"""Transparent NumPy reference for the original Bernoulli calculations."""

from __future__ import annotations

import numpy as np
import pandas as pd


class ReferenceBernoulliClassifier:
    """Bernoulli naïve Bayes implemented directly from the original equations."""

    def __init__(self, alpha: float = 0.5) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive.")
        self.alpha = float(alpha)

    @staticmethod
    def _as_binary(X: pd.DataFrame | np.ndarray) -> np.ndarray:
        values = X.to_numpy() if isinstance(X, pd.DataFrame) else np.asarray(X)
        if values.ndim != 2:
            raise ValueError("X must be a two-dimensional matrix.")
        return (values > 0).astype(np.float64)

    def fit(self, X: pd.DataFrame | np.ndarray, y: pd.Series | np.ndarray) -> "ReferenceBernoulliClassifier":
        binary = self._as_binary(X)
        labels = np.asarray(y)
        if binary.shape[0] != labels.shape[0]:
            raise ValueError("X and y contain different numbers of samples.")

        self.classes_, inverse = np.unique(labels, return_inverse=True)
        class_count = np.bincount(inverse, minlength=len(self.classes_)).astype(float)
        feature_count = np.vstack(
            [binary[inverse == class_index].sum(axis=0) for class_index in range(len(self.classes_))]
        )

        self.class_count_ = class_count
        self.class_prior_ = class_count / class_count.sum()
        # Beta(alpha, alpha): denominator n + 2*alpha; alpha=.5 gives n+1.
        self.feature_probability_ = (feature_count + self.alpha) / (
            class_count[:, None] + 2.0 * self.alpha
        )
        self.n_features_in_ = binary.shape[1]
        return self

    def _joint_log_likelihood(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        binary = self._as_binary(X)
        if binary.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than the fitted data.")
        present = np.log(self.feature_probability_)
        absent = np.log1p(-self.feature_probability_)
        return (
            binary @ present.T
            + (1.0 - binary) @ absent.T
            + np.log(self.class_prior_)[None, :]
        )

    def predict_log_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        joint = self._joint_log_likelihood(X)
        row_maximum = joint.max(axis=1, keepdims=True)
        log_normalizer = row_maximum + np.log(np.exp(joint - row_maximum).sum(axis=1, keepdims=True))
        return joint - log_normalizer

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        return np.exp(self.predict_log_proba(X))

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        joint = self._joint_log_likelihood(X)
        return self.classes_[joint.argmax(axis=1)]
