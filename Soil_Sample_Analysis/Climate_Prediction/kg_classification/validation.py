"""Equivalence checks between the NumPy reference and scikit-learn."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from .models import make_bernoulli_model
from .reference import ReferenceBernoulliClassifier


@dataclass(frozen=True)
class EquivalenceResult:
    summary: pd.DataFrame
    probabilities: Mapping[str, pd.DataFrame]


def check_equivalence(
    datasets: Mapping[str, pd.DataFrame],
    target: pd.Series,
    *,
    alpha: float = 0.5,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> EquivalenceResult:
    """Fit both implementations on all data and fail on any material difference."""

    summaries = []
    probability_tables: dict[str, pd.DataFrame] = {}

    for method, X in datasets.items():
        y = target.loc[X.index]
        reference = ReferenceBernoulliClassifier(alpha=alpha).fit(X, y)
        sklearn_model = make_bernoulli_model(alpha=alpha).fit(X, y)

        np.testing.assert_array_equal(reference.classes_, sklearn_model.classes_)
        np.testing.assert_allclose(
            reference.class_prior_,
            np.exp(sklearn_model.class_log_prior_),
            rtol=rtol,
            atol=atol,
        )
        np.testing.assert_allclose(
            reference.feature_probability_,
            np.exp(sklearn_model.feature_log_prob_),
            rtol=rtol,
            atol=atol,
        )

        reference_probability = reference.predict_proba(X)
        sklearn_probability = sklearn_model.predict_proba(X)
        np.testing.assert_allclose(
            reference_probability,
            sklearn_probability,
            rtol=rtol,
            atol=atol,
        )

        reference_prediction = reference.predict(X)
        sklearn_prediction = sklearn_model.predict(X)
        np.testing.assert_array_equal(reference_prediction, sklearn_prediction)

        reference_confusion = confusion_matrix(y, reference_prediction, labels=reference.classes_)
        sklearn_confusion = confusion_matrix(y, sklearn_prediction, labels=sklearn_model.classes_)
        np.testing.assert_array_equal(reference_confusion, sklearn_confusion)

        reference_prf = precision_recall_fscore_support(
            y, reference_prediction, labels=reference.classes_, zero_division=0
        )
        sklearn_prf = precision_recall_fscore_support(
            y, sklearn_prediction, labels=sklearn_model.classes_, zero_division=0
        )
        for reference_values, sklearn_values in zip(reference_prf, sklearn_prf):
            np.testing.assert_allclose(reference_values, sklearn_values, rtol=rtol, atol=atol)

        max_probability_difference = float(np.max(np.abs(reference_probability - sklearn_probability)))
        probability_tables[method] = pd.DataFrame(
            sklearn_probability,
            index=X.index,
            columns=sklearn_model.classes_,
        ).assign(truth=y, prediction=sklearn_prediction)
        summaries.append(
            {
                "method": method,
                "status": "PASS",
                "samples": len(X),
                "families": X.shape[1],
                "accuracy": accuracy_score(y, sklearn_prediction),
                "max_probability_difference": max_probability_difference,
            }
        )

    return EquivalenceResult(summary=pd.DataFrame(summaries), probabilities=probability_tables)
