"""Full-data diagnostic comparison used before cross-validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .model_comparison import classification_metrics
from .models import make_bernoulli_model
from .transformations import build_representations


@dataclass(frozen=True)
class FullComparisonResults:
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    confusion: pd.DataFrame


def compare_models_on_full_data(
    datasets: Mapping[str, pd.DataFrame],
    target: pd.Series,
    *,
    logistic_c: float = 1.0,
    elastic_net_l1_ratio: float = 0.5,
    jeffreys_alpha: float = 0.5,
    clr_delta: float = 1e-6,
    random_state: int = 1881,
) -> FullComparisonResults:
    """Fit all ten configurations to all data for diagnostic comparison.

    These are resubstitution/training metrics. They confirm that the complete
    workflow runs and show its behavior, but they are not unbiased estimates of
    predictive performance.
    """

    if logistic_c <= 0:
        raise ValueError("logistic_c must be positive.")
    if not 0 < elastic_net_l1_ratio < 1:
        raise ValueError("elastic_net_l1_ratio must lie strictly between 0 and 1.")
    reference_index = next(iter(datasets.values())).index
    for method, X in datasets.items():
        if not X.index.equals(reference_index):
            raise ValueError(f"{method} does not have the common sample order.")
    y = target.loc[reference_index]
    classes = np.sort(y.unique())

    configurations = [
        ("binary", "bernoulli_nb", False),
        ("binary", "logistic_l2", False),
        ("binary", "logistic_l2", True),
        ("proportion", "logistic_l2", False),
        ("proportion", "logistic_l2", True),
        ("clr", "logistic_l2", False),
        ("clr", "logistic_l2", True),
        ("binary", "logistic_elasticnet", True),
        ("proportion", "logistic_elasticnet", True),
        ("clr", "logistic_elasticnet", True),
    ]
    metric_rows: list[dict] = []
    prediction_rows: list[dict] = []
    confusion_rows: list[dict] = []

    for method, raw_X in datasets.items():
        representations = build_representations(raw_X, clr_delta=clr_delta)
        for representation, classifier, scaled in configurations:
            X = representations[representation]
            if classifier == "bernoulli_nb":
                model = make_bernoulli_model(alpha=jeffreys_alpha)
                regularization_c = np.nan
                regularization_l1_ratio = np.nan
            else:
                elastic_net = classifier == "logistic_elasticnet"
                steps = []
                if scaled:
                    steps.append(("scaler", StandardScaler()))
                steps.append(
                    (
                        "model",
                        LogisticRegression(
                            solver="saga" if elastic_net else "newton-cg",
                            C=logistic_c,
                            l1_ratio=0.0 if not elastic_net else None,
                            max_iter=10000 if elastic_net else 1000,
                            random_state=random_state,
                        ),
                    )
                )
                model = Pipeline(steps)
                regularization_c = logistic_c
                regularization_l1_ratio = (
                    elastic_net_l1_ratio if elastic_net else np.nan
                )

            model.fit(X, y)
            prediction = model.predict(X)
            probability = model.predict_proba(X)
            probability_order = [
                np.flatnonzero(model.classes_ == label)[0] for label in classes
            ]
            probability = probability[:, probability_order]

            identity = {
                "method": method,
                "representation": representation,
                "classifier": classifier,
                "solver": (
                    "none"
                    if classifier == "bernoulli_nb"
                    else "saga"
                    if classifier == "logistic_elasticnet"
                    else "newton-cg"
                ),
                "scaling": "standard" if scaled else "none",
            }
            metric_rows.append(
                {
                    **identity,
                    "evaluation": "full_data_training",
                    "C": regularization_c,
                    "l1_ratio": regularization_l1_ratio,
                    **classification_metrics(y, prediction, probability, classes),
                }
            )

            for row_index, sample_id in enumerate(X.index):
                prediction_rows.append(
                    {
                        **identity,
                        "sample": sample_id,
                        "truth": y.iloc[row_index],
                        "prediction": prediction[row_index],
                        **{
                            f"prob_{str(label).lower()}": probability[row_index, class_index]
                            for class_index, label in enumerate(classes)
                        },
                    }
                )

            matrix = confusion_matrix(y, prediction, labels=classes)
            for true_index, true_label in enumerate(classes):
                for predicted_index, predicted_label in enumerate(classes):
                    confusion_rows.append(
                        {
                            **identity,
                            "truth": true_label,
                            "prediction": predicted_label,
                            "count": int(matrix[true_index, predicted_index]),
                        }
                    )

    return FullComparisonResults(
        metrics=pd.DataFrame(metric_rows),
        predictions=pd.DataFrame(prediction_rows),
        confusion=pd.DataFrame(confusion_rows),
    )
