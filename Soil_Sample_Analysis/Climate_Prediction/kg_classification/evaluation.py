"""Repeated stratified cross-validation and multiclass metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold

from .models import make_bernoulli_model


@dataclass(frozen=True)
class CVResults:
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    confusion: pd.DataFrame


def _append_metric(
    rows: list[dict],
    *,
    method: str,
    repeat: int,
    fold: int,
    metric: str,
    value: float,
    class_label: str | None = None,
) -> None:
    rows.append(
        {
            "method": method,
            "repeat": repeat,
            "fold": fold,
            "metric": metric,
            "class": class_label,
            "value": value,
        }
    )


def evaluate_repeated_cv(
    datasets: Mapping[str, pd.DataFrame],
    target: pd.Series,
    *,
    n_splits: int = 5,
    n_repeats: int = 20,
    random_state: int = 1881,
    alpha: float = 0.5,
) -> CVResults:
    """Evaluate all methods on the same repeated stratified splits."""

    if not datasets:
        raise ValueError("datasets is empty.")
    reference_index = next(iter(datasets.values())).index
    for method, X in datasets.items():
        if not X.index.equals(reference_index):
            raise ValueError(f"{method} does not have the same sample order as the other methods.")

    y = target.loc[reference_index]
    class_counts = y.value_counts()
    if class_counts.min() < n_splits:
        raise ValueError(
            f"Each class needs at least {n_splits} samples; counts are {class_counts.to_dict()}."
        )

    classes = np.sort(y.unique())
    splitter = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=random_state,
    )
    splits = list(splitter.split(np.zeros(len(y)), y))

    metric_rows: list[dict] = []
    prediction_rows: list[dict] = []
    confusion_rows: list[dict] = []

    for split_number, (train_indices, test_indices) in enumerate(splits):
        repeat = split_number // n_splits + 1
        fold = split_number % n_splits + 1
        y_train = y.iloc[train_indices]
        y_test = y.iloc[test_indices]

        for method, X in datasets.items():
            X_train = X.iloc[train_indices]
            X_test = X.iloc[test_indices]
            model = make_bernoulli_model(alpha=alpha).fit(X_train, y_train)
            prediction = model.predict(X_test)
            probability = model.predict_proba(X_test)

            # Reorder defensively so all outputs use the same class order.
            probability_order = [np.flatnonzero(model.classes_ == label)[0] for label in classes]
            probability = probability[:, probability_order]

            overall = {
                "accuracy": accuracy_score(y_test, prediction),
                "balanced_accuracy": balanced_accuracy_score(y_test, prediction),
                "log_loss": log_loss(y_test, probability, labels=classes),
            }
            try:
                overall["roc_auc_ovr_macro"] = roc_auc_score(
                    y_test,
                    probability,
                    labels=classes,
                    multi_class="ovr",
                    average="macro",
                )
            except ValueError:
                overall["roc_auc_ovr_macro"] = np.nan

            for metric, value in overall.items():
                _append_metric(
                    metric_rows,
                    method=method,
                    repeat=repeat,
                    fold=fold,
                    metric=metric,
                    value=float(value),
                )

            for average in ("macro", "weighted", "micro"):
                precision, recall, f1, _ = precision_recall_fscore_support(
                    y_test,
                    prediction,
                    labels=classes,
                    average=average,
                    zero_division=0,
                )
                for metric, value in (
                    (f"precision_{average}", precision),
                    (f"recall_{average}", recall),
                    (f"f1_{average}", f1),
                ):
                    _append_metric(
                        metric_rows,
                        method=method,
                        repeat=repeat,
                        fold=fold,
                        metric=metric,
                        value=float(value),
                    )

            precision, recall, f1, support = precision_recall_fscore_support(
                y_test,
                prediction,
                labels=classes,
                zero_division=0,
            )
            for class_index, class_label in enumerate(classes):
                for metric, values in (
                    ("precision", precision),
                    ("recall", recall),
                    ("f1", f1),
                    ("support", support),
                ):
                    _append_metric(
                        metric_rows,
                        method=method,
                        repeat=repeat,
                        fold=fold,
                        metric=metric,
                        class_label=str(class_label),
                        value=float(values[class_index]),
                    )

            for row_index, sample_id in enumerate(X_test.index):
                row = {
                    "method": method,
                    "repeat": repeat,
                    "fold": fold,
                    "sample": sample_id,
                    "truth": y_test.iloc[row_index],
                    "prediction": prediction[row_index],
                }
                row.update(
                    {
                        f"prob_{class_label}": probability[row_index, class_index]
                        for class_index, class_label in enumerate(classes)
                    }
                )
                prediction_rows.append(row)

            matrix = confusion_matrix(y_test, prediction, labels=classes)
            for true_index, true_label in enumerate(classes):
                for predicted_index, predicted_label in enumerate(classes):
                    confusion_rows.append(
                        {
                            "method": method,
                            "repeat": repeat,
                            "fold": fold,
                            "truth": true_label,
                            "prediction": predicted_label,
                            "count": int(matrix[true_index, predicted_index]),
                        }
                    )

    return CVResults(
        metrics=pd.DataFrame(metric_rows),
        predictions=pd.DataFrame(prediction_rows),
        confusion=pd.DataFrame(confusion_rows),
    )
