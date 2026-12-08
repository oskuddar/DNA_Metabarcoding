"""Nested-CV comparison of BernoulliNB and transformed logistic models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    get_scorer,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .models import make_bernoulli_model
from .transformations import (
    binary_representation,
    clr_representation,
    proportion_representation,
)


DEFAULT_CONFIGURATIONS = (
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
)


@dataclass(frozen=True)
class ModelComparisonResults:
    summary: pd.DataFrame
    hyperparameter_counts: pd.DataFrame
    fold_metrics: pd.DataFrame
    predictions: pd.DataFrame
    confusion: pd.DataFrame


def _safe_label(label: object) -> str:
    return str(label).strip().lower().replace(" ", "_")


def classification_metrics(
    y_true: pd.Series,
    prediction: np.ndarray,
    probability: np.ndarray,
    classes: np.ndarray,
) -> dict[str, float]:
    scores: dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "log_loss": float(log_loss(y_true, probability, labels=classes)),
    }
    try:
        scores["roc_auc_ovr_macro"] = float(
            roc_auc_score(
                y_true,
                probability,
                labels=classes,
                multi_class="ovr",
                average="macro",
            )
        )
    except ValueError:
        scores["roc_auc_ovr_macro"] = np.nan

    for average in ("macro", "weighted", "micro"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true,
            prediction,
            labels=classes,
            average=average,
            zero_division=0,
        )
        scores[f"precision_{average}"] = float(precision)
        scores[f"recall_{average}"] = float(recall)
        scores[f"f1_{average}"] = float(f1)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        prediction,
        labels=classes,
        zero_division=0,
    )
    for class_index, class_label in enumerate(classes):
        suffix = _safe_label(class_label)
        scores[f"precision_{suffix}"] = float(precision[class_index])
        scores[f"recall_{suffix}"] = float(recall[class_index])
        scores[f"f1_{suffix}"] = float(f1[class_index])
        scores[f"support_{suffix}"] = float(support[class_index])
    return scores


def _make_logistic_search(
    *,
    elastic_net: bool,
    scaled: bool,
    c_grid: np.ndarray,
    l1_ratio_grid: np.ndarray,
    inner_cv: StratifiedKFold,
    random_state: int,
    n_jobs: int | None,
    scoring: str,
    l2_solver: str,
    class_weight: str | None,
    l2_max_iter: int,
    saga_max_iter: int,
) -> GridSearchCV:
    steps = []
    if scaled:
        steps.append(("scaler", StandardScaler()))
    steps.append(
        (
            "model",
            LogisticRegression(
                l1_ratio=0.0 if not elastic_net else None,
                solver="saga" if elastic_net else l2_solver,
                max_iter=saga_max_iter if elastic_net else l2_max_iter,
                class_weight=class_weight,
                random_state=random_state,
            ),
        )
    )
    parameter_grid: dict[str, object] = {"model__C": c_grid}
    if elastic_net:
        parameter_grid["model__l1_ratio"] = l1_ratio_grid
    return GridSearchCV(
        estimator=Pipeline(steps),
        param_grid=parameter_grid,
        scoring=scoring,
        cv=inner_cv,
        refit=True,
        n_jobs=n_jobs,
        return_train_score=False,
    )


def compare_models_nested_cv(
    datasets: Mapping[str, pd.DataFrame],
    target: pd.Series,
    *,
    outer_splits: int = 5,
    outer_repeats: int = 20,
    inner_splits: int = 5,
    random_state: int = 1881,
    jeffreys_alpha: float = 0.5,
    clr_delta: float = 1e-6,
    c_grid: np.ndarray | None = None,
    l1_ratio_grid: np.ndarray | None = None,
    n_jobs: int | None = -1,
    tuning_metric: str = "recall_macro",
    l2_solver: str = "newton-cg",
    class_weight: str | None = None,
    l2_max_iter: int = 1000,
    saga_max_iter: int = 10000,
    configurations: Sequence[tuple[str, str, bool]] | None = None,
) -> ModelComparisonResults:
    """Compare selected representation/model/scaling configurations per method."""

    if not datasets:
        raise ValueError("datasets is empty.")
    if configurations is None:
        configurations = DEFAULT_CONFIGURATIONS
    else:
        configurations = tuple(configurations)
        if not configurations:
            raise ValueError("configurations must contain at least one configuration.")
        invalid = [item for item in configurations if item not in DEFAULT_CONFIGURATIONS]
        if invalid:
            raise ValueError(f"Unknown model configurations: {invalid}.")
        if len(set(configurations)) != len(configurations):
            raise ValueError("configurations contains duplicate entries.")
    if c_grid is None:
        c_grid = np.logspace(-4, 4, 9)
    c_grid = np.asarray(c_grid, dtype=float)
    if c_grid.ndim != 1 or len(c_grid) == 0:
        raise ValueError("c_grid must be a non-empty one-dimensional sequence.")
    if (~np.isfinite(c_grid)).any() or (c_grid <= 0).any():
        raise ValueError("Every C value must be finite and strictly positive.")
    c_grid = np.unique(c_grid)
    if l1_ratio_grid is None:
        l1_ratio_grid = np.array([0.25, 0.50, 0.75])
    l1_ratio_grid = np.asarray(l1_ratio_grid, dtype=float)
    if ((l1_ratio_grid <= 0) | (l1_ratio_grid >= 1)).any():
        raise ValueError("l1_ratio values must lie strictly between zero and one.")
    try:
        get_scorer(tuning_metric)
    except ValueError as error:
        raise ValueError(
            f"Unknown tuning metric {tuning_metric!r}. Use a valid scikit-learn "
            "scoring name such as 'recall_macro', 'f1_macro', "
            "'balanced_accuracy', or 'accuracy'."
        ) from error
    if l2_solver not in {"newton-cg", "lbfgs", "saga"}:
        raise ValueError("l2_solver must be 'newton-cg', 'lbfgs', or 'saga'.")
    if class_weight not in {None, "balanced"}:
        raise ValueError("class_weight must be None or 'balanced'.")
    if l2_max_iter < 1 or saga_max_iter < 1:
        raise ValueError("Maximum iteration values must be positive integers.")

    reference_index = next(iter(datasets.values())).index
    for method, X in datasets.items():
        if not X.index.equals(reference_index):
            raise ValueError(f"{method} does not have the common sample order.")
    y = target.loc[reference_index]
    class_counts = y.value_counts()
    required = max(outer_splits, inner_splits)
    if class_counts.min() < required:
        raise ValueError(
            f"Each class needs at least {required} samples; counts are {class_counts.to_dict()}."
        )

    classes = np.sort(y.unique())
    required_representations = {item[0] for item in configurations}
    representations: dict[str, dict[str, pd.DataFrame]] = {}
    for method, X in datasets.items():
        method_representations: dict[str, pd.DataFrame] = {}
        if "binary" in required_representations:
            method_representations["binary"] = binary_representation(X)
        if "proportion" in required_representations:
            method_representations["proportion"] = proportion_representation(X)
        if "clr" in required_representations:
            method_representations["clr"] = clr_representation(X, delta=clr_delta)
        representations[method] = method_representations
    outer_cv = RepeatedStratifiedKFold(
        n_splits=outer_splits,
        n_repeats=outer_repeats,
        random_state=random_state,
    )
    outer_indices = list(outer_cv.split(np.zeros(len(y)), y))
    metric_rows: list[dict] = []
    prediction_rows: list[dict] = []
    confusion_rows: list[dict] = []

    for split_number, (train_indices, test_indices) in enumerate(outer_indices):
        repeat = split_number // outer_splits + 1
        fold = split_number % outer_splits + 1
        y_train = y.iloc[train_indices]
        y_test = y.iloc[test_indices]
        inner_cv = StratifiedKFold(
            n_splits=inner_splits,
            shuffle=True,
            random_state=random_state + split_number,
        )

        for method, method_representations in representations.items():
            for representation, classifier, scaled in configurations:
                X = method_representations[representation]
                X_train = X.iloc[train_indices]
                X_test = X.iloc[test_indices]

                if classifier == "bernoulli_nb":
                    fitted_model = make_bernoulli_model(alpha=jeffreys_alpha).fit(
                        X_train, y_train
                    )
                    selected_c = np.nan
                    selected_l1_ratio = np.nan
                    inner_best_score = np.nan
                    selected_c_at_boundary = False
                    max_n_iter = np.nan
                    reached_max_iter = False
                    coefficient_values: dict[str, float] = {}
                else:
                    elastic_net = classifier == "logistic_elasticnet"
                    search = _make_logistic_search(
                        elastic_net=elastic_net,
                        scaled=scaled,
                        c_grid=c_grid,
                        l1_ratio_grid=l1_ratio_grid,
                        inner_cv=inner_cv,
                        random_state=random_state,
                        n_jobs=n_jobs,
                        scoring=tuning_metric,
                        l2_solver=l2_solver,
                        class_weight=class_weight,
                        l2_max_iter=l2_max_iter,
                        saga_max_iter=saga_max_iter,
                    )
                    fitted_model = search.fit(X_train, y_train)
                    selected_c = float(search.best_params_["model__C"])
                    inner_best_score = float(search.best_score_)
                    selected_c_at_boundary = bool(
                        np.isclose(selected_c, c_grid[0])
                        or np.isclose(selected_c, c_grid[-1])
                    )
                    selected_l1_ratio = (
                        float(search.best_params_["model__l1_ratio"])
                        if elastic_net
                        else np.nan
                    )
                    logistic = search.best_estimator_.named_steps["model"]
                    max_n_iter = int(np.max(logistic.n_iter_))
                    configured_max_iter = saga_max_iter if elastic_net else l2_max_iter
                    reached_max_iter = max_n_iter >= configured_max_iter
                    coefficient_values = {}
                    for class_index, class_label in enumerate(logistic.classes_):
                        class_name = str(class_label)
                        coefficient_values[f"intercept__{class_name}"] = float(
                            logistic.intercept_[class_index]
                        )
                        for feature_index, feature_name in enumerate(X.columns):
                            coefficient_values[
                                f"coef__{class_name}__{feature_name}"
                            ] = float(logistic.coef_[class_index, feature_index])

                prediction = fitted_model.predict(X_test)
                probability = fitted_model.predict_proba(X_test)
                model_classes = fitted_model.classes_
                probability_order = [
                    np.flatnonzero(model_classes == label)[0] for label in classes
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
                        else l2_solver
                    ),
                    "scaling": "standard" if scaled else "none",
                    "tuning_metric": (
                        "none" if classifier == "bernoulli_nb" else tuning_metric
                    ),
                    "class_weight": (
                        "not_applicable"
                        if classifier == "bernoulli_nb"
                        else class_weight or "none"
                    ),
                    "repeat": repeat,
                    "fold": fold,
                }
                metric_rows.append(
                    {
                        **identity,
                        "selected_C": selected_c,
                        "selected_l1_ratio": selected_l1_ratio,
                        "inner_best_score": inner_best_score,
                        "selected_C_at_grid_boundary": selected_c_at_boundary,
                        "max_n_iter": max_n_iter,
                        "reached_max_iter": reached_max_iter,
                        **classification_metrics(y_test, prediction, probability, classes),
                        **coefficient_values,
                    }
                )

                for row_index, sample_id in enumerate(X_test.index):
                    prediction_rows.append(
                        {
                            **identity,
                            "sample": sample_id,
                            "truth": y_test.iloc[row_index],
                            "prediction": prediction[row_index],
                            **{
                                f"prob_{_safe_label(class_label)}": probability[
                                    row_index, class_index
                                ]
                                for class_index, class_label in enumerate(classes)
                            },
                        }
                    )

                matrix = confusion_matrix(y_test, prediction, labels=classes)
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

    fold_metrics = pd.DataFrame(metric_rows)
    group_columns = [
        "method",
        "representation",
        "classifier",
        "solver",
        "scaling",
        "tuning_metric",
        "class_weight",
    ]
    excluded = set(
        group_columns
        + ["repeat", "fold", "selected_C", "selected_l1_ratio"]
    )
    numeric_metrics = [
        column
        for column in fold_metrics.columns
        if column not in excluded
        and not column.startswith("coef__")
        and not column.startswith("intercept__")
    ]
    summary = (
        fold_metrics.groupby(group_columns, sort=False)[numeric_metrics]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join(part for part in column if part)
        if isinstance(column, tuple)
        else column
        for column in summary.columns
    ]
    selected_c_summary = (
        fold_metrics.dropna(subset=["selected_C"])
        .groupby(group_columns, sort=False)["selected_C"]
        .agg(selected_C_median="median", selected_C_min="min", selected_C_max="max")
        .reset_index()
    )
    summary = summary.merge(selected_c_summary, on=group_columns, how="left")
    selected_l1_summary = (
        fold_metrics.dropna(subset=["selected_l1_ratio"])
        .groupby(group_columns, sort=False)["selected_l1_ratio"]
        .agg(
            selected_l1_ratio_median="median",
            selected_l1_ratio_min="min",
            selected_l1_ratio_max="max",
        )
        .reset_index()
    )
    summary = summary.merge(selected_l1_summary, on=group_columns, how="left")

    logistic_selections = fold_metrics.dropna(subset=["selected_C"]).copy()
    selection_columns = group_columns + ["selected_C", "selected_l1_ratio"]
    hyperparameter_counts = (
        logistic_selections.groupby(selection_columns, dropna=False, sort=False)
        .size()
        .rename("selection_count")
        .reset_index()
    )
    totals = hyperparameter_counts.groupby(group_columns)["selection_count"].transform(
        "sum"
    )
    hyperparameter_counts["selection_fraction"] = (
        hyperparameter_counts["selection_count"] / totals
    )
    hyperparameter_counts["C_is_grid_boundary"] = (
        np.isclose(hyperparameter_counts["selected_C"], c_grid[0])
        | np.isclose(hyperparameter_counts["selected_C"], c_grid[-1])
    )

    return ModelComparisonResults(
        summary=summary,
        hyperparameter_counts=hyperparameter_counts,
        fold_metrics=fold_metrics,
        predictions=pd.DataFrame(prediction_rows),
        confusion=pd.DataFrame(confusion_rows),
    )
