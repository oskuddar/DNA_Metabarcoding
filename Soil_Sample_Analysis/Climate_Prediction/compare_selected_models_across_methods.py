"""Compare measurement methods for prespecified model configurations.

This script intentionally does not compare or select models. It consumes the
outer-test scores in fold_metrics.csv after the user has selected the model
configurations of scientific interest.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from benchmark_paths import OUTPUTS_DIR


MODEL_COLUMNS = ["representation", "classifier", "solver", "scaling"]
SPLIT_COLUMNS = ["repeat", "fold"]
METRIC_ALIASES = {
    "macro_recall": "recall_macro",
    "micro_recall": "recall_micro",
    "macro_f1": "f1_macro",
    "micro_f1": "f1_micro",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "For each prespecified model, compare measurement methods using "
            "paired, two-sided Nadeau–Bengio corrected resampled t-tests. This script "
            "does not compare models or select a winner."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog=(
            "Example: provide --fold-metrics, repeat --model for each selected "
            "configuration, then choose --metric and --p-adjust."
        ),
    )
    parser.add_argument(
        "--fold-metrics",
        required=True,
        help="fold_metrics.csv from run_cross_validation.py.",
    )
    parser.add_argument(
        "--model",
        action="append",
        nargs=4,
        metavar=("REPRESENTATION", "CLASSIFIER", "SOLVER", "SCALING"),
        help=(
            "One selected model as four values. Repeat this option for the "
            "second model. Example: --model binary bernoulli_nb none none"
        ),
    )
    parser.add_argument(
        "--list-options",
        action="store_true",
        help="Print available models, methods, and metric columns, then exit.",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        help=(
            "Methods and display order. If omitted, all methods in the input "
            "are used in first-appearance order."
        ),
    )
    parser.add_argument(
        "--metric",
        default="recall_macro",
        help=(
            "Any numeric fold_metrics column, e.g. recall_macro, f1_macro, "
            "recall_micro, balanced_accuracy, or a class-specific recall column."
        ),
    )
    parser.add_argument(
        "--metric-direction",
        choices=["higher", "lower"],
        default="higher",
        help="Direction used only to rank the descriptive leaderboard.",
    )
    parser.add_argument(
        "--p-adjust",
        choices=["none", "holm"],
        default="none",
        help=(
            "Optional multiplicity adjustment across the six method pairs "
            "within each selected model. Raw p-values are always retained."
        ),
    )
    ratio = parser.add_mutually_exclusive_group()
    ratio.add_argument(
        "--outer-folds",
        type=int,
        help="Outer fold count; n_test/n_train is calculated as 1/(folds-1).",
    )
    ratio.add_argument(
        "--test-train-ratio",
        type=float,
        help="Explicit n_test/n_train ratio; use 0.25 for an 80/20 split.",
    )
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--dpi", type=int, default=220)
    parser.add_argument("--output", default=str(OUTPUTS_DIR / "method_statistics"))
    return parser.parse_args()


def model_label(values: tuple[str, str, str, str] | list[str]) -> str:
    representation, classifier, solver, scaling = values
    return (
        f"{representation} | {classifier} | solver={solver} | scaling={scaling}"
    )


def holm_adjust(values: np.ndarray) -> np.ndarray:
    """Holm adjusted p-values; valid without an independence assumption."""
    order = np.argsort(values)
    ordered = values[order]
    adjusted_ordered = np.maximum.accumulate(
        ordered * (len(ordered) - np.arange(len(ordered)))
    )
    adjusted_ordered = np.minimum(adjusted_ordered, 1.0)
    adjusted = np.empty_like(adjusted_ordered)
    adjusted[order] = adjusted_ordered
    return adjusted


def resolve_metric(data: pd.DataFrame, requested: str) -> str:
    metric = METRIC_ALIASES.get(requested, requested)
    if metric not in data.columns:
        candidates = [
            column
            for column in data.columns
            if any(token in column for token in ("recall", "f1", "accuracy"))
        ]
        raise ValueError(
            f"Metric {requested!r} resolved to {metric!r}, but that column is "
            f"not present. Available relevant columns: {candidates}"
        )
    if not pd.api.types.is_numeric_dtype(data[metric]):
        raise ValueError(f"Metric column {metric!r} is not numeric.")
    return metric


def resolve_ratio(data: pd.DataFrame, args: argparse.Namespace) -> tuple[float, str]:
    if args.test_train_ratio is not None:
        ratio = float(args.test_train_ratio)
        source = "explicit --test-train-ratio"
    else:
        folds = args.outer_folds or int(data["fold"].nunique())
        if folds < 2:
            raise ValueError(
                "Cannot infer the test/train ratio from fewer than two fold "
                "labels. Supply --test-train-ratio; use 0.25 for 80/20."
            )
        ratio = 1.0 / (folds - 1)
        source = (
            "explicit --outer-folds"
            if args.outer_folds is not None
            else f"inferred from {folds} unique fold labels"
        )
    if not 0 < ratio < 1:
        raise ValueError("n_test/n_train must lie strictly between zero and one.")
    return ratio, source


def select_and_validate(
    data: pd.DataFrame,
    requested_models: list[list[str]],
    requested_methods: list[str] | None,
    metric: str,
) -> tuple[pd.DataFrame, list[tuple[str, str, str, str]], list[str]]:
    required = set(["method", *MODEL_COLUMNS, *SPLIT_COLUMNS, metric])
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")

    models = [tuple(values) for values in requested_models]
    if len(models) != len(set(models)):
        raise ValueError("The same --model configuration was supplied more than once.")

    available_models = set(
        map(tuple, data[MODEL_COLUMNS].drop_duplicates().to_numpy())
    )
    unavailable = [model for model in models if model not in available_models]
    if unavailable:
        display = "\n".join(
            f"  {' '.join(map(str, model))}" for model in sorted(available_models)
        )
        raise ValueError(
            f"Requested model(s) not found: {unavailable}.\nAvailable models:\n{display}"
        )

    methods = requested_methods or data["method"].drop_duplicates().tolist()
    if len(methods) < 2:
        raise ValueError("At least two measurement methods are required.")
    missing_methods = sorted(set(methods).difference(data["method"].unique()))
    if missing_methods:
        raise ValueError(f"Methods not present in the input: {missing_methods}")

    model_index = pd.MultiIndex.from_frame(data[MODEL_COLUMNS])
    selected = data.loc[
        model_index.isin(models) & data["method"].isin(methods),
        ["method", *MODEL_COLUMNS, *SPLIT_COLUMNS, metric],
    ].copy()
    if selected[metric].isna().any():
        raise ValueError(f"Selected rows contain missing values for {metric!r}.")
    duplicate_key = ["method", *MODEL_COLUMNS, *SPLIT_COLUMNS]
    if selected.duplicated(duplicate_key).any():
        raise ValueError(
            "Duplicate method/model/repeat/fold rows were found. Do not combine "
            "results from different training runs in one fold_metrics.csv."
        )

    expected_splits: set[tuple[object, object]] | None = None
    for model in models:
        model_mask = np.logical_and.reduce(
            [selected[column].eq(value) for column, value in zip(MODEL_COLUMNS, model)]
        )
        model_data = selected.loc[model_mask]
        for method in methods:
            method_splits = set(
                map(
                    tuple,
                    model_data.loc[
                        model_data["method"].eq(method), SPLIT_COLUMNS
                    ].to_numpy(),
                )
            )
            if not method_splits:
                raise ValueError(
                    f"No rows for method={method!r}, model={model_label(model)!r}."
                )
            if expected_splits is None:
                expected_splits = method_splits
            elif method_splits != expected_splits:
                raise ValueError(
                    "All selected method/model combinations must use exactly the "
                    "same paired repeat/fold splits."
                )
    return selected, models, methods


def make_leaderboard(
    data: pd.DataFrame,
    models: list[tuple[str, str, str, str]],
    methods: list[str],
    metric: str,
    direction: str,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for model in models:
        mask = np.logical_and.reduce(
            [data[column].eq(value) for column, value in zip(MODEL_COLUMNS, model)]
        )
        grouped = data.loc[mask].groupby("method")[metric]
        summary = grouped.agg(["mean", "std", "size"])
        for method in methods:
            rows.append(
                {
                    **dict(zip(MODEL_COLUMNS, model)),
                    "model": model_label(model),
                    "method": method,
                    "metric": metric,
                    "mean": float(summary.loc[method, "mean"]),
                    "standard_deviation": float(summary.loc[method, "std"]),
                    "n_outer_test_splits": int(summary.loc[method, "size"]),
                }
            )
    leaderboard = pd.DataFrame(rows)
    leaderboard["rank_within_model"] = (
        leaderboard.groupby("model")["mean"]
        .rank(method="min", ascending=direction == "lower")
        .astype(int)
    )
    return leaderboard.sort_values(
        ["model", "rank_within_model", "method"], kind="stable"
    )


def corrected_tests(
    data: pd.DataFrame,
    models: list[tuple[str, str, str, str]],
    methods: list[str],
    metric: str,
    test_train_ratio: float,
    confidence: float,
    alpha: float,
    p_adjust: str,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for model in models:
        mask = np.logical_and.reduce(
            [data[column].eq(value) for column, value in zip(MODEL_COLUMNS, model)]
        )
        pivot = data.loc[mask].pivot(
            index=SPLIT_COLUMNS, columns="method", values=metric
        ).sort_index()
        for method_a, method_b in combinations(methods, 2):
            differences = (pivot[method_a] - pivot[method_b]).to_numpy(dtype=float)
            n = len(differences)
            if n < 2:
                raise ValueError("At least two paired outer test splits are required.")
            mean_difference = float(np.mean(differences))
            variance = float(np.var(differences, ddof=1))
            correction = 1.0 / n + test_train_ratio
            corrected_se = float(np.sqrt(correction * variance))
            degrees_freedom = n - 1
            if corrected_se == 0:
                if mean_difference == 0:
                    t_statistic, p_value = 0.0, 1.0
                else:
                    t_statistic, p_value = np.copysign(np.inf, mean_difference), 0.0
            else:
                t_statistic = mean_difference / corrected_se
                p_value = float(
                    2.0 * student_t.sf(abs(t_statistic), df=degrees_freedom)
                )
            critical = float(
                student_t.ppf((1.0 + confidence) / 2.0, df=degrees_freedom)
            )
            margin = critical * corrected_se
            rows.append(
                {
                    **dict(zip(MODEL_COLUMNS, model)),
                    "model": model_label(model),
                    "metric": metric,
                    "method_a": method_a,
                    "method_b": method_b,
                    "mean_a": float(pivot[method_a].mean()),
                    "mean_b": float(pivot[method_b].mean()),
                    "standard_deviation_a": float(pivot[method_a].std(ddof=1)),
                    "standard_deviation_b": float(pivot[method_b].std(ddof=1)),
                    "unscaled_mean_difference_a_minus_b": mean_difference,
                    "corrected_ci_lower": mean_difference - margin,
                    "corrected_ci_upper": mean_difference + margin,
                    "confidence_level": confidence,
                    "corrected_standard_error": corrected_se,
                    "t_statistic": t_statistic,
                    "degrees_freedom": degrees_freedom,
                    "p_value_raw_two_sided": p_value,
                    "n_paired_outer_splits": n,
                    "n_test_divided_by_n_train": test_train_ratio,
                    "nadeau_bengio_variance_multiplier": correction,
                    "fraction_a_greater_than_b": float(np.mean(differences > 0)),
                    "fraction_tied": float(np.mean(differences == 0)),
                }
            )

    tests = pd.DataFrame(rows)
    tests["p_adjustment"] = p_adjust
    tests["p_value_adjusted"] = np.nan
    if p_adjust == "holm":
        for _, indices in tests.groupby("model", sort=False).groups.items():
            tests.loc[indices, "p_value_adjusted"] = holm_adjust(
                tests.loc[indices, "p_value_raw_two_sided"].to_numpy(dtype=float)
            )
    tests["significant_raw"] = tests["p_value_raw_two_sided"] < alpha
    tests["significant_adjusted"] = pd.array([pd.NA] * len(tests), dtype="boolean")
    if p_adjust != "none":
        tests["significant_adjusted"] = tests["p_value_adjusted"] < alpha
    return tests


def plot_tests(tests: pd.DataFrame, output: Path, dpi: int) -> None:
    models = tests["model"].drop_duplicates().tolist()
    figure, axes = plt.subplots(
        1,
        len(models),
        figsize=(10 * len(models), max(6, 0.85 * tests.groupby("model").size().max())),
        squeeze=False,
    )
    for axis, model in zip(axes.ravel(), models):
        plot_data = tests.loc[tests["model"].eq(model)].copy().reset_index(drop=True)
        positions = np.arange(len(plot_data))
        effects = plot_data["unscaled_mean_difference_a_minus_b"].to_numpy()
        lower = effects - plot_data["corrected_ci_lower"].to_numpy()
        upper = plot_data["corrected_ci_upper"].to_numpy() - effects
        axis.errorbar(
            effects,
            positions,
            xerr=np.vstack([lower, upper]),
            fmt="o",
            color="#24557A",
            ecolor="#5A7184",
            capsize=4,
        )
        axis.axvline(0, color="#222222", linestyle="--", linewidth=1)
        axis.set_yticks(positions)
        axis.set_yticklabels(
            [
                textwrap.fill(f"{a} minus {b}", width=28)
                for a, b in zip(plot_data["method_a"], plot_data["method_b"])
            ]
        )
        axis.set_xlabel(
            f"Unscaled mean difference in {plot_data['metric'].iloc[0]}\n"
            "(method A minus method B)"
        )
        axis.set_title(textwrap.fill(model, width=55))
        axis.grid(axis="x", color="#DDDDDD", linewidth=0.8)
        axis.set_axisbelow(True)
    figure.suptitle(
        "Measurement-method comparisons\n"
        "Nadeau–Bengio corrected confidence intervals",
        fontsize=14,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if not 0 < args.confidence < 1:
        raise ValueError("--confidence must lie strictly between zero and one.")
    if not 0 < args.alpha < 1:
        raise ValueError("--alpha must lie strictly between zero and one.")

    input_path = Path(args.fold_metrics)
    raw = pd.read_csv(input_path)
    if args.list_options:
        print("Available model configurations:")
        print(raw[MODEL_COLUMNS].drop_duplicates().to_string(index=False))
        print("\nAvailable methods:")
        print("  " + "\n  ".join(map(str, raw["method"].drop_duplicates())))
        excluded_prefixes = ("coef__", "intercept__", "support_")
        excluded_names = {
            "repeat",
            "fold",
            "selected_C",
            "selected_l1_ratio",
            "inner_best_score",
            "max_n_iter",
        }
        metrics = [
            column
            for column in raw.select_dtypes(include=[np.number, "bool"]).columns
            if column not in excluded_names
            and not column.startswith(excluded_prefixes)
        ]
        print("\nAvailable metric columns:")
        print("  " + "\n  ".join(metrics))
        return
    if not args.model:
        raise ValueError(
            "Supply at least one --model, or use --list-options to inspect the input."
        )
    metric = resolve_metric(raw, args.metric)
    selected, models, methods = select_and_validate(
        raw, args.model, args.methods, metric
    )
    ratio, ratio_source = resolve_ratio(selected, args)
    leaderboard = make_leaderboard(
        selected, models, methods, metric, args.metric_direction
    )
    tests = corrected_tests(
        selected,
        models,
        methods,
        metric,
        ratio,
        args.confidence,
        args.alpha,
        args.p_adjust,
    )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    leaderboard.to_csv(output / "method_leaderboard.csv", index=False)
    tests.to_csv(output / "method_pairwise_corrected_tests.csv", index=False)
    plot_tests(tests, output / "method_pairwise_corrected_tests.png", args.dpi)
    (output / "analysis_details.txt").write_text(
        "\n".join(
            [
                f"Input: {input_path.resolve()}",
                f"Models: {'; '.join(model_label(model) for model in models)}",
                f"Methods: {', '.join(methods)}",
                f"Metric: {metric}",
                "Test: paired, two-sided Nadeau–Bengio corrected resampled t-test",
                f"n_test/n_train: {ratio:.8g} ({ratio_source})",
                f"Confidence level: {args.confidence:.3f}",
                f"P-value adjustment: {args.p_adjust}",
                "Effect size: raw unscaled mean paired score difference (A minus B)",
                "The corrected confidence intervals are not multiplicity-adjusted.",
                "Repeated CV splits are not treated as independent; the test uses the corrected variance.",
                "A non-significant result does not establish equivalence.",
                "Inference is conditional on the study sample and its exchangeability assumptions.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print(leaderboard.to_string(index=False))
    print(f"\nOutputs written to {output.resolve()}")


if __name__ == "__main__":
    main()
