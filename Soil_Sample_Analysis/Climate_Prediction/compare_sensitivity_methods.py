"""Compare measurement methods across sensitivity-analysis runs.

This wrapper reuses the paired, two-sided Nadeau–Bengio corrected resampled
t-test from
``compare_selected_models_across_methods.py``. It does not compare models or
thresholds to each other; each contrast compares methods within one model,
threshold, taxonomic level, metric, repeat, and outer fold.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile

from benchmark_paths import OUTPUTS_DIR

# Keep standalone plotting functional when the user's home cache is read-only.
_CACHE_ROOT = Path(tempfile.gettempdir()) / "chapter4_statistical_comparison"
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT / "cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare_selected_models_across_methods import (
    MODEL_COLUMNS,
    corrected_tests,
    holm_adjust,
    make_leaderboard,
    model_label,
    resolve_metric,
    select_and_validate,
)


DEFAULT_RUNS = (
    ("Family", "0.00040", str(OUTPUTS_DIR / "cross_validation/fold_metrics.csv")),
    (
        "Family",
        "0.00100",
        str(OUTPUTS_DIR / "sensitivity_family/threshold_0.001/fold_metrics.csv"),
    ),
    (
        "Family",
        "0.01000",
        str(OUTPUTS_DIR / "sensitivity_family/threshold_0.01/fold_metrics.csv"),
    ),
    (
        "Genus",
        "0.00040",
        str(OUTPUTS_DIR / "sensitivity_genus/threshold_4e-04/fold_metrics.csv"),
    ),
    (
        "Genus",
        "0.00100",
        str(OUTPUTS_DIR / "sensitivity_genus/threshold_0.001/fold_metrics.csv"),
    ),
    (
        "Genus",
        "0.01000",
        str(OUTPUTS_DIR / "sensitivity_genus/threshold_0.01/fold_metrics.csv"),
    ),
)
DEFAULT_MODELS = (
    ("binary", "bernoulli_nb", "none", "none"),
    ("proportion", "logistic_l2", "newton-cg", "none"),
)
DEFAULT_METRICS = (
    "recall_macro",
    "recall_arid",
    "recall_cold",
    "recall_temperate",
)
DEFAULT_FAMILY_METHODS = ("trnl", "its2", "trnl_its2", "morph")
DEFAULT_GENUS_METHODS = ("trnl", "its2", "trnl_its2")
METHOD_LABELS = {
    "trnl": "trnL",
    "its2": "ITS2",
    "trnl_its2": "combined trnL+ITS2",
    "morph": "morphology",
}
METRIC_LABELS = {
    "recall_macro": "Macro recall",
    "recall_arid": "Arid recall",
    "recall_cold": "Cold recall",
    "recall_temperate": "Temperate recall",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare measurement methods across family/genus thresholds using "
            "paired, two-sided Nadeau–Bengio corrected resampled t-tests."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--run",
        action="append",
        nargs=3,
        metavar=("TAXONOMIC_LEVEL", "THRESHOLD", "FOLD_METRICS"),
        help="Run metadata; repeat to override the six documented default runs.",
    )
    parser.add_argument(
        "--model",
        action="append",
        nargs=4,
        metavar=("REPRESENTATION", "CLASSIFIER", "SOLVER", "SCALING"),
        help=(
            "Model configuration; repeat for multiple models. Defaults to "
            "binary BernoulliNB and unscaled proportional L2 logistic regression."
        ),
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=list(DEFAULT_METRICS),
        help="Outer-fold metric columns to test.",
    )
    parser.add_argument(
        "--family-methods",
        nargs="+",
        default=list(DEFAULT_FAMILY_METHODS),
        help="Family-level methods and pairwise-comparison order.",
    )
    parser.add_argument(
        "--genus-methods",
        nargs="+",
        default=list(DEFAULT_GENUS_METHODS),
        help="Genus-level methods and pairwise-comparison order.",
    )
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument(
        "--p-adjust",
        choices=["none", "holm"],
        default="holm",
        help="Multiplicity adjustment; raw p-values are always retained.",
    )
    parser.add_argument(
        "--holm-scope",
        choices=[
            "model_level",
            "model_level_metric",
            "model_level_threshold_metric",
            "global",
        ],
        default="model_level_threshold_metric",
        help=(
            "P-value family for Holm adjustment. The default is per-condition: "
            "method pairs are adjusted separately within each model, taxonomic "
            "level, threshold, and metric."
        ),
    )
    parser.add_argument("--dpi", type=int, default=240)
    parser.add_argument("--output", default=str(OUTPUTS_DIR / "sensitivity_method_statistics"))
    return parser.parse_args()


def _sample_count(fold_metrics_path: Path) -> int:
    directory = fold_metrics_path.parent
    cohort = directory / "analysis_cohort.csv"
    if cohort.exists():
        return len(pd.read_csv(cohort))
    predictions = directory / "predictions.csv"
    if predictions.exists():
        return int(pd.read_csv(predictions, usecols=["sample"])["sample"].nunique())
    raise FileNotFoundError(
        f"Cannot determine N because {cohort} and {predictions} are both missing."
    )


def _adjustment_groups(scope: str) -> list[str]:
    if scope == "global":
        return []
    columns = [*MODEL_COLUMNS, "taxonomic_level"]
    if scope in {"model_level_metric", "model_level_threshold_metric"}:
        columns.append("metric")
    if scope == "model_level_threshold_metric":
        columns.append("threshold")
    return columns


def apply_p_adjustment(
    tests: pd.DataFrame,
    *,
    method: str,
    scope: str,
    alpha: float,
) -> pd.DataFrame:
    output = tests.copy()
    output["p_adjustment"] = method
    output["holm_scope"] = scope if method == "holm" else "not_applicable"
    output["p_value_adjusted"] = np.nan
    if method == "holm":
        group_columns = _adjustment_groups(scope)
        groups = [("global", output.index)] if not group_columns else output.groupby(
            group_columns, sort=False
        ).groups.items()
        for _, indices in groups:
            output.loc[indices, "p_value_adjusted"] = holm_adjust(
                output.loc[indices, "p_value_raw_two_sided"].to_numpy(dtype=float)
            )
    output["significant_raw"] = output["p_value_raw_two_sided"] < alpha
    output["significant_adjusted"] = (
        output["p_value_adjusted"] < alpha
        if method == "holm"
        else output["significant_raw"]
    )
    effect = output["unscaled_mean_difference_a_minus_b"]
    output["higher_scoring_method"] = np.where(
        effect > 0,
        output["method_a"],
        np.where(effect < 0, output["method_b"], "tie"),
    )
    output["lower_scoring_method"] = np.where(
        effect > 0,
        output["method_b"],
        np.where(effect < 0, output["method_a"], "tie"),
    )
    output["absolute_mean_difference"] = effect.abs()
    output["conclusion"] = np.where(
        output["significant_adjusted"],
        output["higher_scoring_method"] + " significantly higher",
        "no significant difference",
    )
    return output


def run_all_tests(
    runs: list[tuple[str, str, str]],
    models: list[tuple[str, str, str, str]],
    metrics: list[str],
    family_methods: list[str],
    genus_methods: list[str],
    ratio: float,
    confidence: float,
    alpha: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    test_tables: list[pd.DataFrame] = []
    leaderboard_tables: list[pd.DataFrame] = []
    for level_value, threshold, input_value in runs:
        level = str(level_value).title()
        if level not in {"Family", "Genus"}:
            raise ValueError(f"Taxonomic level must be Family or Genus: {level_value!r}")
        methods = family_methods if level == "Family" else genus_methods
        input_path = Path(input_value).expanduser()
        raw = pd.read_csv(input_path)
        sample_count = _sample_count(input_path)
        for requested_metric in metrics:
            metric = resolve_metric(raw, requested_metric)
            selected, validated_models, validated_methods = select_and_validate(
                raw, [list(model) for model in models], methods, metric
            )
            tests = corrected_tests(
                selected,
                validated_models,
                validated_methods,
                metric,
                ratio,
                confidence,
                alpha,
                "none",
            )
            tests["taxonomic_level"] = level
            tests["threshold"] = str(threshold)
            tests["N"] = sample_count
            tests["input_fold_metrics"] = str(input_path)
            test_tables.append(tests)

            leaderboard = make_leaderboard(
                selected,
                validated_models,
                validated_methods,
                metric,
                "higher",
            )
            leaderboard["taxonomic_level"] = level
            leaderboard["threshold"] = str(threshold)
            leaderboard["N"] = sample_count
            leaderboard_tables.append(leaderboard)
    return (
        pd.concat(test_tables, ignore_index=True),
        pd.concat(leaderboard_tables, ignore_index=True),
    )


def plot_significant_comparisons(
    tests: pd.DataFrame,
    output: Path,
    dpi: int,
) -> bool:
    significant = tests.loc[tests["significant_adjusted"]].copy()
    if significant.empty:
        return False
    significant = significant.sort_values(
        ["taxonomic_level", "metric", "threshold", *MODEL_COLUMNS, "method_a", "method_b"],
        kind="stable",
    ).reset_index(drop=True)
    row_count = len(significant)
    y = np.arange(row_count, dtype=float) * 2.0
    figure, (means_axis, effects_axis) = plt.subplots(
        1,
        2,
        figsize=(15, max(5.5, 2.0 * row_count + 2.5)),
        gridspec_kw={"width_ratios": [1.05, 1.0]},
        layout="constrained",
    )
    labels: list[str] = []
    for index, row in significant.iterrows():
        classifier = "BernoulliNB" if row["classifier"] == "bernoulli_nb" else "L2 logistic"
        labels.append(
            f"{row['taxonomic_level']} | threshold {row['threshold']} | "
            f"{METRIC_LABELS.get(row['metric'], row['metric'])}\n"
            f"{classifier}: {METHOD_LABELS[row['method_a']]} vs {METHOD_LABELS[row['method_b']]}"
        )
        means_axis.errorbar(
            row["mean_a"],
            y[index] - 0.24,
            xerr=row["standard_deviation_a"],
            fmt="o",
            color="#2563a6",
            capsize=4,
            label="Method A mean ± SD" if index == 0 else None,
        )
        means_axis.errorbar(
            row["mean_b"],
            y[index] + 0.24,
            xerr=row["standard_deviation_b"],
            fmt="s",
            color="#d45a3a",
            capsize=4,
            label="Method B mean ± SD" if index == 0 else None,
        )
        means_axis.text(
            row["mean_a"], y[index] - 0.24,
            f"{METHOD_LABELS[row['method_a']]}: {row['mean_a']:.3f} ± {row['standard_deviation_a']:.3f}",
            ha="center", va="bottom", fontsize=8, color="#174b7a",
        )
        means_axis.text(
            row["mean_b"], y[index] + 0.24,
            f"{METHOD_LABELS[row['method_b']]}: {row['mean_b']:.3f} ± {row['standard_deviation_b']:.3f}",
            ha="center", va="top", fontsize=8, color="#8f3520",
        )
        difference = row["unscaled_mean_difference_a_minus_b"]
        effects_axis.errorbar(
            difference,
            y[index],
            xerr=np.asarray(
                [[difference - row["corrected_ci_lower"]], [row["corrected_ci_upper"] - difference]]
            ),
            fmt="o",
            color="#202020",
            capsize=5,
        )
        effects_axis.annotate(
            f"Holm p={row['p_value_adjusted']:.3g}",
            (difference, y[index]),
            xytext=(7, -15),
            textcoords="offset points",
            fontsize=8,
        )
    for axis in (means_axis, effects_axis):
        axis.set_yticks(y)
        axis.grid(axis="x", alpha=0.25)
        axis.set_ylim(y[-1] + 0.85, -0.85)
    means_axis.set_yticklabels(labels, fontsize=9)
    effects_axis.set_yticklabels([])
    means_axis.set_xlim(0, 1)
    means_axis.set_xlabel("Outer-test recall mean ± standard deviation")
    means_axis.set_title("Method performance")
    means_axis.legend(loc="lower right", fontsize=8)
    effects_axis.axvline(0, color="#777777", linestyle="--", linewidth=1)
    effects_axis.set_xlabel("Mean paired difference (A − B) with corrected 95% CI")
    effects_axis.set_title("Nadeau–Bengio corrected effect")
    figure.suptitle(
        "Method comparisons significant after per-condition Holm correction",
        fontsize=13,
    )
    figure.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    return True


def main() -> None:
    args = parse_args()
    if args.outer_folds < 2:
        raise ValueError("--outer-folds must be at least 2.")
    if not 0 < args.confidence < 1 or not 0 < args.alpha < 1:
        raise ValueError("--confidence and --alpha must lie strictly between 0 and 1.")
    runs = [tuple(run) for run in (args.run or DEFAULT_RUNS)]
    models = [tuple(model) for model in (args.model or DEFAULT_MODELS)]
    ratio = 1.0 / (args.outer_folds - 1)
    tests, leaderboard = run_all_tests(
        runs,
        models,
        args.metrics,
        args.family_methods,
        args.genus_methods,
        ratio,
        args.confidence,
        args.alpha,
    )
    tests = apply_p_adjustment(
        tests,
        method=args.p_adjust,
        scope=args.holm_scope,
        alpha=args.alpha,
    )
    order = [
        "taxonomic_level",
        "threshold",
        *MODEL_COLUMNS,
        "metric",
        "method_a",
        "method_b",
    ]
    tests = tests.sort_values(order, kind="stable").reset_index(drop=True)
    leaderboard = leaderboard.sort_values(
        ["taxonomic_level", "threshold", *MODEL_COLUMNS, "metric", "rank_within_model"],
        kind="stable",
    ).reset_index(drop=True)

    output = Path(args.output).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    tests.to_csv(output / "all_pairwise_corrected_tests.csv", index=False)
    tests.loc[tests["significant_adjusted"]].to_csv(
        output / "significant_pairwise_corrected_tests.csv", index=False
    )
    leaderboard.to_csv(output / "method_metric_summary.csv", index=False)
    for stale_plot in output.glob("method_comparison_heatmap_*.png"):
        stale_plot.unlink()
    significant_plot = output / "significant_method_comparisons.png"
    if significant_plot.exists():
        significant_plot.unlink()
    plot_created = plot_significant_comparisons(tests, significant_plot, args.dpi)
    family_tests = int(tests["taxonomic_level"].eq("Family").sum())
    genus_tests = int(tests["taxonomic_level"].eq("Genus").sum())
    significant_count = int(tests["significant_adjusted"].sum())
    (output / "analysis_details.txt").write_text(
        "\n".join(
            [
                "Test: paired, two-sided Nadeau–Bengio corrected resampled t-test",
                f"Models: {'; '.join(model_label(model) for model in models)}",
                f"Metrics: {', '.join(args.metrics)}",
                f"Family methods: {', '.join(args.family_methods)}",
                f"Genus methods: {', '.join(args.genus_methods)}",
                f"Family tests: {family_tests}",
                f"Genus tests: {genus_tests}",
                f"Total tests: {len(tests)}",
                f"n_test/n_train: {ratio:.8g}",
                f"Confidence level: {args.confidence:.3f}",
                f"Alpha: {args.alpha:.3f}",
                f"P-value adjustment: {args.p_adjust}",
                f"Holm scope: {args.holm_scope}",
                f"Adjusted-significant comparisons: {significant_count}",
                f"Significant-only plot created: {plot_created}",
                "Effects and confidence intervals are raw recall-score differences.",
                "Nadeau–Bengio confidence intervals are not multiplicity-adjusted.",
                "Thresholds and models are not compared directly.",
                "A non-significant result does not establish equivalence.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(
        f"Completed {len(tests)} tests: {family_tests} family and {genus_tests} genus."
    )
    print(f"Adjusted-significant comparisons: {significant_count}")
    print(f"Outputs written to {output.resolve()}")


if __name__ == "__main__":
    main()
