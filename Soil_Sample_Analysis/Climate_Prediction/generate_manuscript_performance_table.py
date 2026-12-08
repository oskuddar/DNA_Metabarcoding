"""Generate the manuscript macro-recall table from nested-CV outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Sequence

import pandas as pd

from benchmark_paths import OUTPUTS_DIR


MODEL_COLUMNS = ["representation", "classifier", "solver", "scaling"]
OUTPUT_COLUMNS = [
    "Supervised Machine Learning Model",
    "Measurement Methods",
    "Macro Recall Mean",
    "Macro Recall std",
    "Recall (Arid) Mean",
    "Recall (Arid) std",
    "Recall (Cold) Mean",
    "Recall (Cold) std",
    "Recall (Temperate) Mean",
    "Recall (Temperate) std",
    "Threshold",
    "Taxonomic Level",
    "N",
]
METRIC_COLUMNS = {
    "Macro Recall Mean": "recall_macro_mean",
    "Macro Recall std": "recall_macro_std",
    "Recall (Arid) Mean": "recall_arid_mean",
    "Recall (Arid) std": "recall_arid_std",
    "Recall (Cold) Mean": "recall_cold_mean",
    "Recall (Cold) std": "recall_cold_std",
    "Recall (Temperate) Mean": "recall_temperate_mean",
    "Recall (Temperate) std": "recall_temperate_std",
}
METHOD_LABELS = {
    "trnl": "trnL",
    "its2": "ITS2",
    "trnl_its2": "combined trnL and ITS2",
    "morph": "morphology",
}
METHOD_ORDER = {"trnl": 0, "its2": 1, "trnl_its2": 2, "morph": 3}
REPRESENTATION_LABELS = {
    "binary": "Binary",
    "proportion": "Proportional abundance",
    "clr": "Centered log-ratio (CLR)",
}
DEFAULT_RUNS = (
    (str(OUTPUTS_DIR / "cross_validation"), "0.00040", "Family"),
    (str(OUTPUTS_DIR / "sensitivity_family/threshold_0.001"), "0.00100", "Family"),
    (str(OUTPUTS_DIR / "sensitivity_family/threshold_0.01"), "0.01000", "Family"),
    (str(OUTPUTS_DIR / "sensitivity_genus/threshold_4e-04"), "0.00040", "Genus"),
    (str(OUTPUTS_DIR / "sensitivity_genus/threshold_0.001"), "0.00100", "Genus"),
    (str(OUTPUTS_DIR / "sensitivity_genus/threshold_0.01"), "0.01000", "Genus"),
)
BERNOULLI_CONFIG = ("binary", "bernoulli_nb", "none", "none")
LOGISTIC_CONFIG = ("proportion", "logistic_l2", "newton-cg", "none")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a manuscript table of macro recall and class-specific recall "
            "from one or more run output directories."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--run",
        action="append",
        nargs=3,
        metavar=("OUTPUT_DIRECTORY", "THRESHOLD", "TAXONOMIC_LEVEL"),
        help=(
            "Run metadata. Repeat for multiple runs. When omitted, the six "
            "family/genus runs documented in the README are used."
        ),
    )
    parser.add_argument(
        "--family-models",
        choices=["bernoulli", "logistic", "both", "all"],
        default="both",
        help="Configurations retained from family-level runs.",
    )
    parser.add_argument(
        "--genus-models",
        choices=["bernoulli", "logistic", "both", "all"],
        default="bernoulli",
        help="Configurations retained from genus-level runs.",
    )
    parser.add_argument(
        "--decimals",
        type=int,
        default=3,
        help="Decimal places written for recall means and standard deviations.",
    )
    parser.add_argument(
        "--output",
        default=str(OUTPUTS_DIR / "manuscript_performance_table.csv"),
        help="Output CSV path.",
    )
    return parser.parse_args()


def model_label(identity: Sequence[str]) -> str:
    representation, classifier, solver, scaling = identity
    representation_label = REPRESENTATION_LABELS.get(
        representation, representation.replace("_", " ").title()
    )
    if classifier == "bernoulli_nb":
        return f"{representation_label}\nClassifier: Bernoulli naive Bayes"
    if classifier == "logistic_l2":
        classifier_label = "Multinomial logistic regression, L2 regularization"
    elif classifier == "logistic_elasticnet":
        classifier_label = "Multinomial logistic regression, elastic-net regularization"
    else:
        classifier_label = classifier.replace("_", " ")
    scaling_label = "none" if scaling == "none" else scaling
    return (
        f"{representation_label}\nClassifier: {classifier_label}"
        f"\nSolver: {solver}\nScaling: {scaling_label}"
    )


def _validate_summary(summary: pd.DataFrame, source: Path) -> None:
    required = {"method", *MODEL_COLUMNS, *METRIC_COLUMNS.values()}
    missing = sorted(required.difference(summary.columns))
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")
    key = ["method", *MODEL_COLUMNS]
    if summary.duplicated(key).any():
        raise ValueError(f"{source} contains duplicate method/model rows.")


def _sample_count(run_directory: Path) -> int:
    analysis_cohort = run_directory / "analysis_cohort.csv"
    if analysis_cohort.exists():
        return len(pd.read_csv(analysis_cohort))
    predictions = run_directory / "predictions.csv"
    if not predictions.exists():
        raise FileNotFoundError(
            f"Cannot determine N: neither {analysis_cohort} nor {predictions} exists."
        )
    prediction_frame = pd.read_csv(predictions, usecols=["sample"])
    return int(prediction_frame["sample"].nunique())


def _selected_configurations(level: str, selection: str) -> set[tuple[str, ...]] | None:
    del level
    if selection == "all":
        return None
    selected: set[tuple[str, ...]] = set()
    if selection in {"bernoulli", "both"}:
        selected.add(BERNOULLI_CONFIG)
    if selection in {"logistic", "both"}:
        selected.add(LOGISTIC_CONFIG)
    return selected


def build_run_table(
    summary: pd.DataFrame,
    *,
    threshold: str,
    taxonomic_level: str,
    sample_count: int,
    decimals: int = 3,
    configurations: set[tuple[str, ...]] | None = None,
    source: Path | None = None,
) -> pd.DataFrame:
    """Format one run's metric summary using the manuscript table schema."""

    source = source or Path("metric_summary.csv")
    _validate_summary(summary, source)
    if decimals < 0:
        raise ValueError("decimals must be non-negative.")
    data = summary.copy()
    identities = list(map(tuple, data[MODEL_COLUMNS].to_numpy()))
    if configurations is not None:
        data = data.loc[
            [identity in configurations for identity in identities]
        ].copy()
    if data.empty:
        raise ValueError(f"No requested model configurations were found in {source}.")
    data["_model_identity"] = list(map(tuple, data[MODEL_COLUMNS].to_numpy()))
    model_order = {
        identity: index
        for index, identity in enumerate(
            [BERNOULLI_CONFIG, LOGISTIC_CONFIG]
            + [
                identity
                for identity in data["_model_identity"].drop_duplicates()
                if identity not in {BERNOULLI_CONFIG, LOGISTIC_CONFIG}
            ]
        )
    }
    data["_model_order"] = data["_model_identity"].map(model_order)
    data["_method_order"] = data["method"].map(METHOD_ORDER).fillna(len(METHOD_ORDER))
    data = data.sort_values(["_model_order", "_method_order"], kind="stable")

    result = pd.DataFrame()
    result["Supervised Machine Learning Model"] = data["_model_identity"].map(
        model_label
    )
    result["Measurement Methods"] = data["method"].map(METHOD_LABELS).fillna(
        data["method"]
    )
    for output_column, source_column in METRIC_COLUMNS.items():
        result[output_column] = data[source_column].round(decimals)
    result["Threshold"] = str(threshold)
    result["Taxonomic Level"] = str(taxonomic_level).title()
    result["N"] = int(sample_count)
    return result[OUTPUT_COLUMNS]


def build_combined_table(
    runs: Iterable[tuple[str | Path, str, str]],
    *,
    family_models: str = "both",
    genus_models: str = "bernoulli",
    decimals: int = 3,
) -> pd.DataFrame:
    """Combine multiple completed runs into one manuscript table."""

    tables = []
    for directory_value, threshold, level_value in runs:
        run_directory = Path(directory_value).expanduser()
        summary_path = run_directory / "metric_summary.csv"
        summary = pd.read_csv(summary_path)
        level = str(level_value).title()
        if level not in {"Family", "Genus"}:
            raise ValueError(f"Taxonomic level must be Family or Genus, not {level_value!r}.")
        selection = family_models if level == "Family" else genus_models
        configurations = _selected_configurations(level, selection)
        tables.append(
            build_run_table(
                summary,
                threshold=threshold,
                taxonomic_level=level,
                sample_count=_sample_count(run_directory),
                decimals=decimals,
                configurations=configurations,
                source=summary_path,
            )
        )
    return pd.concat(tables, ignore_index=True)[OUTPUT_COLUMNS]


def main() -> None:
    args = parse_args()
    runs = args.run or DEFAULT_RUNS
    table = build_combined_table(
        runs,
        family_models=args.family_models,
        genus_models=args.genus_models,
        decimals=args.decimals,
    )
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(output, index=False, float_format=f"%.{args.decimals}f")
    print(table.to_string(index=False))
    print(f"\nTable written to {output.resolve()}")


if __name__ == "__main__":
    main()
