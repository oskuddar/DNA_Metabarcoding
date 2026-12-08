"""Run nested cross-validation for all or selected model configurations."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark_paths import OUTPUTS_DIR

from kg_classification import DataPaths, compare_models_nested_cv, prepare_data
from generate_manuscript_performance_table import build_run_table


CONFIGURATION_OPTIONS = {
    "binary:bernoulli_nb:none": ("binary", "bernoulli_nb", False),
    "binary:logistic_l2:none": ("binary", "logistic_l2", False),
    "binary:logistic_l2:standard": ("binary", "logistic_l2", True),
    "proportion:logistic_l2:none": ("proportion", "logistic_l2", False),
    "proportion:logistic_l2:standard": ("proportion", "logistic_l2", True),
    "clr:logistic_l2:none": ("clr", "logistic_l2", False),
    "clr:logistic_l2:standard": ("clr", "logistic_l2", True),
    "binary:logistic_elasticnet:standard": (
        "binary",
        "logistic_elasticnet",
        True,
    ),
    "proportion:logistic_elasticnet:standard": (
        "proportion",
        "logistic_elasticnet",
        True,
    ),
    "clr:logistic_elasticnet:standard": ("clr", "logistic_elasticnet", True),
}


def read_cohort_samples(path: str) -> list[str]:
    """Read a unique, ordered sample-ID column from a CSV file."""

    frame = pd.read_csv(Path(path).expanduser())
    sample_column = next(
        (name for name in ("sample", "Sample", "Sample_Name") if name in frame),
        None,
    )
    if sample_column is None:
        if frame.shape[1] != 1:
            raise ValueError(
                "The cohort file must contain a sample, Sample, or Sample_Name "
                "column, or exactly one unnamed sample-ID column."
            )
        sample_column = frame.columns[0]
    samples = frame[sample_column].dropna().astype(str).str.strip().tolist()
    if not samples or any(not sample for sample in samples):
        raise ValueError("The cohort file contains no usable sample IDs.")
    if len(set(samples)) != len(samples):
        raise ValueError("The cohort file contains duplicate sample IDs.")
    return samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run nested repeated stratified CV for all ten unique model "
            "configurations or a selected subset. Logistic tuning occurs only "
            "in outer training data."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--its2", required=True, help="ITS2 feature table.")
    parser.add_argument("--trnl", required=True, help="trnL feature table.")
    parser.add_argument(
        "--morph",
        help="Morphology feature table; required only when morph is selected.",
    )
    parser.add_argument("--trnl-its2", required=True, help="Combined trnL+ITS2 table.")
    parser.add_argument("--soil", required=True, help="Soil/climate metadata table.")
    parser.add_argument("--target", default="KG_Main", help="Target column in metadata.")
    parser.add_argument(
        "--threshold",
        help=(
            "Threshold label for manuscript-table export, for example 0.00040. "
            "Must be supplied together with --taxonomic-level."
        ),
    )
    parser.add_argument(
        "--taxonomic-level",
        choices=["Family", "Genus", "family", "genus"],
        help="Taxonomic level for manuscript-table export.",
    )
    parser.add_argument(
        "--cohort-file",
        help=(
            "CSV containing the exact ordered starting sample cohort. Samples "
            "unavailable after the current feature filtering are excluded."
        ),
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["trnl", "its2", "morph", "trnl_its2"],
        default=["trnl", "its2", "morph", "trnl_its2"],
        help="Measurement methods to evaluate.",
    )
    parser.add_argument(
        "--configuration",
        action="append",
        choices=CONFIGURATION_OPTIONS,
        help=(
            "Model configuration to evaluate, formatted as "
            "representation:classifier:scaling. Repeat for multiple "
            "configurations. If omitted, all ten configurations are evaluated."
        ),
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1881)
    parser.add_argument("--clr-delta", type=float, default=1e-6)
    parser.add_argument(
        "--c-values",
        type=float,
        nargs="+",
        default=np.logspace(-4, 4, 9).tolist(),
        help="Positive logistic C candidates; defaults to logspace(-4, 4, 9).",
    )
    parser.add_argument(
        "--l1-ratios",
        type=float,
        nargs="+",
        default=[0.25, 0.50, 0.75],
        help="Elastic-net l1_ratio candidates.",
    )
    parser.add_argument(
        "--tuning-metric",
        default="recall_macro",
        help=(
            "scikit-learn scorer used by inner CV, for example recall_macro, "
            "balanced_accuracy, f1_macro, or accuracy."
        ),
    )
    parser.add_argument(
        "--l2-solver",
        choices=["newton-cg", "lbfgs", "saga"],
        default="newton-cg",
        help="Solver for L2 logistic models; elastic net always uses saga.",
    )
    parser.add_argument(
        "--class-weight",
        choices=["none", "balanced"],
        default="none",
        help="Logistic class weighting; BernoulliNB is unaffected.",
    )
    parser.add_argument("--nb-alpha", type=float, default=0.5, help="BernoulliNB smoothing.")
    parser.add_argument("--l2-max-iter", type=int, default=1000)
    parser.add_argument("--saga-max-iter", type=int, default=10000)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument("--output", default=str(OUTPUTS_DIR / "cross_validation"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if (args.threshold is None) != (args.taxonomic_level is None):
        raise ValueError(
            "--threshold and --taxonomic-level must be supplied together."
        )
    cohort_samples = (
        read_cohort_samples(args.cohort_file) if args.cohort_file else None
    )
    paths = DataPaths.from_strings(
        its2=args.its2,
        trnl=args.trnl,
        morph=args.morph,
        trnl_its2=args.trnl_its2,
        soil=args.soil,
    )
    prepared = prepare_data(
        paths,
        target_column=args.target,
        binary=False,
        methods=args.methods,
        cohort_samples=cohort_samples,
    )
    selected_datasets = {
        method: prepared.datasets[method]
        for method in args.methods
    }
    results = compare_models_nested_cv(
        selected_datasets,
        prepared.target,
        outer_splits=args.folds,
        outer_repeats=args.repeats,
        inner_splits=args.inner_folds,
        random_state=args.seed,
        jeffreys_alpha=args.nb_alpha,
        clr_delta=args.clr_delta,
        c_grid=args.c_values,
        l1_ratio_grid=args.l1_ratios,
        n_jobs=args.jobs,
        tuning_metric=args.tuning_metric,
        l2_solver=args.l2_solver,
        class_weight=None if args.class_weight == "none" else "balanced",
        l2_max_iter=args.l2_max_iter,
        saga_max_iter=args.saga_max_iter,
        configurations=(
            [CONFIGURATION_OPTIONS[name] for name in args.configuration]
            if args.configuration
            else None
        ),
    )

    output_directory = Path(args.output)
    output_directory.mkdir(parents=True, exist_ok=True)
    results.summary.to_csv(output_directory / "metric_summary.csv", index=False)
    results.hyperparameter_counts.to_csv(
        output_directory / "hyperparameter_selection_counts.csv", index=False
    )
    results.fold_metrics.to_csv(output_directory / "fold_metrics.csv", index=False)
    results.predictions.to_csv(output_directory / "predictions.csv", index=False)
    results.confusion.to_csv(output_directory / "confusion_counts.csv", index=False)
    pd.DataFrame(
        {"sample": prepared.target.index, args.target: prepared.target.to_numpy()}
    ).to_csv(output_directory / "analysis_cohort.csv", index=False)
    if cohort_samples is not None:
        included_samples = set(prepared.target.index)
        pd.DataFrame(
            {
                "sample": cohort_samples,
                "included": [sample in included_samples for sample in cohort_samples],
            }
        ).to_csv(output_directory / "cohort_status.csv", index=False)
        print(
            f"Requested cohort: {len(cohort_samples)} samples; "
            f"eligible after current filtering: {len(prepared.target)} samples."
        )
    if args.threshold is not None:
        manuscript_table = build_run_table(
            results.summary,
            threshold=args.threshold,
            taxonomic_level=args.taxonomic_level,
            sample_count=len(prepared.target),
        )
        manuscript_table.to_csv(
            output_directory / "manuscript_performance_table.csv",
            index=False,
            float_format="%.3f",
        )

    display_columns = [
        "method",
        "representation",
        "classifier",
        "solver",
        "scaling",
        "accuracy_mean",
        "accuracy_std",
        "balanced_accuracy_mean",
        "recall_macro_mean",
        "f1_macro_mean",
        "f1_weighted_mean",
        "selected_C_median",
        "selected_l1_ratio_median",
    ]
    print(results.summary[display_columns].to_string(index=False))
    boundary = results.hyperparameter_counts.loc[
        results.hyperparameter_counts["C_is_grid_boundary"]
    ]
    if not boundary.empty:
        print(
            "\nWARNING: Some logistic fits selected a boundary C. Inspect "
            "hyperparameter_selection_counts.csv before changing the grid."
        )
    if results.fold_metrics["reached_max_iter"].fillna(False).any():
        print("\nWARNING: At least one selected logistic fit reached max_iter.")
    print(f"\nOutputs written to {output_directory.resolve()}")


if __name__ == "__main__":
    main()
