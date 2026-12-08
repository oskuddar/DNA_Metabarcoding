"""Run the ten-model/representation comparison with nested CV."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from benchmark_paths import OUTPUTS_DIR

from kg_classification import DataPaths, prepare_data
from kg_classification.model_comparison import compare_models_nested_cv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate all ten model/representation/scaling configurations with "
            "nested repeated stratified CV. Logistic hyperparameters are selected "
            "only within each outer training set."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--its2", required=True, help="ITS2 feature table.")
    parser.add_argument("--trnl", required=True, help="trnL feature table.")
    parser.add_argument("--morph", required=True, help="Morphology feature table.")
    parser.add_argument("--trnl-its2", required=True, help="Combined trnL+ITS2 table.")
    parser.add_argument("--soil", required=True, help="Soil/climate metadata table.")
    parser.add_argument("--target", default="KG_Main", help="Target column in metadata.")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["trnl", "its2", "morph", "trnl_its2"],
        default=["trnl", "its2", "morph", "trnl_its2"],
        help="Measurement methods to evaluate.",
    )
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--outer-repeats", type=int, default=20)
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
    parser.add_argument("--output", default=str(OUTPUTS_DIR / "model_comparison"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = DataPaths.from_strings(
        its2=args.its2,
        trnl=args.trnl,
        morph=args.morph,
        trnl_its2=args.trnl_its2,
        soil=args.soil,
    )
    # Keep relative abundances here; each representation is created separately.
    prepared = prepare_data(paths, target_column=args.target, binary=False)
    selected_datasets = {
        method: prepared.datasets[method]
        for method in args.methods
    }
    results = compare_models_nested_cv(
        selected_datasets,
        prepared.target,
        outer_splits=args.outer_folds,
        outer_repeats=args.outer_repeats,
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
    )

    output_directory = Path(args.output)
    output_directory.mkdir(parents=True, exist_ok=True)
    results.summary.to_csv(output_directory / "comparison_summary.csv", index=False)
    results.hyperparameter_counts.to_csv(
        output_directory / "hyperparameter_selection_counts.csv", index=False
    )
    results.fold_metrics.to_csv(output_directory / "fold_metrics.csv", index=False)
    results.predictions.to_csv(output_directory / "predictions.csv", index=False)
    results.confusion.to_csv(output_directory / "confusion_counts.csv", index=False)

    display_columns = [
        "method",
        "representation",
        "classifier",
        "solver",
        "scaling",
        "accuracy_mean",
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
