"""Run the full-data NumPy versus scikit-learn equivalence check."""

from __future__ import annotations

import argparse
from pathlib import Path

from benchmark_paths import OUTPUTS_DIR

from kg_classification import (
    DataPaths,
    check_equivalence,
    compare_models_on_full_data,
    prepare_data,
)
from kg_classification.transformations import binary_representation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--its2", required=True)
    parser.add_argument("--trnl", required=True)
    parser.add_argument("--morph", required=True)
    parser.add_argument("--trnl-its2", required=True)
    parser.add_argument("--soil", required=True)
    parser.add_argument("--target", default="KG_Main")
    parser.add_argument("--output", default=str(OUTPUTS_DIR / "equivalence"))
    parser.add_argument(
        "--logistic-c",
        type=float,
        default=1.0,
        help="Fixed L2 logistic C for the full-data diagnostic (default: 1.0).",
    )
    parser.add_argument("--clr-delta", type=float, default=1e-6)
    parser.add_argument("--elastic-l1-ratio", type=float, default=0.5)
    parser.add_argument(
        "--skip-full-models",
        action="store_true",
        help="Run only the Bernoulli equivalence assertions.",
    )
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
    prepared = prepare_data(paths, target_column=args.target, binary=False)
    binary_datasets = {
        method: binary_representation(matrix)
        for method, matrix in prepared.datasets.items()
    }
    result = check_equivalence(binary_datasets, prepared.target)

    output_directory = Path(args.output)
    output_directory.mkdir(parents=True, exist_ok=True)
    prepared.summary().to_csv(output_directory / "prepared_data_summary.csv", index=False)
    result.summary.to_csv(output_directory / "equivalence_summary.csv", index=False)
    for method, probabilities in result.probabilities.items():
        probabilities.to_csv(output_directory / f"{method}_full_data_predictions.csv")

    print(result.summary.to_string(index=False))
    if not args.skip_full_models:
        try:
            comparison = compare_models_on_full_data(
                prepared.datasets,
                prepared.target,
                logistic_c=args.logistic_c,
                elastic_net_l1_ratio=args.elastic_l1_ratio,
                jeffreys_alpha=0.5,
                clr_delta=args.clr_delta,
                random_state=1881,
            )
        except ImportError as exc:
            print(f"\nBernoulli equivalence passed, but full model comparison stopped:\n{exc}")
            print(
                "\nAfter installing scikit-bio, rerun this same command. "
                "Use --skip-full-models to run only equivalence."
            )
            raise SystemExit(2) from exc

        comparison.metrics.to_csv(
            output_directory / "full_model_metrics.csv", index=False
        )
        comparison.predictions.to_csv(
            output_directory / "full_model_predictions.csv", index=False
        )
        comparison.confusion.to_csv(
            output_directory / "full_model_confusion_counts.csv", index=False
        )
        print(
            "\nFULL-DATA TRAINING METRICS "
            "(diagnostic only; not cross-validated performance)\n"
        )
        print(comparison.metrics.to_string(index=False))

    print(f"\nPASS: outputs written to {output_directory.resolve()}")


if __name__ == "__main__":
    main()
