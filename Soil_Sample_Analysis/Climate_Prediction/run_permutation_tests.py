"""Checkpointed empirical permutation test for one selected ML analysis.

Only the mean outer-fold macro recall is retained for each permuted target.
Models, predictions, coefficients, fold scores, and permuted target vectors are
discarded after that aggregate statistic has been calculated.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import recall_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from kg_classification import DataPaths, prepare_data
from kg_classification.model_comparison import _make_logistic_search
from kg_classification.models import make_bernoulli_model
from kg_classification.transformations import (
    binary_representation,
    proportion_representation,
)
from run_cross_validation import read_cohort_samples


CLASSIFIER_SETTINGS = {
    "bernoulli_nb": {
        "representation": "binary",
        "solver": "none",
        "scaling": "none",
        "tuning_metric": "none",
        "class_weight": "not_applicable",
    },
    "logistic_l2": {
        "representation": "proportion",
        "solver": "newton-cg",
        "scaling": "none",
        "tuning_metric": "recall_macro",
        "class_weight": "none",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a resumable empirical label-permutation test for one selected "
            "classifier/method/level analysis. The sole test statistic is mean "
            "outer-fold macro recall; no multiplicity adjustment is applied."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--analysis-name", required=True)
    parser.add_argument(
        "--classifier",
        required=True,
        choices=sorted(CLASSIFIER_SETTINGS),
        help=(
            "bernoulli_nb uses binary data and alpha=0.5; logistic_l2 uses "
            "proportions, L2, newton-cg, no scaling, and nested C tuning."
        ),
    )
    parser.add_argument(
        "--method",
        required=True,
        choices=["trnl", "its2", "trnl_its2", "morph"],
    )
    parser.add_argument("--taxonomic-level", required=True, choices=["Family", "Genus"])
    parser.add_argument("--threshold", required=True, help="Descriptive threshold label.")
    parser.add_argument("--feature-table", required=True)
    parser.add_argument("--soil", required=True)
    parser.add_argument(
        "--cohort-file",
        required=True,
        help="Exact ordered starting cohort used by the corresponding observed run.",
    )
    parser.add_argument(
        "--observed-output",
        required=True,
        help="Existing output directory containing fold_metrics.csv.",
    )
    parser.add_argument("--target", default="KG_Main")
    parser.add_argument("--permutations", type=int, default=999)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Completed batches are checkpointed; rerun the same command to resume.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=-1,
        help="Parallel permutation workers; logistic inner searches remain serial.",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1881, help="CV/model seed.")
    parser.add_argument(
        "--permutation-seed",
        type=int,
        default=991881,
        help="Seed used to generate one reproducible seed per label permutation.",
    )
    parser.add_argument(
        "--c-values",
        type=float,
        nargs="+",
        default=np.logspace(-4, 4, 9).tolist(),
    )
    parser.add_argument("--nb-alpha", type=float, default=0.5)
    parser.add_argument("--l2-max-iter", type=int, default=1000)
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance level used only to label the empirical p-value.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and report fit counts without running permutations.",
    )
    return parser.parse_args()


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _configuration_frame(payload: dict[str, object]) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    for setting, value in sorted(payload.items()):
        if isinstance(value, dict):
            display = "; ".join(f"{key}={item}" for key, item in sorted(value.items()))
        elif isinstance(value, list):
            display = "; ".join(str(item) for item in value)
        else:
            display = str(value)
        rows.append({"setting": setting, "value": display})
    return pd.DataFrame(rows)


def _atomic_configuration_csv(payload: dict[str, object], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    _configuration_frame(payload).to_csv(temporary, index=False)
    temporary.replace(path)


def _resolved(path: str) -> str:
    return str(Path(path).expanduser().resolve())


def _load_prepared_data(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.Series]:
    feature = _resolved(args.feature_table)
    # prepare_data reads only the selected method. Repeating the selected path
    # in unused DataPaths fields avoids a second, divergent cleaning pathway.
    paths = DataPaths.from_strings(
        its2=feature,
        trnl=feature,
        morph=feature if args.method == "morph" else None,
        trnl_its2=feature,
        soil=_resolved(args.soil),
    )
    cohort = read_cohort_samples(_resolved(args.cohort_file))
    prepared = prepare_data(
        paths,
        target_column=args.target,
        binary=False,
        methods=[args.method],
        cohort_samples=cohort,
    )
    abundance = prepared.datasets[args.method]
    if args.classifier == "bernoulli_nb":
        X = binary_representation(abundance)
    else:
        X = proportion_representation(abundance)
    return X, prepared.target.loc[X.index]


def _observed_scores(
    args: argparse.Namespace, prepared_target: pd.Series
) -> pd.DataFrame:
    observed_directory = Path(args.observed_output).expanduser()
    path = observed_directory / "fold_metrics.csv"
    frame = pd.read_csv(path, low_memory=False)
    settings = CLASSIFIER_SETTINGS[args.classifier]
    expected = {
        "method": args.method,
        "representation": settings["representation"],
        "classifier": args.classifier,
        "solver": settings["solver"],
        "scaling": settings["scaling"],
        "tuning_metric": settings["tuning_metric"],
        "class_weight": settings["class_weight"],
    }
    missing = sorted(set([*expected, "repeat", "fold", "recall_macro"]).difference(frame))
    if missing:
        raise ValueError(f"Observed fold_metrics.csv is missing columns: {missing}")
    mask = pd.Series(True, index=frame.index)
    for column, value in expected.items():
        mask &= frame[column].astype(str).eq(str(value))
    selected = frame.loc[mask].copy()
    expected_rows = args.folds * args.repeats
    if len(selected) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} observed rows for {expected}, found {len(selected)}."
        )
    split_count = selected[["repeat", "fold"]].drop_duplicates().shape[0]
    if split_count != expected_rows:
        raise ValueError("Observed repeat/fold identifiers are not unique and complete.")
    values = selected["recall_macro"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Observed macro-recall values contain missing/non-finite data.")

    observed_cohort = observed_directory / "analysis_cohort.csv"
    if observed_cohort.exists():
        cohort_frame = pd.read_csv(observed_cohort)
        sample_column = next(
            (name for name in ("sample", "Sample", "Sample_Name") if name in cohort_frame),
            None,
        )
        if sample_column is None:
            raise ValueError(f"Cannot identify sample column in {observed_cohort}.")
        observed_samples = cohort_frame[sample_column].astype(str).tolist()
        if observed_samples != prepared_target.index.astype(str).tolist():
            raise ValueError(
                "Prepared sample identity/order does not match the observed analysis cohort."
            )
    else:
        predictions_path = observed_directory / "predictions.csv"
        if not predictions_path.exists():
            raise FileNotFoundError(
                f"Neither {observed_cohort} nor {predictions_path} is available for cohort validation."
            )
        prediction_columns = [*expected, "sample", "truth"]
        predictions = pd.read_csv(predictions_path, usecols=prediction_columns)
        prediction_mask = pd.Series(True, index=predictions.index)
        for column, value in expected.items():
            prediction_mask &= predictions[column].astype(str).eq(str(value))
        predictions = predictions.loc[prediction_mask, ["sample", "truth"]]
        truth_counts = predictions.groupby("sample")["truth"].nunique()
        if not truth_counts.eq(1).all():
            raise ValueError("Observed predictions contain inconsistent truths per sample.")
        observed_truth = predictions.drop_duplicates("sample").set_index("sample")["truth"]
        observed_truth.index = observed_truth.index.astype(str)
        if set(observed_truth.index) != set(prepared_target.index.astype(str)):
            raise ValueError("Prepared samples do not match observed prediction samples.")
        aligned_truth = observed_truth.loc[prepared_target.index.astype(str)].astype(str)
        if not np.array_equal(aligned_truth.to_numpy(), prepared_target.astype(str).to_numpy()):
            raise ValueError("Prepared target labels do not match observed prediction truths.")
    return (
        selected[["repeat", "fold", "recall_macro"]]
        .sort_values(["repeat", "fold"], kind="stable")
        .reset_index(drop=True)
        .rename(columns={"recall_macro": "observed_recall_macro"})
    )


def _permuted_mean_macro_recall(
    *,
    permutation_index: int,
    permutation_seed: int,
    X: pd.DataFrame,
    y: pd.Series,
    classifier: str,
    folds: int,
    repeats: int,
    inner_folds: int,
    cv_seed: int,
    c_values: np.ndarray,
    nb_alpha: float,
    l2_max_iter: int,
) -> dict[str, object]:
    started = time.perf_counter()
    generator = np.random.default_rng(permutation_seed)
    y_permuted = pd.Series(
        generator.permutation(y.to_numpy()), index=y.index, name=y.name
    )
    classes = np.sort(y.unique())
    outer_cv = RepeatedStratifiedKFold(
        n_splits=folds,
        n_repeats=repeats,
        random_state=cv_seed,
    )
    outer_indices = list(outer_cv.split(np.zeros(len(y_permuted)), y_permuted))
    scores: list[float] = []
    convergence_warnings = 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        for split_number, (train_indices, test_indices) in enumerate(outer_indices):
            X_train = X.iloc[train_indices]
            X_test = X.iloc[test_indices]
            y_train = y_permuted.iloc[train_indices]
            y_test = y_permuted.iloc[test_indices]
            if classifier == "bernoulli_nb":
                fitted = make_bernoulli_model(alpha=nb_alpha).fit(X_train, y_train)
            else:
                inner_cv = StratifiedKFold(
                    n_splits=inner_folds,
                    shuffle=True,
                    random_state=cv_seed + split_number,
                )
                fitted = _make_logistic_search(
                    elastic_net=False,
                    scaled=False,
                    c_grid=c_values,
                    l1_ratio_grid=np.asarray([0.5]),
                    inner_cv=inner_cv,
                    random_state=cv_seed,
                    n_jobs=1,
                    scoring="recall_macro",
                    l2_solver="newton-cg",
                    class_weight=None,
                    l2_max_iter=l2_max_iter,
                    saga_max_iter=10000,
                ).fit(X_train, y_train)
            prediction = fitted.predict(X_test)
            scores.append(
                float(
                    recall_score(
                        y_test,
                        prediction,
                        labels=classes,
                        average="macro",
                        zero_division=0,
                    )
                )
            )
        convergence_warnings = sum(
            issubclass(item.category, ConvergenceWarning) for item in caught
        )
    return {
        "permutation_index": permutation_index,
        "permutation_seed": permutation_seed,
        "mean_outer_recall_macro": float(np.mean(scores)),
        "outer_fold_count": len(scores),
        "convergence_warnings": convergence_warnings,
        "runtime_seconds": time.perf_counter() - started,
    }


def _configuration(
    args: argparse.Namespace,
    X: pd.DataFrame,
    y: pd.Series,
    observed_mean: float,
    observed_std: float,
) -> dict[str, object]:
    settings = CLASSIFIER_SETTINGS[args.classifier]
    return {
        "analysis_name": args.analysis_name,
        "classifier": args.classifier,
        "method": args.method,
        "representation": settings["representation"],
        "solver": settings["solver"],
        "scaling": settings["scaling"],
        "tuning_metric": settings["tuning_metric"],
        "class_weight": settings["class_weight"],
        "test_metric": "recall_macro",
        "p_adjustment": "none",
        "significance_alpha": args.alpha,
        "taxonomic_level": args.taxonomic_level,
        "threshold": str(args.threshold),
        "feature_table": _resolved(args.feature_table),
        "soil": _resolved(args.soil),
        "cohort_file": _resolved(args.cohort_file),
        "observed_output": _resolved(args.observed_output),
        "target": args.target,
        "samples": len(y),
        "features": X.shape[1],
        "class_counts": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "folds": args.folds,
        "repeats": args.repeats,
        "inner_folds": args.inner_folds,
        "cv_seed": args.seed,
        "permutation_seed": args.permutation_seed,
        "c_values": [float(value) for value in args.c_values],
        "nb_alpha": args.nb_alpha,
        "l2_max_iter": args.l2_max_iter,
        "observed_mean_recall_macro": observed_mean,
        "observed_outer_fold_standard_deviation": observed_std,
    }


def main() -> None:
    args = parse_args()
    if args.permutations < 1:
        raise ValueError("--permutations must be positive.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive.")
    if min(args.folds, args.repeats, args.inner_folds) < 1 or args.folds < 2:
        raise ValueError("CV fold/repeat values are invalid.")
    if not 0 < args.alpha < 1:
        raise ValueError("--alpha must lie strictly between zero and one.")
    c_values = np.unique(np.asarray(args.c_values, dtype=float))
    if len(c_values) == 0 or (~np.isfinite(c_values)).any() or (c_values <= 0).any():
        raise ValueError("Every --c-values entry must be finite and positive.")

    X, y = _load_prepared_data(args)
    if y.value_counts().min() < max(args.folds, args.inner_folds):
        raise ValueError(f"Insufficient class counts for CV: {y.value_counts().to_dict()}")
    observed_folds = _observed_scores(args, y)
    observed_values = observed_folds["observed_recall_macro"].to_numpy(dtype=float)
    observed_mean = float(observed_values.mean())
    observed_std = float(observed_values.std(ddof=1))
    observed_fold_count = len(observed_folds)
    config = _configuration(args, X, y, observed_mean, observed_std)
    output = Path(args.output).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "run_configuration.csv"
    current_config_frame = _configuration_frame(config)
    if config_path.exists():
        existing_config_frame = pd.read_csv(
            config_path, dtype=str, keep_default_na=False
        )
        if not existing_config_frame.equals(current_config_frame):
            raise ValueError(
                f"Existing configuration in {config_path} differs from this command. "
                "Use a different --output directory."
            )
    else:
        _atomic_configuration_csv(config, config_path)
    outer_count = args.folds * args.repeats
    fits_per_outer = 1 if args.classifier == "bernoulli_nb" else len(c_values) * args.inner_folds + 1
    requested_fits = args.permutations * outer_count * fits_per_outer
    print(
        f"Validated {args.analysis_name}: N={len(y)}, features={X.shape[1]}, "
        f"observed mean macro recall={observed_mean:.6f} "
        f"from {observed_fold_count} outer-fold scores."
    )
    print(
        f"Requested work: {args.permutations} permutations, approximately "
        f"{requested_fits:,} estimator fits."
    )
    if args.dry_run:
        print("Dry run complete; no permutations were fitted.")
        return

    seed_generator = np.random.default_rng(args.permutation_seed)
    permutation_seeds = seed_generator.integers(
        0, np.iinfo(np.uint32).max, size=args.permutations, dtype=np.uint32
    )
    aggregate_columns = [
        "permutation_index",
        "permutation_seed",
        "mean_outer_recall_macro",
        "outer_fold_count",
        "convergence_warnings",
        "runtime_seconds",
    ]
    checkpoint_path = output / "permutation_scores.csv"
    legacy_checkpoint = output / "permutation_fold_scores.csv"
    if checkpoint_path.exists():
        permutation_scores = pd.read_csv(checkpoint_path)
        missing_columns = sorted(set(aggregate_columns).difference(permutation_scores))
        if missing_columns:
            raise ValueError(
                f"Checkpoint is missing required columns: {missing_columns}"
            )
    else:
        permutation_scores = pd.DataFrame(columns=aggregate_columns)

    # Backward-compatible migration from the earlier, unnecessarily
    # fold-detailed checkpoint. Merge it even when the new checkpoint exists:
    # an interrupted migration may have left the aggregate file incomplete.
    # Only one mean per permutation is retained and used by the test.
    if legacy_checkpoint.exists():
        legacy_scores = pd.read_csv(legacy_checkpoint)
        missing_columns = sorted(set(aggregate_columns).difference(legacy_scores))
        if missing_columns:
            raise ValueError(
                f"Legacy checkpoint is missing required columns: {missing_columns}"
            )
        rows_before_merge = len(permutation_scores)
        permutation_scores = (
            pd.concat(
                [permutation_scores, legacy_scores[aggregate_columns]],
                ignore_index=True,
            )
            .drop_duplicates("permutation_index", keep="first")
            .sort_values("permutation_index", kind="stable")
        )
        if len(permutation_scores) > rows_before_merge:
            _atomic_csv(permutation_scores, checkpoint_path)
            print(
                "Recovered aggregate permutation means from the legacy "
                "fold-detailed checkpoint."
            )
    completed = set(
        pd.to_numeric(
            permutation_scores["permutation_index"], errors="raise"
        ).astype(int)
    )
    for index in completed:
        if not 1 <= index <= args.permutations:
            continue
        expected_seed = int(permutation_seeds[index - 1])
        actual_seed = int(
            permutation_scores.loc[
                permutation_scores["permutation_index"].astype(int).eq(index),
                "permutation_seed",
            ].iloc[0]
        )
        if actual_seed != expected_seed:
            raise ValueError(f"Checkpoint seed mismatch at permutation {index}.")

    missing = [index for index in range(1, args.permutations + 1) if index not in completed]
    for start in range(0, len(missing), args.batch_size):
        batch = missing[start : start + args.batch_size]
        rows = Parallel(n_jobs=args.jobs)(
            delayed(_permuted_mean_macro_recall)(
                permutation_index=index,
                permutation_seed=int(permutation_seeds[index - 1]),
                X=X,
                y=y,
                classifier=args.classifier,
                folds=args.folds,
                repeats=args.repeats,
                inner_folds=args.inner_folds,
                cv_seed=args.seed,
                c_values=c_values,
                nb_alpha=args.nb_alpha,
                l2_max_iter=args.l2_max_iter,
            )
            for index in batch
        )
        batch_frame = pd.DataFrame(rows, columns=aggregate_columns)
        permutation_scores = (
            batch_frame
            if permutation_scores.empty
            else pd.concat([permutation_scores, batch_frame], ignore_index=True)
        )
        permutation_scores = permutation_scores.drop_duplicates(
            "permutation_index", keep="last"
        ).sort_values("permutation_index", kind="stable")
        _atomic_csv(permutation_scores, checkpoint_path)
        print(
            f"Checkpointed {len(permutation_scores.loc[permutation_scores['permutation_index'].astype(int) <= args.permutations])}"
            f"/{args.permutations} requested permutations."
        )

    completed_scores = permutation_scores.loc[
        permutation_scores["permutation_index"].astype(int).between(1, args.permutations),
        aggregate_columns,
    ].sort_values("permutation_index")
    if len(completed_scores) != args.permutations:
        raise RuntimeError("Permutation run ended without all requested scores.")
    # Preserve every completed permutation in the resumable checkpoint even
    # when a later command requests a smaller subset for a quick check.
    _atomic_csv(
        permutation_scores[aggregate_columns].sort_values("permutation_index"),
        output / "permutation_scores.csv",
    )

    null_values = completed_scores["mean_outer_recall_macro"].to_numpy(dtype=float)
    exceedances = int(np.sum(null_values >= observed_mean))
    empirical_p = (exceedances + 1.0) / (args.permutations + 1.0)
    summary = pd.DataFrame(
        [
            {
                "analysis_name": args.analysis_name,
                "method": args.method,
                "taxonomic_level": args.taxonomic_level,
                "threshold": args.threshold,
                "classifier": args.classifier,
                "representation": CLASSIFIER_SETTINGS[args.classifier]["representation"],
                "solver": CLASSIFIER_SETTINGS[args.classifier]["solver"],
                "scaling": "none",
                "metric": "recall_macro",
                "observed_mean": observed_mean,
                "permutations": args.permutations,
                "outer_folds_per_permutation": outer_count,
                "permutations_at_least_observed": exceedances,
                "empirical_p_value_one_sided": empirical_p,
                "significance_alpha": args.alpha,
                "significant": empirical_p < args.alpha,
                "p_adjustment": "none",
                "samples": len(y),
                "features": X.shape[1],
            }
        ]
    )
    _atomic_csv(summary, output / "permutation_summary.csv")
    print(
        "Permutation test result:\n"
        f"  observed mean macro recall: {observed_mean:.6f}\n"
        f"  permutation means >= observed mean: "
        f"{exceedances}/{args.permutations}\n"
        f"  empirical one-sided p-value: {empirical_p:.6g}"
    )
    print(f"Outputs written to {output.resolve()}")


if __name__ == "__main__":
    main()
