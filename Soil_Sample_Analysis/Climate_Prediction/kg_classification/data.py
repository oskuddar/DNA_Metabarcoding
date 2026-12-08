"""Load and clean the four feature tables used by the classifier."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Mapping, Sequence

import numpy as np
import pandas as pd


METHODS = ("trnl", "its2", "morph", "trnl_its2")
LOW_READ_COUNT_SAMPLES = (
    "Sample3",
    "Sample30",
    "Sample56",
    "Sample58",
    "Sample160",
    "Sample175",
    "Sample186",
    "Sample193",
)
TRNL_CROSS_CONTAMINATION_SAMPLES = ("Sample8", "Sample13")
UNWANTED_TAXA = ("Lycopodiaceae", "Unclassified")
TAXONOMIC_SUFFIX_PATTERN = re.compile(r"_(?:k|p|c|o|f|g)$")


@dataclass(frozen=True)
class DataPaths:
    """Input paths for the four feature tables and soil metadata."""

    its2: Path
    trnl: Path
    morph: Path | None
    trnl_its2: Path
    soil: Path

    @classmethod
    def from_strings(
        cls,
        *,
        its2: str,
        trnl: str,
        morph: str | None,
        trnl_its2: str,
        soil: str,
    ) -> "DataPaths":
        return cls(
            its2=Path(its2).expanduser(),
            trnl=Path(trnl).expanduser(),
            morph=Path(morph).expanduser() if morph is not None else None,
            trnl_its2=Path(trnl_its2).expanduser(),
            soil=Path(soil).expanduser(),
        )


@dataclass(frozen=True)
class PreparedData:
    """Aligned feature matrices and target vector."""

    datasets: Mapping[str, pd.DataFrame]
    target: pd.Series
    metadata: pd.DataFrame

    def summary(self) -> pd.DataFrame:
        rows = []
        for method, matrix in self.datasets.items():
            rows.append(
                {
                    "method": method,
                    "samples": matrix.shape[0],
                    "families": matrix.shape[1],
                    "presences": int(matrix.to_numpy().sum()),
                }
            )
        return pd.DataFrame(rows)


def _read_feature_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".feather", ".arrow"}:
        frame = pd.read_feather(path)
    elif suffix == ".csv":
        frame = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported feature-table format: {path}")

    if "Sample" not in frame.columns:
        frame = frame.rename(columns={frame.columns[0]: "Sample"})
    if frame["Sample"].duplicated().any():
        duplicates = frame.loc[frame["Sample"].duplicated(), "Sample"].tolist()
        raise ValueError(f"Duplicate sample IDs in {path}: {duplicates[:5]}")

    frame = frame.set_index("Sample")
    frame.index = frame.index.astype(str)
    return frame.apply(pd.to_numeric, errors="raise")


def _read_soil_table(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    sample_column = "Sample_Name" if "Sample_Name" in frame.columns else "Sample"
    if sample_column not in frame.columns:
        raise ValueError("Soil metadata must contain 'Sample_Name' or 'Sample'.")
    if frame[sample_column].duplicated().any():
        raise ValueError("Soil metadata contains duplicate sample IDs.")
    frame = frame.set_index(sample_column)
    frame.index = frame.index.astype(str)
    return frame


def normalize_sample_ids(index: pd.Index) -> pd.Index:
    """Match the R substitutions applied to molecular sample names."""

    cleaned = index.astype(str).str.replace(r"DNAPool[1-6]_", "", regex=True)
    cleaned = cleaned.str.replace("-", "", regex=False)
    cleaned = cleaned.str.replace("_", "", regex=False)
    return pd.Index(cleaned, name=index.name)


def _drop_zero_rows_and_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.loc[:, frame.sum(axis=0) > 0]
    frame = frame.loc[frame.sum(axis=1) > 0]
    return frame


def _clean_features(
    frame: pd.DataFrame,
    *,
    normalize_ids: bool,
    excluded_samples: tuple[str, ...],
    fill_missing: bool,
) -> pd.DataFrame:
    output = frame.copy()
    if fill_missing:
        output = output.fillna(0.0)
    elif output.isna().any().any():
        raise ValueError(
            "Missing feature values were found in a table where the R workflow "
            "did not replace missing values with zero."
        )
    if normalize_ids:
        output.index = normalize_sample_ids(output.index)
        if output.index.duplicated().any():
            raise ValueError("Sample-ID normalization produced duplicate IDs.")

    output = output.loc[~output.index.isin(excluded_samples)]
    keep_columns = [
        column
        for column in output.columns
        if column not in UNWANTED_TAXA and not TAXONOMIC_SUFFIX_PATTERN.search(str(column))
    ]
    output = output.loc[:, keep_columns]
    return _drop_zero_rows_and_columns(output)


def prepare_data(
    paths: DataPaths,
    *,
    target_column: str = "KG_Main",
    binary: bool = True,
    methods: Sequence[str] = METHODS,
    cohort_samples: Sequence[str] | None = None,
) -> PreparedData:
    """Prepare selected methods using the method-specific R workflow."""

    selected_methods = tuple(methods)
    if not selected_methods:
        raise ValueError("methods must contain at least one measurement method.")
    if len(set(selected_methods)) != len(selected_methods):
        raise ValueError("methods contains duplicate entries.")
    unknown_methods = sorted(set(selected_methods).difference(METHODS))
    if unknown_methods:
        raise ValueError(f"Unknown measurement methods: {unknown_methods}.")

    method_paths = {
        "trnl": paths.trnl,
        "its2": paths.its2,
        "morph": paths.morph,
        "trnl_its2": paths.trnl_its2,
    }
    missing_paths = [method for method in selected_methods if method_paths[method] is None]
    if missing_paths:
        raise ValueError(f"Missing input paths for selected methods: {missing_paths}.")
    raw = {
        method: _read_feature_table(method_paths[method])  # type: ignore[arg-type]
        for method in selected_methods
    }

    # These choices intentionally match the supplied R code. The four tables
    # are different methods and are not cleaned as though they were identical.
    normalize_by_method = {"trnl": True, "its2": True, "morph": False, "trnl_its2": False}
    fill_missing_by_method = {"trnl": True, "its2": True, "morph": False, "trnl_its2": False}
    exclusions = {
        "trnl": TRNL_CROSS_CONTAMINATION_SAMPLES + LOW_READ_COUNT_SAMPLES,
        "its2": LOW_READ_COUNT_SAMPLES,
        "morph": (),
        "trnl_its2": (),
    }

    cleaned = {
        method: _clean_features(
            frame,
            normalize_ids=normalize_by_method[method],
            excluded_samples=exclusions[method],
            fill_missing=fill_missing_by_method[method],
        )
        for method, frame in raw.items()
    }

    soil = _read_soil_table(paths.soil)
    if target_column not in soil.columns:
        raise ValueError(f"Soil metadata does not contain target column {target_column!r}.")

    # A supplied cohort fixes both sample identity and order. Otherwise, follow
    # the first selected table's row order, analogous to Reduce(intersect, ...).
    if cohort_samples is None:
        candidate_samples = cleaned[selected_methods[0]].index.astype(str).tolist()
    else:
        candidate_samples = [str(sample).strip() for sample in cohort_samples]
        if not candidate_samples or any(not sample for sample in candidate_samples):
            raise ValueError("cohort_samples must contain non-empty sample IDs.")
        if len(set(candidate_samples)) != len(candidate_samples):
            raise ValueError("cohort_samples contains duplicate sample IDs.")
    common_samples = [
        sample
        for sample in candidate_samples
        if all(sample in cleaned[method].index for method in selected_methods)
        and sample in soil.index
    ]
    if not common_samples:
        raise ValueError(
            "No sample IDs overlap across the selected feature tables and soil metadata."
        )

    target = soil.loc[common_samples, target_column]
    nonmissing_samples = target.index[target.notna()].tolist()
    target = target.loc[nonmissing_samples].astype(str).rename(target_column)
    aligned_soil = soil.loc[nonmissing_samples].copy()

    datasets: dict[str, pd.DataFrame] = {}
    for method in selected_methods:
        matrix = cleaned[method].loc[nonmissing_samples]
        matrix = _drop_zero_rows_and_columns(matrix)
        # Dropping a row here would make methods incomparable and indicates bad data.
        if not matrix.index.equals(target.index):
            missing = target.index.difference(matrix.index).tolist()
            raise ValueError(f"{method} has zero-sum rows after alignment: {missing[:5]}")
        if binary:
            matrix = matrix.gt(0).astype(np.uint8)
        datasets[method] = matrix

    if target.nunique() < 2:
        raise ValueError("The target must contain at least two classes.")
    return PreparedData(datasets=datasets, target=target, metadata=aligned_soil)
