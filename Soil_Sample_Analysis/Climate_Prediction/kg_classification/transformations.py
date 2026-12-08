"""Library-backed feature representations for model comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _validate_abundance(X: pd.DataFrame) -> None:
    values = X.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Feature matrices must contain only finite values.")
    if (values < 0).any():
        raise ValueError("Feature matrices cannot contain negative abundances.")
    if (values.sum(axis=1) <= 0).any():
        raise ValueError("Every sample must have a positive total abundance.")


def binary_representation(X: pd.DataFrame) -> pd.DataFrame:
    """Convert taxa abundances to presence/absence."""

    _validate_abundance(X)
    return X.gt(0).astype(np.uint8)


def proportion_representation(X: pd.DataFrame) -> pd.DataFrame:
    """Close each sample to a composition summing to one."""

    _validate_abundance(X)
    proportions = X.astype(float).div(X.sum(axis=1), axis=0)
    return proportions


def clr_representation(X: pd.DataFrame, *, delta: float = 1e-6) -> pd.DataFrame:
    """Apply scikit-bio multiplicative zero replacement followed by CLR."""

    if not 0 < delta < 1:
        raise ValueError("CLR delta must lie strictly between zero and one.")
    try:
        from skbio.stats.composition import clr, multi_replace
    except ImportError as exc:
        raise ImportError(
            "CLR comparison requires scikit-bio. Install it in the active "
            "environment with: conda install -c conda-forge scikit-bio"
        ) from exc

    proportions = proportion_representation(X)
    zero_replaced = multi_replace(proportions.to_numpy(), delta=delta)
    transformed = clr(zero_replaced)
    return pd.DataFrame(transformed, index=X.index, columns=X.columns)


def build_representations(
    X: pd.DataFrame,
    *,
    clr_delta: float = 1e-6,
) -> dict[str, pd.DataFrame]:
    """Return binary, proportion, and CLR forms of one method's data."""

    proportions = proportion_representation(X)
    try:
        from skbio.stats.composition import clr, multi_replace
    except ImportError as exc:
        raise ImportError(
            "CLR comparison requires scikit-bio. Install it in the active "
            "environment with: conda install -c conda-forge scikit-bio"
        ) from exc

    zero_replaced = multi_replace(proportions.to_numpy(), delta=clr_delta)
    clr_values = clr(zero_replaced)
    return {
        "binary": X.gt(0).astype(np.uint8),
        "proportion": proportions,
        "clr": pd.DataFrame(clr_values, index=X.index, columns=X.columns),
    }
