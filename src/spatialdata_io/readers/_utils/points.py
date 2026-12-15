"""Shared contracts for lazy transcript points."""

from __future__ import annotations

import reprlib
import warnings
from contextlib import contextmanager
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from dask.dataframe import Series

    from spatialdata_io.readers._utils.errors import ReaderErrorContext


def require_known_categories(features: Series, *, context: ReaderErrorContext, path: Path) -> None:
    """Reject Dask's reserved category before PointsModel can scan every event."""
    if not features.cat.known:
        raise context.error(
            path,
            found="a feature name reserved by Dask for unknown categories (__UNKNOWN_CATEGORIES__)",
            expected="a known categorical vocabulary for lazy transcripts",
        )


def categorize_features(
    values: pd.Series, vocabulary: pd.Index, /, *, context: ReaderErrorContext, path: Path
) -> pd.Categorical:
    """Encode a partition in vocabulary order, rejecting unknown or missing features.

    ``vocabulary`` contains unique source feature names. Point partitions can
    repeat those names millions of times, so factorize on the source dtype first
    and look up only the distinct values.
    """
    inverse, distinct = pd.factorize(values, use_na_sentinel=False)
    codes = vocabulary.get_indexer(distinct)
    unknown = codes < 0
    if unknown.any():
        field = values.name or "feature"
        examples = distinct.take(unknown.nonzero()[0][:5]).tolist()
        raise context.error(
            path,
            found=f"unknown {field} values {reprlib.Repr(maxstring=80).repr(examples)}",
            expected=f"{field} values from the count matrix",
        )
    return pd.Categorical.from_codes(codes[inverse], categories=vocabulary)


@contextmanager
def suppress_points_index_warning() -> Generator[None]:
    """Let PointsModel retain intentionally unknown divisions without warning about sorting."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"The index of the dataframe is not monotonic increasing\. It is recommended to sort",
            category=UserWarning,
        )
        yield
