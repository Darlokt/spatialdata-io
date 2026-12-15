"""Shared contracts for lazy transcript points."""

from __future__ import annotations

import reprlib
import warnings
from typing import TYPE_CHECKING, Literal

import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from dask.dataframe import DataFrame
    from spatialdata.transformations import BaseTransformation

    from spatialdata_io.readers._utils.errors import ReaderErrorContext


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


def parse_transcript_points(  # noqa: PLR0913 - Keep model choices and vocabulary diagnostics explicit.
    frame: DataFrame,
    /,
    *,
    axes: Literal["xy", "xyz"],
    feature_key: str,
    transformations: Mapping[str, BaseTransformation],
    context: ReaderErrorContext,
    path: Path,
    instance_key: str | None = None,
    sort: bool = False,
) -> DataFrame:
    """Parse normalized XY or XYZ transcripts without scanning features or the index.

    The reader supplies native coordinate columns and a categorical feature
    column. Report an unknown vocabulary against its declaring artifact.
    Pass an explicit sort flag to PointsModel even for independent partitions
    with intentionally unknown divisions.
    """
    from spatialdata.models import PointsModel  # noqa: PLC0415 - Partition encoding needs only pandas.

    if not frame[feature_key].cat.known:
        raise context.error(
            path,
            found="a feature name reserved by Dask for unknown categories (__UNKNOWN_CATEGORIES__)",
            expected="a known categorical vocabulary for lazy transcripts",
        )

    with warnings.catch_warnings():
        if not sort:
            warnings.filterwarnings(
                "ignore",
                message=r"The index of the dataframe is not monotonic increasing\. It is recommended to sort",
                category=UserWarning,
            )
        return PointsModel.parse(
            frame,
            coordinates={axis: axis for axis in axes},
            feature_key=feature_key,
            instance_key=instance_key,
            transformations=transformations,
            sort=sort,
        )
