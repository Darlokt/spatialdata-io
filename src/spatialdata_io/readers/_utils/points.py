"""Shared contracts for lazy transcript points."""

from __future__ import annotations

import reprlib
import warnings
from typing import TYPE_CHECKING, Literal

import pandas as pd

from spatialdata_io.readers._utils.errors import ReaderFormatError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from dask.dataframe import DataFrame
    from spatialdata.transformations import BaseTransformation


def categorize_features(values: pd.Series, vocabulary: pd.Index, /) -> pd.Categorical:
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
        message = (
            f"Expected {field} values from the count matrix. "
            f"Found unknown {field} values {reprlib.Repr(maxstring=80).repr(examples)}."
        )
        raise ReaderFormatError(message)
    return pd.Categorical.from_codes(codes[inverse], categories=vocabulary)


def parse_transcript_points(  # noqa: PLR0913 - Keep model choices and vocabulary diagnostics explicit.
    frame: DataFrame,
    /,
    *,
    axes: Literal["xy", "xyz"],
    feature_key: str,
    transformations: Mapping[str, BaseTransformation],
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
        message = (
            "Expected a known categorical vocabulary for lazy transcripts. "
            "Found a feature name reserved by Dask for unknown categories (__UNKNOWN_CATEGORIES__)."
        )
        raise ReaderFormatError(message)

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
