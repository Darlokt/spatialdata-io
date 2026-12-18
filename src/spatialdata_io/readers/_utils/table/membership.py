"""Validate region and instance identifiers for table linkage."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import pandas as pd

from spatialdata_io.readers._utils.errors import ReaderFormatError

if TYPE_CHECKING:
    from collections.abc import Mapping


type _IdentifierFamily = Literal["integer", "string"]
type _IntegerDType = np.dtype[np.signedinteger[Any] | np.unsignedinteger[Any]]

_OBSERVED_INTEGER_DTYPES = frozenset(
    np.dtype(dtype)
    for dtype in (
        np.int16,
        np.int32,
        np.int64,
        np.uint16,
        np.uint32,
        np.uint64,
    )
)
_MISMATCH_PREVIEW_SIZE = 5


type _ObservedIdentifiers = _IntegerDType | Literal["string"]


@dataclass(frozen=True, slots=True)
class TableLinkage:
    """Describe the observation columns linking a table to spatial regions.

    Parameters
    ----------
    regions
        Ordered nonempty region names. Every region must occur in the table.
    region_key
        Observation column containing region names.
    instance_key
        Observation column containing region-local instance identifiers.

    Raises
    ------
    ValueError
        If regions are empty or repeated, either key is empty, or the keys are
        identical.
    """

    regions: tuple[str, ...]
    region_key: str
    instance_key: str

    def __post_init__(self) -> None:
        """Validate that regions are nonempty and unique and that the two keys are distinct and nonempty."""
        if not self.regions:
            message = "TableLinkage.regions must contain at least one region."
            raise ValueError(message)
        if not all(self.regions):
            message = "TableLinkage.regions must not contain empty names."
            raise ValueError(message)
        duplicates = tuple(region for region, count in Counter(self.regions).items() if count > 1)
        if duplicates:
            message = f"TableLinkage.regions must not contain duplicates; found {duplicates!r}."
            raise ValueError(message)
        if not self.region_key or not self.instance_key:
            message = "TableLinkage observation keys must be nonempty."
            raise ValueError(message)
        if self.region_key == self.instance_key:
            message = "TableLinkage.region_key and instance_key must be distinct."
            raise ValueError(message)


def _categorical_values(values: pd.Series | pd.Index) -> pd.Index | pd.Series:
    """Return the categories of categorical ``values``, otherwise ``values`` itself."""
    dtype = values.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        return dtype.categories
    return values


def _inferred_family(values: pd.Series | pd.Index) -> _IdentifierFamily | None:
    """Classify identifiers as ``"integer"`` or ``"string"``.

    Categorical data is classified by its categories. Booleans and any other or mixed
    content return ``None``.
    """
    inspected = _categorical_values(values)
    dtype = inspected.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return None
    if pd.api.types.is_integer_dtype(dtype):
        return "integer"
    if isinstance(dtype, pd.StringDtype):
        return "string"
    inferred = pd.api.types.infer_dtype(inspected, skipna=False)
    if inferred == "integer":
        return "integer"
    if inferred in {"string", "unicode"}:
        return "string"
    return None


def _observed_identifier_kind(values: pd.Series) -> _ObservedIdentifiers:
    """Return the kind of the table instance identifiers.

    Only strings and parser-compatible 16-, 32- or 64-bit integers are accepted.
    """
    family = _inferred_family(values)
    inspected = _categorical_values(values)
    if family == "string":
        return "string"
    if family == "integer":
        dtype = inspected.dtype
        if dtype in _OBSERVED_INTEGER_DTYPES:
            return cast("_IntegerDType", dtype)
    message = (
        f"Expected homogeneous strings or parser-compatible signed or unsigned 16-, 32-, or 64-bit integer "
        f"identifiers. Found instance identifiers with dtype {values.dtype!s}."
    )
    raise ReaderFormatError(message)


def _validate_region_values(values: pd.Series, linkage: TableLinkage) -> None:
    """Require non-null string regions that are exactly the declared regions."""
    if bool(values.isna().any()):
        message = (
            f"Expected non-null string region identifiers. "
            f"Found null values in observation column {linkage.region_key!r}."
        )
        raise ReaderFormatError(message)
    if len(values) == 0:
        message = f"Expected exactly the declared regions {linkage.regions!r}. Found no observed regions."
        raise ReaderFormatError(message)
    if _inferred_family(values) != "string":
        message = (
            f"Expected homogeneous non-null string region identifiers. "
            f"Found region identifiers with dtype {values.dtype!s}."
        )
        raise ReaderFormatError(message)

    observed = tuple(pd.unique(values).tolist())
    if set(observed) != set(linkage.regions):
        message = f"Expected exactly the declared regions {linkage.regions!r}. Found observed regions {observed!r}."
        raise ReaderFormatError(message)


def _validate_instance_values(values: pd.Series) -> _ObservedIdentifiers:
    """Reject null instance identifiers and return their validated kind."""
    if bool(values.isna().any()):
        message = (
            "Expected non-null homogeneous string or integer instance identifiers. Found null instance identifiers."
        )
        raise ReaderFormatError(message)
    return _observed_identifier_kind(values)


def _validate_expected_index(
    index: pd.Index,
    *,
    region: str,
) -> _IdentifierFamily:
    """Require a unique, non-null, one-level integer or string target index and return its family."""
    if index.nlevels != 1:
        message = (
            f"Expected a one-level target instance index. "
            f"Found a {index.nlevels}-level target index for region {region!r}."
        )
        raise ReaderFormatError(message)
    if index.hasnans:
        message = f"Expected non-null target instance identifiers. Found null target identifiers for region {region!r}."
        raise ReaderFormatError(message)
    if not index.is_unique:
        message = (
            f"Expected unique target instance identifiers. Found duplicate target identifiers for region {region!r}."
        )
        raise ReaderFormatError(message)

    family = _inferred_family(index)
    if family is None:
        message = (
            f"Expected homogeneous non-boolean integer or string target identifiers. "
            f"Found target identifiers with dtype {index.dtype!s} for region {region!r}."
        )
        raise ReaderFormatError(message)
    return family


def _integer_comparison_values(
    index: pd.Index,
    *,
    dtype: _IntegerDType,
    region: str,
) -> np.ndarray:
    """Return target identifiers cast to the observed integer dtype.

    A value outside the range of ``dtype`` is an error, so the cast is always lossless.
    """
    values = index.to_numpy(copy=False)
    if values.size == 0:
        return values.astype(dtype, copy=False)
    minimum = int(values.min())
    maximum = int(values.max())
    limits = np.iinfo(dtype)
    if minimum < limits.min or maximum > limits.max:
        message = (
            f"Expected values losslessly representable by observed dtype {dtype!s}. "
            f"Found target identifier range [{minimum}, {maximum}] for region {region!r}."
        )
        raise ReaderFormatError(message)
    return values.astype(dtype, copy=False)


def _validate_membership(
    observed: pd.Index,
    target: pd.Index,
    kind: _ObservedIdentifiers,
    *,
    region: str,
) -> None:
    """Require the same IDs on both sides of a regional link, in any order.

    Check integer range before comparing in the observation dtype. Mixing
    signed and unsigned 64-bit IDs can otherwise round distinct values to
    the same floating-point number.
    """
    family = _validate_expected_index(target, region=region)
    expected_family = "string" if isinstance(kind, str) else "integer"
    if family != expected_family:
        message = (
            f"Expected {expected_family} identifiers matching the table instance column. "
            f"Found {family} target identifiers for region {region!r}."
        )
        raise ReaderFormatError(message)

    if not isinstance(kind, str):
        target = pd.Index(_integer_comparison_values(target, dtype=kind, region=region))

    if observed.equals(target):
        return

    missing = target.difference(observed, sort=False)
    unexpected = observed.difference(target, sort=False)
    if len(missing) or len(unexpected):
        message = (
            f"Expected exact target-instance membership for every supplied region. "
            f"Found {len(missing)} target pairs missing from the table and {len(unexpected)} unexpected table pairs "
            f"in region {region!r}; missing preview {missing[:_MISMATCH_PREVIEW_SIZE].tolist()!r}, unexpected "
            f"preview {unexpected[:_MISMATCH_PREVIEW_SIZE].tolist()!r}."
        )
        raise ReaderFormatError(message)


def validate_instances(obs: pd.DataFrame, linkage: TableLinkage, targets: Mapping[str, pd.Index]) -> None:
    """Validate the linkage columns and supplied target indexes region by region.

    Every declared region must occur, and an instance ID may repeat only
    across different regions. Compare exact membership where the reader
    supplied a target index. Other regions still undergo the same ID and
    uniqueness checks without computing a lazy mask.
    """
    missing_columns = tuple(key for key in (linkage.region_key, linkage.instance_key) if key not in obs)
    if missing_columns:
        message = (
            f"Expected linkage columns {linkage.region_key!r} and {linkage.instance_key!r}. "
            f"Found missing observation columns {missing_columns!r}."
        )
        raise ReaderFormatError(message)

    region_values = obs[linkage.region_key]
    instance_values = obs[linkage.instance_key]
    _validate_region_values(region_values, linkage)
    identifiers = _validate_instance_values(instance_values)

    groups = (
        ((linkage.regions[0], instance_values),)
        if len(linkage.regions) == 1
        else instance_values.groupby(region_values, observed=True, sort=False)
    )
    for region, values in groups:
        index = pd.Index(values.array)
        if not index.is_unique:
            preview = index[index.duplicated(keep=False)][:_MISMATCH_PREVIEW_SIZE].tolist()
            message = (
                f"Expected unique instance identifiers within each region. "
                f"Found duplicate (region, instance) pairs in region {region!r}; preview {preview!r}."
            )
            raise ReaderFormatError(message)

        if region in targets:
            _validate_membership(index, targets[region], identifiers, region=region)
