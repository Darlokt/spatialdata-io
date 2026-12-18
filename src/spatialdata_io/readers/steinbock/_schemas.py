"""Validate Steinbock acquisition declarations, object IDs and measured features.

The H5AD index ``Object <id> in <image>`` must agree with the literal TIFF
filename in ``obs["Image"]``. The decimal object ID identifies a positive
label in that mask's integer range. If a panel is present, joining the
``channel`` and ``name`` fields with an underscore reproduces the OME
marker labels without splitting embedded underscores.

References
----------
https://github.com/BodenmillerGroup/steinbock/blob/848fc5ed547c5c98f25d69b29b75de9be9824f3c/steinbock/export/data.py
https://bodenmillergroup.github.io/steinbock/latest/file-types/
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
from spatialdata.models import TableModel

from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import anndata as ad
    from numpy.typing import NDArray


CELL_TABLE = SourceIdentity("steinbock", "cell table")
IMAGE_METADATA_CONTEXT = SourceIdentity("steinbock", "images.csv")
POSITIONS_CONTEXT = SourceIdentity("steinbock", "positions")
_DIMENSIONS = ("width_px", "height_px", "num_channels")
_EXTENTS = ("acquisition_width_um", "acquisition_height_um")
_TYPES = {"image": pa.string(), **dict.fromkeys(_DIMENSIONS, pa.uint64()), **dict.fromkeys(_EXTENTS, pa.float64())}
EMBEDDED_DIMENSIONS = tuple("image_" + field for field in _DIMENSIONS)
EMBEDDED_EXTENTS = tuple("image_" + field for field in _EXTENTS)
CENTROIDS = ("centroid-1", "centroid-0")
PANEL = ("channel", "name")
_OBJECT_NAME = re.compile(r"Object ([0-9]+) in (.+)", re.DOTALL)
_MAX_DIGITS = 20


@dataclass(frozen=True, slots=True)
class ImageMetadata:
    """Acquisition dimensions in YX, input channel count and optional XY micrometres per pixel."""

    shape: tuple[int, int]
    count: int
    spacing_um: tuple[float, float] | None


def image_metadata_types(header: Sequence[str]) -> pa.Schema:
    """Project literal UTF-8 filenames, unsigned dimensions and optional paired extents."""
    if (
        any("\x00" in name for name in header)
        or not {"image", *_DIMENSIONS}.issubset(header)
        or len(set(_EXTENTS).intersection(header)) == 1
    ):
        message = (
            f"Expected NUL-free names, image, width_px, height_px, num_channels and both acquisition extents or "
            f"neither. Found header {list(header)!r}."
        )
        raise ReaderFormatError(message)
    return pa.schema([(name, _TYPES[name]) for name in header if name in _TYPES])


def _declaration(
    name: str,
    dimensions: tuple[int, int, int],
    extents: tuple[float, float] | None,
) -> ImageMetadata:
    """Convert paired acquisition extents to XY spacing using native width and height."""
    width, height, count = dimensions
    spacing = None
    if extents is not None:
        spacing = (extents[0] / width, extents[1] / height)
        if not all(math.isfinite(v) and v > 0 for v in spacing):
            message = (
                f"Expected finite positive acquisition sizes giving positive spacing. Found {name} extents {extents}."
            )
            raise ReaderFormatError(message)
    return ImageMetadata((height, width), count, spacing)


def normalize_image_metadata(table: pa.Table, selected: set[str]) -> dict[str, ImageMetadata]:
    """Validate image names across the CSV and return metadata for selected rows.

    Each selected image needs pixel dimensions and a channel count.
    Physical width and height may both be absent for uncalibrated images.
    """
    frame = table.to_pandas(types_mapper=pd.ArrowDtype)
    names = frame["image"]
    if names.eq("").any() or not names.is_unique or names.str.contains("\x00", regex=False).any():
        message = "Expected unique exact image basenames. Found empty, duplicate or NUL-containing image names."
        raise ReaderFormatError(message)

    result = {}
    for row in frame.loc[names.isin(selected)].itertuples(index=False):
        dims = (row.width_px, row.height_px, row.num_channels)
        if any(v is pd.NA or v == 0 for v in dims):
            message = f"Expected positive width_px, height_px and num_channels. Found {row.image} dimensions {dims}."
            raise ReaderFormatError(message)

        extents = None
        if "acquisition_width_um" in frame:
            x, y = row.acquisition_width_um, row.acquisition_height_um
            # Only an empty CSV field is absent. Literal NaN must fail.
            if (x is pd.NA) != (y is pd.NA):
                message = (
                    f"Expected both acquisition extents or two empty fields. Found partial extents for {row.image}."
                )
                raise ReaderFormatError(message)
            if x is not pd.NA:
                extents = (x, y)

        result[row.image] = _declaration(row.image, dims, extents)
    return result


def _complete(frame: pd.DataFrame, fields: tuple[str, ...]) -> bool:
    """Require a related set of columns to be either complete or absent."""
    present = set(fields).intersection(frame.columns)
    if present and len(present) != len(fields):
        message = f"Expected all of {fields} or none. Found partial fields {sorted(present)}."
        raise ReaderFormatError(message)
    return bool(present)


def _real(column: pd.Series) -> bool:
    """Accept integer and floating-point columns as numerical declarations."""
    return pd.api.types.is_integer_dtype(column.dtype) or pd.api.types.is_float_dtype(column.dtype)


def _embedded_fields(obs: pd.DataFrame) -> list[str]:
    """Require positive integer dimensions whenever H5AD rows include acquisition extents."""
    extents = _complete(obs, EMBEDDED_EXTENTS)
    if not _complete(obs, EMBEDDED_DIMENSIONS):
        if extents:
            message = f"Expected {EMBEDDED_DIMENSIONS!s}. Found embedded extents without dimensions."
            raise ReaderFormatError(message)
        return []

    for field in EMBEDDED_DIMENSIONS:
        values = obs[field]
        if not pd.api.types.is_integer_dtype(values.dtype) or values.isna().any() or values.le(0).any():
            message = f"Expected positive non-null integers. Found invalid {field}."
            raise ReaderFormatError(message)
    fields = list(EMBEDDED_DIMENSIONS)
    if extents:
        fields.extend(EMBEDDED_EXTENTS)
        for field in EMBEDDED_EXTENTS:
            if not _real(obs[field]):
                message = f"Expected numeric acquisition extents. Found invalid {field}."
                raise ReaderFormatError(message)
    return fields


def embedded_metadata(obs: pd.DataFrame, groups: Mapping[str, NDArray[np.intp]]) -> dict[str, ImageMetadata]:
    """Require one consistent declaration per image, including repeated missing values."""
    fields = _embedded_fields(obs)
    if not fields:
        return {}

    extents = EMBEDDED_EXTENTS[0] in fields
    data = obs[fields]
    result = {}
    for name, rows in groups.items():
        subset = data.iloc[rows]
        inconsistent = subset.nunique(dropna=False).gt(1)
        if inconsistent.any():
            message = (
                f"Expected constant metadata per acquisition. "
                f"Found {name} varies in {inconsistent.index[inconsistent].tolist()}."
            )
            raise ReaderFormatError(message)
        width, height, count = (int(subset[field].iloc[0]) for field in EMBEDDED_DIMENSIONS)
        sizes = None
        if extents:
            x, y = (subset[field].iloc[0] for field in EMBEDDED_EXTENTS)
            if pd.isna(x) != pd.isna(y):
                message = f"Expected both extents present or both missing. Found partial extents for {name}."
                raise ReaderFormatError(message)
            if not pd.isna(x):
                sizes = (float(x), float(y))
        result[name] = _declaration(name, (width, height, count), sizes)
    return result


def _text(values: pd.Series | pd.Index) -> bool:
    """Check observed values for nonempty text without requiring unused categories to match."""
    if isinstance(values.dtype, pd.StringDtype):
        return not values.hasnans and not values.isin([""]).any()
    # Check only observed owners in categoricals with unused levels.
    return all(isinstance(value, str) and value for value in values.unique())


def validate_table(table: ad.AnnData) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Check the eager export, its axes and the literal acquisition labels."""
    if table.X is None or not table.n_vars:
        message = "Expected expression X with at least one feature. Found missing X or zero features."
        raise ReaderFormatError(message)
    obs, var = table.obs, table.var
    if not isinstance(obs, pd.DataFrame) or not isinstance(var, pd.DataFrame):
        message = "Steinbock requires eager H5AD data frames."
        raise TypeError(message)
    for axis, frame in (("obs", obs), ("var", var)):
        if (
            not frame.columns.is_unique
            or not _text(frame.columns)
            or not frame.index.is_unique
            or not _text(frame.index)
        ):
            message = f"Expected unique nonempty text names. Found invalid {axis} identifiers or columns."
            raise ReaderFormatError(message)

    if "Image" not in obs or not _text(obs["Image"]):
        message = "Expected literal TIFF filenames in obs['Image']. Found missing or invalid Image."
        raise ReaderFormatError(message)
    if "image" in obs and (not _text(obs["image"]) or obs["Image"].tolist() != obs["image"].tolist()):
        message = "Expected identical filenames per row. Found conflicting Image and image columns."
        raise ReaderFormatError(message)
    _check_destinations(table)
    return obs, var


def _check_destinations(table: ad.AnnData) -> None:
    """Reserve the position and linkage fields while allowing one original spatial embedding."""
    for key in table.obsm:
        if (
            key.lower() == "spatial_pixels"
            or (key.lower() == "spatial" and key != "spatial")
            or ("spatial" in table.obsm and key.lower() == "spatial_source")
        ):
            message = f"Expected unambiguous free position destinations. Found occupied obsm[{key!r}]."
            raise ReaderFormatError(message)
    for key in (POSITIONS_KEY, TableModel.ATTRS_KEY):
        if key in table.uns:
            message = f"Expected an unlinked export without position declarations. Found existing uns[{key!r}]."
            raise ReaderFormatError(message)


def measured_channels(var: pd.DataFrame) -> set[str] | None:
    """Build composite names without splitting source identifiers on underscores."""
    if not _complete(var, PANEL):
        return None
    for field in PANEL:
        if not _text(var[field]) or not var[field].is_unique:
            message = f"Expected unique nonempty text. Found invalid panel {field}."
            raise ReaderFormatError(message)
    if var["name"].tolist() != var.index.tolist():
        message = "Expected names in feature order. Found panel names differ from feature IDs."
        raise ReaderFormatError(message)
    channels = {f"{c}_{n}" for c, n in zip(var["channel"], var["name"], strict=True)}
    if len(channels) != len(var):
        message = "Expected unique composite OME channel names. Found ambiguous channel_name combinations."
        raise ReaderFormatError(message)
    return channels


def instance_identifiers(obs: pd.DataFrame, maxima: Mapping[str, int]) -> list[int]:
    """Extract exact segmentation IDs from compound observation names in row order.

    Require the embedded image name to match the row's acquisition, then
    check the positive decimal ID against that mask's integer capacity.
    """
    result = []
    for observation, name in zip(obs.index, obs["Image"], strict=True):
        match = _OBJECT_NAME.fullmatch(observation)
        if match is None or match[2] != name:
            message = (
                f"Expected Object <positive integer> in <Image>. Re-export with --data regionprops from the "
                f"measured segmentation. Found observation {observation[:120]!r} for {name!r}."
            )
            raise ReaderFormatError(message)
        digits = match[1].lstrip("0")
        identifier = int(digits) if 0 < len(digits) <= _MAX_DIGITS else 0
        if not 0 < identifier <= maxima[name]:
            message = f"Expected a positive ID up to {maxima[name]}. Found label {digits[:21] or '0'} in {name}."
            raise ReaderFormatError(message)
        result.append(identifier)
    return result


def centroid_xy(obs: pd.DataFrame) -> NDArray[np.float64] | None:
    """Return checked float64 XY pixel indices while retaining source columns."""
    if not _complete(obs, CENTROIDS):
        return None
    coordinates = np.empty((len(obs), 2), dtype=np.float64)
    for axis, field in enumerate(CENTROIDS):
        values = obs[field]
        if not _real(values) or values.isna().any():
            message = f"Expected non-null real numeric centroids. Found invalid {field}."
            raise ReaderFormatError(message)
        try:
            coordinates[:, axis] = pa.array(values).cast(pa.float64(), safe=True).to_numpy()
        except pa.ArrowInvalid as error:
            message = f"Expected centroids representable in float64. Found inexact {field}."
            raise ReaderFormatError(message) from error
    if not np.isfinite(coordinates).all():
        message = "Expected finite XY pixel indices. Found nonfinite centroids."
        raise ReaderFormatError(message)
    return coordinates
