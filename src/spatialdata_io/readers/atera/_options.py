"""Validate Atera product and feature selections before opening the ROI.

Count selectors address feature types such as ``Gene Expression`` or stable
matrix feature IDs. Row selectors use packed cell IDs or positive-area
overlap of source boxes in global micrometres. Transcript selectors address
names in the molecule archive's independent vocabulary. Each selector
requires its own product.

A linked table requires its selected cell target. Each morphology level
option selects a stored grid or omits that image. A gridded boundary level
selects vertex detail, with an independent owner-box window. Generated
pyramid factors require a raster and apply to every selected raster.
Discovery and element builders receive one immutable product selection.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from spatialdata_io._raster_defaults import DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._explorer.alignment import select_he_alignment
from spatialdata_io.readers._utils.geometry.policy import InvalidGeometryPolicy, validate_invalid_geometry_policy
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.image.tiff.selection import validate_tiff_index

if TYPE_CHECKING:
    from spatialdata_io.readers._explorer.alignment import HeAlignment
    from spatialdata_io.readers._utils.image.options import RasterOptions

_BBOX_SIZE = 4


def _bbox(
    value: tuple[float, float, float, float] | None,
    option: str,
) -> tuple[float, float, float, float] | None:
    """Normalize a finite, positive-area XY window while preserving an omitted query."""
    if value is None:
        return None
    if not isinstance(value, tuple) or len(value) != _BBOX_SIZE or any(type(v) not in (int, float) for v in value):
        message = f"{option} requires four numbers (xmin, ymin, xmax, ymax)."
        raise TypeError(message)
    try:
        xmin, ymin, xmax, ymax = map(float, value)
    except OverflowError as error:
        message = f"{option} coordinates must be finite."
        raise ValueError(message) from error
    if not all(map(math.isfinite, (xmin, ymin, xmax, ymax))) or xmin >= xmax or ymin >= ymax:
        message = f"{option} must have finite coordinates and positive width and height."
        raise ValueError(message)
    return xmin, ymin, xmax, ymax


def _cell_ids(values: Sequence[int] | None) -> tuple[int, ...] | None:
    """Freeze distinct packed int64 identifiers and exclude the unassigned sentinel."""
    if values is None:
        return None
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        message = "table_cell_ids requires a sequence of packed integer cell IDs."
        raise TypeError(message)
    ids = tuple(values)
    if (
        not ids
        or any(type(v) is not int or v == -1 or not -(2**63) <= v < 2**63 for v in ids)
        or len(set(ids)) != len(ids)
    ):
        message = "table_cell_ids requires distinct packed int64 cell IDs and excludes the unassigned sentinel -1."
        raise ValueError(message)
    return ids


def _validate_table_selection(
    *,
    include_table: bool,
    feature_types: Sequence[str] | Literal["all"] | None,
    feature_ids: Sequence[str] | None,
    table_cell_ids: Sequence[int] | None,
    table_bbox: tuple[float, float, float, float] | None,
) -> None:
    """Enforce mutually exclusive row and feature selectors and require a table."""
    if feature_types is not None and feature_ids is not None:
        message = "Choose one of feature_types and feature_ids."
        raise ValueError(message)
    if table_cell_ids is not None and table_bbox is not None:
        message = "Choose one of table_cell_ids and table_bbox."
        raise ValueError(message)
    if not include_table and any(
        value is not None for value in (feature_types, feature_ids, table_cell_ids, table_bbox)
    ):
        selection = "Feature" if feature_ids is not None or feature_types is not None else "Cell"
        message = f"{selection} selection requires include_table=True."
        raise ValueError(message)


def _names(values: Sequence[str] | None, option: str) -> tuple[str, ...] | None:
    """Freeze a sequence of distinct literal names without changing their spelling."""
    if values is None:
        return None
    if isinstance(values, str) or not isinstance(values, Sequence):
        message = f"{option} requires a sequence of names."
        raise TypeError(message)
    names = tuple(values)
    if (
        not names
        or any(not isinstance(value, str) or not value.strip() for value in names)
        or len(set(names)) != len(names)
    ):
        message = f"{option} requires distinct nonempty names."
        raise ValueError(message)
    return names


@dataclass(frozen=True, slots=True)
class GriddedCellSelection:
    """One stored outline detail level and its optional owner-box window."""

    level: int
    bbox: tuple[float, float, float, float] | None


def _cell_boundary_grid(
    level: int | None, bbox: tuple[float, float, float, float] | None, *, include: bool
) -> GriddedCellSelection | None:
    """Validate the native detail level and its optional box window for enabled cell outlines."""
    if level is None:
        if bbox is not None:
            message = "cell_boundary_bbox requires a cell_boundary_level."
            raise ValueError(message)
        return None
    if not include:
        message = "cell_boundary_level requires include_cell_boundaries=True."
        raise ValueError(message)
    if type(level) is not int:
        message = "cell_boundary_level requires an integer."
        raise TypeError(message)
    if level < 0:
        message = "cell_boundary_level must be nonnegative."
        raise ValueError(message)
    return GriddedCellSelection(level, _bbox(bbox, "cell_boundary_bbox"))


@dataclass(frozen=True, slots=True)
class Products:
    """Validated options; optional independent products keep their own selection."""

    table: bool
    target: Literal["cell_labels", "cell_boundaries"] | None
    types: tuple[str, ...] | Literal["all"] | None
    ids: tuple[str, ...] | None
    cell_labels: bool
    nucleus_labels: bool
    cell_boundaries: bool
    nucleus_boundaries: bool
    invalid: InvalidGeometryPolicy
    transcripts: bool
    transcript_features: tuple[str, ...] | None
    morphology: int | None
    volume: int | None
    raster: RasterOptions
    table_cell_ids: tuple[int, ...] | None = None
    table_bbox: tuple[float, float, float, float] | None = None
    aligned_images: HeAlignment | None = None
    cell_boundary_grid: GriddedCellSelection | None = None

    @property
    def cells(self) -> bool:
        """Whether to open the segmentation archive."""
        return (
            self.cell_labels
            or self.cell_boundaries
            or self.nucleus_labels
            or self.nucleus_boundaries
            or self.table_bbox is not None
        )


def select_products(  # noqa: PLR0913
    *,
    include_table: bool,
    table_target: Literal["cell_labels", "cell_boundaries"] | None,
    feature_types: Sequence[str] | Literal["all"] | None,
    feature_ids: Sequence[str] | None,
    include_cell_labels: bool,
    include_nucleus_labels: bool,
    include_cell_boundaries: bool,
    include_nucleus_boundaries: bool,
    invalid_geometries: InvalidGeometryPolicy,
    include_transcripts: bool,
    transcript_features: Sequence[str] | None,
    morphology_level: int | None,
    morphology_3d_level: int | None,
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] | tuple[int, int, int, int] | None = None,
    include_aligned_images: bool = False,
    he_alignment: Literal["auto", "similarity", "affine"] = "auto",
    table_cell_ids: Sequence[int] | None = None,
    table_bbox: tuple[float, float, float, float] | None = None,
    cell_boundary_level: int | None = None,
    cell_boundary_bbox: tuple[float, float, float, float] | None = None,
) -> Products:
    """Reject inconsistent product requests and freeze borrowed feature sequences."""
    flags = (
        include_table,
        include_cell_labels,
        include_nucleus_labels,
        include_cell_boundaries,
        include_nucleus_boundaries,
        include_transcripts,
        include_aligned_images,
    )
    if any(not isinstance(flag, bool) for flag in flags):
        message = "Atera include_* switches must be booleans."
        raise TypeError(message)
    aligned_images = select_he_alignment(he_alignment, include_aligned_images=include_aligned_images)

    if table_target is not None and not isinstance(table_target, str):
        message = "table_target requires a target name or None."
        raise TypeError(message)
    if table_target not in (None, "cell_labels", "cell_boundaries"):
        message = "table_target must be 'cell_labels', 'cell_boundaries' or None."
        raise ValueError(message)
    if include_table and (
        (table_target == "cell_labels" and not include_cell_labels)
        or (table_target == "cell_boundaries" and not include_cell_boundaries)
    ):
        message = "The requested table_target must be included in the returned elements."
        raise ValueError(message)
    _validate_table_selection(
        include_table=include_table,
        feature_types=feature_types,
        feature_ids=feature_ids,
        table_cell_ids=table_cell_ids,
        table_bbox=table_bbox,
    )
    if not include_transcripts and transcript_features is not None:
        message = "transcript_features requires include_transcripts=True."
        raise ValueError(message)

    validate_tiff_index(morphology_level, parameter="morphology_level", optional=True)
    validate_tiff_index(morphology_3d_level, parameter="morphology_3d_level", optional=True)
    raster = make_raster_options(scale_factors, chunks, allow_volume=True)
    if raster.scale_factors not in (DEFAULT_SCALE_FACTORS, ()) and not (
        include_cell_labels
        or include_nucleus_labels
        or morphology_level is not None
        or morphology_3d_level is not None
        or include_aligned_images
    ):
        message = "scale_factors require a selected Atera image or mask."
        raise ValueError(message)
    if not any(flags) and morphology_level is None and morphology_3d_level is None:
        message = "Select at least one Atera product."
        raise ValueError(message)

    types = (
        "all" if isinstance(feature_types, str) and feature_types == "all" else _names(feature_types, "feature_types")
    )
    return Products(
        table=include_table,
        target=table_target if include_table else None,
        types=types,
        ids=_names(feature_ids, "feature_ids"),
        table_cell_ids=_cell_ids(table_cell_ids),
        table_bbox=_bbox(table_bbox, "table_bbox"),
        cell_labels=include_cell_labels,
        nucleus_labels=include_nucleus_labels,
        cell_boundaries=include_cell_boundaries,
        nucleus_boundaries=include_nucleus_boundaries,
        invalid=validate_invalid_geometry_policy(invalid_geometries),
        transcripts=include_transcripts,
        transcript_features=_names(transcript_features, "transcript_features"),
        morphology=morphology_level,
        volume=morphology_3d_level,
        aligned_images=aligned_images,
        cell_boundary_grid=_cell_boundary_grid(
            cell_boundary_level, cell_boundary_bbox, include=include_cell_boundaries
        ),
        raster=raster,
    )
