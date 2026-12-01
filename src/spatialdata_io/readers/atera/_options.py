"""Validate Atera product and feature selections before opening the ROI.

Count selectors address feature types such as ``Gene Expression`` or stable
matrix feature IDs. Transcript selectors address names in the molecule
archive's independent vocabulary. Each selector requires its own product.

A linked table requires its selected cell target. Each morphology level
option selects a stored grid or omits that image. Generated pyramid factors
require a raster and apply to every selected raster. Discovery and element
builders receive one immutable product selection.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from spatialdata_io._raster_defaults import DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils.geometry import InvalidGeometryPolicy, validate_invalid_geometry_policy
from spatialdata_io.readers._utils.image import make_raster_options, validate_tiff_index

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.image import RasterOptions


def _names(values: Sequence[str] | None, option: str) -> tuple[str, ...] | None:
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

    @property
    def cells(self) -> bool:
        """Whether to open the segmentation archive."""
        return self.cell_labels or self.cell_boundaries or self.nucleus_labels or self.nucleus_boundaries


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
    scale_factors: Sequence[int] = DEFAULT_SCALE_FACTORS,
) -> Products:
    """Reject inconsistent product requests and freeze borrowed feature sequences."""
    flags = (
        include_table,
        include_cell_labels,
        include_nucleus_labels,
        include_cell_boundaries,
        include_nucleus_boundaries,
        include_transcripts,
    )
    if any(not isinstance(flag, bool) for flag in flags):
        message = "Atera include_* switches must be booleans."
        raise TypeError(message)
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
    if feature_types is not None and feature_ids is not None:
        message = "Choose one of feature_types and feature_ids."
        raise ValueError(message)
    if not include_table and (feature_ids is not None or feature_types is not None):
        message = "Feature selection requires include_table=True."
        raise ValueError(message)
    if not include_transcripts and transcript_features is not None:
        message = "transcript_features requires include_transcripts=True."
        raise ValueError(message)
    validate_tiff_index(morphology_level, parameter="morphology_level", optional=True)
    validate_tiff_index(morphology_3d_level, parameter="morphology_3d_level", optional=True)
    raster = make_raster_options(scale_factors)
    if raster.scale_factors and not (
        include_cell_labels or include_nucleus_labels or morphology_level is not None or morphology_3d_level is not None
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
        cell_labels=include_cell_labels,
        nucleus_labels=include_nucleus_labels,
        cell_boundaries=include_cell_boundaries,
        nucleus_boundaries=include_nucleus_boundaries,
        invalid=validate_invalid_geometry_policy(invalid_geometries),
        transcripts=include_transcripts,
        transcript_features=_names(transcript_features, "transcript_features"),
        morphology=morphology_level,
        volume=morphology_3d_level,
        raster=raster,
    )
