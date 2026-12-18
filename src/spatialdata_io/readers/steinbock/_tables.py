"""Reconcile the concatenated H5AD with selected acquisitions and link it once.

The eager AnnData retains its export order. Each mask requires observations,
and each row links to one mask via its original image name and object ID.
Mask pixels remain lazy, so correspondence is a caller assertion.

Optional regionprops centroids use zero-based row and column indices.
Store them in XY order and add half a pixel before scaling to micrometres
when every acquisition has a complete calibration.

References
----------
https://bodenmillergroup.github.io/steinbock/latest/cli/export/
https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.regionprops
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, cast

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow as pa
from spatialdata.models import TableModel

from spatialdata_io._positions import POSITIONS_KEY, FixedFrame, RowFrames, set_position_metadata
from spatialdata_io.readers._utils.centroids import scale_regionprops_centroids
from spatialdata_io.readers._utils.errors import ReaderFormatError, add_source_note, reading, warn_user
from spatialdata_io.readers._utils.names import sanitize_column_names, sanitize_uns_keys
from spatialdata_io.readers._utils.table.annotations import prepare_anndata_dataframe
from spatialdata_io.readers._utils.table.h5ad import CategoricalPalettes
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.membership import TableLinkage
from spatialdata_io.readers._utils.table.owned import normalize_owned_anndata
from spatialdata_io.readers.steinbock._schemas import (
    CELL_TABLE,
    CENTROIDS,
    EMBEDDED_DIMENSIONS,
    EMBEDDED_EXTENTS,
    PANEL,
    POSITIONS_CONTEXT,
    centroid_xy,
    embedded_metadata,
    instance_identifiers,
    measured_channels,
    validate_table,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import NDArray

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers._utils.table.owned import SparseDuplicateSummary
    from spatialdata_io.readers.steinbock._rasters import Rasters


def read_table(path: ArtifactFile, rasters: Mapping[str, Rasters]) -> ad.AnnData:
    """Reconcile an eager H5AD with each selected acquisition in export order.

    Embedded declarations can refine the calibration of the supplied grids.
    Prepare the imported annotations and positions in place, deferring final
    linkage until every raster target exists.
    """
    with reading(CELL_TABLE, path):
        table = ad.read_h5ad(path)
        obs, var = validate_table(table)
        # pandas-stubs also covers non-string group keys and non-DataFrame groupers.
        groups = cast("dict[str, NDArray[np.intp]]", obs.groupby("Image", observed=True, sort=False).indices)
        maxima, regions = _reconcile_acquisitions(obs, var, groups, rasters, path)
        ids = instance_identifiers(obs, maxima)
        native = centroid_xy(obs)
        calibrated = all(item.grid.calibration is not None for item in rasters.values())

        generated = ["cell_id", "region"]
        if native is not None and len(groups) > 1:
            generated.append("spatial_pixel_frame")
            if calibrated:
                generated.append("spatial_frame")
        palettes = _prepare_names(table, obs, var, path, generated)

        if native is not None:
            _positions(table, native, groups, rasters, path, calibrated=calibrated)
        # Use one unsigned dtype that can represent labels from every selected mask.
        largest = max(maxima.values())
        dtype = next(t for t in (pa.uint16(), pa.uint32(), pa.uint64()) if largest < 1 << t.bit_width)
        obs["cell_id"] = pd.Series(ids, index=obs.index, dtype=pd.ArrowDtype(dtype))
        obs["region"] = pd.Categorical(obs["Image"].map(regions))

        palettes.validate(table)
        prepare_anndata_dataframe(obs)
        prepare_anndata_dataframe(var)
    return table


def _reconcile_acquisitions(
    obs: pd.DataFrame,
    var: pd.DataFrame,
    groups: Mapping[str, NDArray[np.intp]],
    rasters: Mapping[str, Rasters],
    path: ArtifactFile,
) -> tuple[dict[str, int], dict[str, str]]:
    """Match owners, grids and channels before deriving label limits and region names."""
    with reading(CELL_TABLE, path):
        if groups.keys() != rasters.keys():
            message = (
                f"Expected at least one observation for each selected mask and no other owners. "
                f"Found missing {sorted(rasters.keys() - groups.keys())[:5]}, unexpected "
                f"{sorted(groups.keys() - rasters.keys())[:5]}."
            )
            raise ReaderFormatError(message)

        metadata = embedded_metadata(obs, groups)
        panel = measured_channels(var)
        maxima = {}
        regions = {}
        for name, item in rasters.items():
            if name in metadata:
                item.grid.add_metadata(metadata[name], source="H5AD", path=path)
            image = item.image
            if (
                panel is not None
                and image is not None
                and image.named
                and (missing := panel.difference(image.channels))
            ):
                message = (
                    f"Expected every measured channel_name in the named OME image. "
                    f"Found {name} missing {sorted(missing)[:5]} in {image.source.file}."
                )
                raise ReaderFormatError(message)
            if item.labels is None:
                message = "A linked table requires mask targets."
                raise RuntimeError(message)
            maxima[name] = np.iinfo(item.labels.dtype).max
            regions[name] = item.grid.acquisition.key
    return maxima, regions


def _prepare_names(
    table: ad.AnnData, obs: pd.DataFrame, var: pd.DataFrame, path: ArtifactFile, generated: list[str]
) -> CategoricalPalettes:
    """Check storage destinations before renaming the owned annotations.

    Capture palettes after dropping the redundant image column. Preserve the
    imported spatial embedding separately from the computed centroids.
    """
    occupied = set(generated).intersection(obs.columns)
    with reading(CELL_TABLE, path):
        if occupied:
            message = f"Expected free generated observation columns. Found occupied obs columns {sorted(occupied)}."
            raise ReaderFormatError(message)

        columns = [name for name in obs.columns if name != "image"]
        obs_names = sanitize_column_names(
            columns,
            source="Steinbock obs",
            reserved=["Image", *CENTROIDS, *EMBEDDED_DIMENSIONS, *EMBEDDED_EXTENTS, *generated],
        )
        features = list(var.columns)
        var_names = sanitize_column_names(features, source="Steinbock var", reserved=PANEL)
        for axis, frame, original, final in (("obs", obs, columns, obs_names), ("var", var, features, var_names)):
            index = frame.index.name
            if index in final and index not in original:
                message = (
                    f"Expected distinct index and sanitized names. "
                    f"Found {axis} column {original[final.index(index)]!r} becomes index name {index!r}."
                )
                raise ReaderFormatError(message)
        if obs.index.name in generated:
            message = f"Expected a distinct index name. Found obs index {obs.index.name!r} matches a generated column."
            raise ReaderFormatError(message)

    if "image" in obs:
        del obs["image"]
    palettes = CategoricalPalettes.capture(table)
    obs.columns = obs_names
    var.columns = var_names
    sanitize_uns_keys(table, source="Steinbock uns", reserved=(POSITIONS_KEY, TableModel.ATTRS_KEY))
    if "spatial" in table.obsm:
        table.obsm["spatial_source"] = table.obsm.pop("spatial")
    return palettes


def _positions(  # noqa: PLR0913, RUF100 - Explicit source coordinates, row groups, grids and error context.
    table: ad.AnnData,
    native: NDArray[np.float64],
    groups: Mapping[str, NDArray[np.intp]],
    rasters: Mapping[str, Rasters],
    path: ArtifactFile,
    *,
    calibrated: bool,
) -> None:
    """Store centroids and their coordinate frames in the original observation order.

    Retain zero-based pixel centres in ``spatial_pixels``. For calibrated
    acquisitions, also store micrometres from the raster corner in ``spatial``.
    """
    physical = np.empty_like(native) if calibrated else None
    evidence = {}
    frames = {}
    pixels = {}

    for name, rows in groups.items():
        grid = rasters[name].grid
        xy = native[rows]
        if (xy < 0).any() or (xy[:, 0] > grid.shape[1] - 1).any() or (xy[:, 1] > grid.shape[0] - 1).any():
            message = f"Expected zero-based pixel centres within YX {grid.shape}. Found centroids outside {name!r}."
            failure = ReaderFormatError(message)
            add_source_note(failure, CELL_TABLE, path)
            raise failure
        pixels[name] = f"regionprops_{grid.acquisition.token}"
        if physical is not None and grid.calibration is not None:
            calibration = grid.calibration
            frames[name] = grid.frame
            evidence[grid.frame] = f"{calibration.source} XY {calibration.spacing} micrometer/pixel"
            # Scaling this indexed copy leaves the native pixel coordinates intact.
            with reading(POSITIONS_CONTEXT, path):
                scale_regionprops_centroids(xy, calibration.spacing, frame=grid.frame)
            physical[rows] = xy

    table.obsm["spatial_pixels"] = native
    descriptions = {
        "spatial_pixels": _describe_frames(
            table,
            pixels,
            "spatial_pixel_frame",
            units="pixel",
            position="source_regionprops_centroid_zero_based_pixel_index_centres",
        )
    }

    if physical is not None:
        table.obsm["spatial"] = physical
        descriptions["spatial"] = _describe_frames(
            table,
            frames,
            "spatial_frame",
            units="micrometer",
            position="source_regionprops_centroid_in_raster_corner_frame",
        )
        descriptions["spatial"]["calibration"] = evidence
    set_position_metadata(table, descriptions)


def _describe_frames(
    table: ad.AnnData, frames: Mapping[str, str], column: str, *, units: Literal["pixel", "micrometer"], position: str
) -> FixedFrame | RowFrames:
    """Store a fixed frame once, or map independent acquisitions to rows in export order."""
    if len(frames) == 1:
        return {"axes": ["x", "y"], "units": units, "position": position, "frame": next(iter(frames.values()))}
    table.obs[column] = pd.Categorical(table.obs["Image"].map(frames))
    return {"axes": ["x", "y"], "units": units, "position": position, "frame_key": column}


def link_table(table: ad.AnnData, path: ArtifactFile) -> ad.AnnData:
    """Canonicalize owned expression and link final identifiers to the emitted targets."""
    duplicates: list[SparseDuplicateSummary] = []
    with reading(CELL_TABLE, path):
        normalize_owned_anndata(
            table,
            duplicate_sums=duplicates,
            expression_layers=("counts",) if "counts" in table.layers else (),
        )

        result = parse_linked_table(
            table,
            TableLinkage(tuple(table.obs["region"].unique()), "region", "cell_id"),
        )
    if duplicates:
        warn_user(f"steinbock {path.name}: " + "; ".join(map(str, duplicates)))
    return result
