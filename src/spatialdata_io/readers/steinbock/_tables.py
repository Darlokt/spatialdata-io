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

from spatialdata_io._positions import POSITIONS_KEY, FixedFrame, PositionsMetadata, RowFrames
from spatialdata_io.readers._utils.centroids import scale_regionprops_centroids
from spatialdata_io.readers._utils.errors import add_reader_context, warn_user
from spatialdata_io.readers._utils.names import sanitize_column_names, sanitize_uns_keys
from spatialdata_io.readers._utils.table.annotations import prepare_anndata_dataframe, validate_categorical_palettes
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.membership import TableLinkage
from spatialdata_io.readers._utils.table.owned import normalize_owned_anndata
from spatialdata_io.readers.steinbock._schemas import (
    CELL_TABLE_CONTEXT,
    CENTROIDS,
    EMBEDDED_DIMENSIONS,
    EMBEDDED_EXTENTS,
    PANEL,
    POSITIONS_CONTEXT,
    centroid_xy,
    embedded_metadata,
    instance_identifiers,
    measured_channels,
    table_error,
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
    try:
        table = ad.read_h5ad(path)
    except Exception as error:
        # AnnData also raises registry and missing-key errors for malformed H5AD groups.
        add_reader_context(error, context=CELL_TABLE_CONTEXT, path=path)
        raise

    obs, var = validate_table(table, path)
    # pandas-stubs also covers non-string group keys and non-DataFrame groupers.
    groups = cast("dict[str, NDArray[np.intp]]", obs.groupby("Image", observed=True, sort=False).indices)
    maxima, regions = _reconcile_acquisitions(obs, var, groups, rasters, path)
    ids = instance_identifiers(obs, maxima, path)
    native = centroid_xy(obs, path)
    calibrated = all(item.grid.calibration is not None for item in rasters.values())

    generated = ["cell_id", "region"]
    if native is not None and len(groups) > 1:
        generated.append("spatial_pixel_frame")
        if calibrated:
            generated.append("spatial_frame")
    keys = list(table.uns)
    obs_names, var_names = _prepare_names(table, obs, var, path, generated)
    palette_keys = keys, list(table.uns)

    if native is not None:
        _positions(table, native, groups, rasters, path, calibrated=calibrated)
    # Use one unsigned dtype that can represent labels from every selected mask.
    largest = max(maxima.values())
    dtype = next(t for t in (pa.uint16(), pa.uint32(), pa.uint64()) if largest < 1 << t.bit_width)
    obs["cell_id"] = pd.Series(ids, index=obs.index, dtype=pd.ArrowDtype(dtype))
    obs["region"] = pd.Categorical(obs["Image"].map(regions))

    for frame, names in ((obs, obs_names), (var, var_names)):
        validate_categorical_palettes(frame, names, palette_keys, context=CELL_TABLE_CONTEXT, path=path)
        prepare_anndata_dataframe(frame, context=CELL_TABLE_CONTEXT)
    return table


def _reconcile_acquisitions(
    obs: pd.DataFrame,
    var: pd.DataFrame,
    groups: Mapping[str, NDArray[np.intp]],
    rasters: Mapping[str, Rasters],
    path: ArtifactFile,
) -> tuple[dict[str, int], dict[str, str]]:
    """Match owners, grids and channels before deriving label limits and region names."""
    if groups.keys() != rasters.keys():
        raise table_error(
            path,
            f"missing {sorted(rasters.keys() - groups.keys())[:5]}, "
            f"unexpected {sorted(groups.keys() - rasters.keys())[:5]}",
            "at least one observation for each selected mask and no other owners",
        )

    metadata = embedded_metadata(obs, groups, path)
    panel = measured_channels(var, path)
    maxima = {}
    regions = {}
    for name, item in rasters.items():
        if name in metadata:
            item.grid.add_metadata(metadata[name], source="H5AD", path=path)
        image = item.image
        if panel is not None and image is not None and image.named and (missing := panel.difference(image.channels)):
            raise table_error(
                path,
                f"{name} missing {sorted(missing)[:5]} in {image.source.file}",
                "every measured channel_name in the named OME image",
            )
        if item.labels is None:
            message = "A linked table requires mask targets."
            raise RuntimeError(message)
        maxima[name] = np.iinfo(item.labels.dtype).max
        regions[name] = item.grid.acquisition.key
    return maxima, regions


def _prepare_names(
    table: ad.AnnData, obs: pd.DataFrame, var: pd.DataFrame, path: ArtifactFile, generated: list[str]
) -> tuple[list[str], list[str]]:
    """Check storage destinations before renaming the owned annotations.

    Keep the original retained names for palette validation. Preserve the
    imported spatial embedding separately from the computed centroids.
    """
    occupied = set(generated).intersection(obs.columns)
    if occupied:
        raise table_error(path, f"occupied obs columns {sorted(occupied)}", "free generated observation columns")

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
            raise table_error(
                path,
                f"{axis} column {original[final.index(index)]!r} becomes index name {index!r}",
                "distinct index and sanitized names",
            )
    if obs.index.name in generated:
        raise table_error(path, f"obs index {obs.index.name!r} matches a generated column", "a distinct index name")

    if "image" in obs:
        del obs["image"]
    obs.columns = obs_names
    var.columns = var_names
    sanitize_uns_keys(table, source="Steinbock uns", reserved=(POSITIONS_KEY, TableModel.ATTRS_KEY))
    if "spatial" in table.obsm:
        table.obsm["spatial_source"] = table.obsm.pop("spatial")
    return columns, features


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
            raise table_error(path, f"centroids outside {name!r}", f"zero-based pixel centres within YX {grid.shape}")
        pixels[name] = f"regionprops_{grid.acquisition.token}"
        if physical is not None and grid.calibration is not None:
            calibration = grid.calibration
            frames[name] = grid.frame
            evidence[grid.frame] = f"{calibration.source} XY {calibration.spacing} micrometer/pixel"
            # Scaling this indexed copy leaves the native pixel coordinates intact.
            scale_regionprops_centroids(xy, calibration.spacing, frame=grid.frame, path=path, context=POSITIONS_CONTEXT)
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
    declaration: PositionsMetadata = {"schema_version": 1, "coordinates": descriptions}
    table.uns[POSITIONS_KEY] = declaration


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
    normalize_owned_anndata(
        table,
        context=CELL_TABLE_CONTEXT,
        path=path,
        duplicate_sums=duplicates,
        expression_layers=("counts",) if "counts" in table.layers else (),
    )

    result = parse_linked_table(
        table,
        TableLinkage(tuple(table.obs["region"].unique()), "region", "cell_id"),
        context=CELL_TABLE_CONTEXT,
        path=path,
    )
    if duplicates:
        warn_user(f"steinbock {path.name}: " + "; ".join(map(str, duplicates)))
    return result
