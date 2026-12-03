"""Read mask grids and their independent identity index from ``cells.zarr.zip``.

Selected nodes in a store with ``N`` cells and a shared ``(Y, X)`` mask grid.

::

    cells.zarr.zip/
    ├── cell_id                     # (N, 2) uint32 prefix and suffix
    ├── bboxes                      # (4 * N,) float32 XY bounds in micrometres
    ├── masks/
    │   ├── 0                       # nucleus ordinals, (Y, X) uint32
    │   ├── 1                       # cell ordinals, (Y, X) uint32
    │   └── homogeneous_transform   # (4, 4) float32, micrometres to pixels
    ├── polygon_sets/               # named through the root polygon_set_names
    └── gridded_polygon_sets/       # optional cell outline detail selection

Zero is mask background. A cell label is its ``cell_id`` row index plus one.
A nucleus label is its own polygon-set row index plus one. Several nuclei
can have the same owning cell. Verify the transform against the manifest and
invert the XY gains to register the masks in global micrometres.

Mask-only reads inspect headers and the transform. Geometry and linked
tables also read and pack ``cell_id``. A table box query scans the physical
boxes in batches and resolves selected rows to independent cell IDs.
Mask tasks reopen the ZIP on demand.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
from spatialdata.models import Labels2DModel
from spatialdata.transformations import Scale

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.image import ZarrArraySource, read_zarr
from spatialdata_io.readers.atera._geometry import BoundarySource, box_overlap, read_boundaries
from spatialdata_io.readers.atera._gridded import read_gridded_cells
from spatialdata_io.readers.atera._schemas import array, cell_boxes, open_group, pack_ids
from spatialdata_io.readers.atera._version import store_version

if TYPE_CHECKING:
    from geopandas import GeoDataFrame
    from xarray import DataArray, DataTree
    from zarr import Group

    from spatialdata_io.readers._utils.image import RasterOptions
    from spatialdata_io.readers._utils.paths import ArtifactFile
    from spatialdata_io.readers.atera._options import GriddedCellSelection

_TRANSFORM_SHAPE = (4, 4)
_MASK_RANK = 2
_MAX_ORDINAL = np.iinfo(np.uint32).max
_BOX_FIELDS = 4
_BOX_BATCH = 65_536
# The source gain is float32 and can round to a neighbouring representation.
_TRANSFORM_RTOL = 4 * float(np.finfo(np.float32).eps)


@dataclass(frozen=True, slots=True)
class Cells:
    """Selected label and boundary elements with independent identity indexes.

    ``cell_ids`` retains archive order for linkage. ``selected_ids`` is the
    subset whose source cell boxes overlap an optional expression query.
    """

    labels: dict[str, DataArray | DataTree]
    shapes: dict[str, GeoDataFrame]
    cell_ids: pd.Index | None
    selected_ids: pd.Index | None = None


def _number_cells(group: Group, artifact: ArtifactFile, context: ReaderErrorContext) -> int:
    """Validate the segmentation archive identity and get the count of representable cell ordinals."""
    attrs = group.attrs
    name = attrs.get("name")
    if name != "CellSegmentationDataset":
        raise ReaderFormatError(
            context=context,
            path=artifact,
            expected="name='CellSegmentationDataset'",
            found=f"name={name!r}",
        )
    count = attrs.get("number_cells")
    if type(count) is not int or not 0 <= count <= _MAX_ORDINAL:
        raise ReaderFormatError(
            context=context,
            path=artifact,
            expected=f"an integer number_cells in [0, {_MAX_ORDINAL}]",
            found=f"number_cells={count!r}",
        )
    return count


def _read_ids(group: Group, artifact: ArtifactFile, context: ReaderErrorContext, count: int) -> pd.Index:
    """Pack source prefix and suffix pairs into unique cell IDs in mask ordinal order."""
    ids = array(group, "cell_id")
    if ids.shape != (count, 2) or np.dtype(ids.dtype) != np.uint32:
        raise ReaderFormatError(
            context=context,
            path=artifact,
            expected=f"a uint32 cell_id array with shape ({count}, 2)",
            found=f"cell_id with shape {ids.shape} and dtype {ids.dtype}",
        )

    decoded = pd.Index(pack_ids(np.asarray(ids[:], dtype=np.uint32)), name="cell_id")
    if not decoded.is_unique or -1 in decoded:
        raise ReaderFormatError(
            context=context,
            path=artifact,
            expected="unique packed cell IDs without the unassigned sentinel",
            found="duplicate or unassigned cell IDs",
        )
    return decoded


def _read_bbox_ids(
    group: Group,
    source_ids: pd.Index,
    bbox: tuple[float, float, float, float],
    *,
    artifact: ArtifactFile,
    context: ReaderErrorContext,
) -> pd.Index:
    """Find positive-area overlaps in batches of native XY boxes in micrometres."""
    boxes = cell_boxes(group, len(source_ids), artifact=artifact, context=context)
    selected = np.zeros(len(source_ids), dtype=bool)
    for start in range(0, len(source_ids), _BOX_BATCH):
        stop = min(start + _BOX_BATCH, len(source_ids))
        batch = np.asarray(boxes[start * _BOX_FIELDS : stop * _BOX_FIELDS], dtype=np.float64).reshape(-1, _BOX_FIELDS)
        lower_x, lower_y, upper_x, upper_y = batch.T
        if not np.isfinite(batch).all() or np.any(lower_x > upper_x) or np.any(lower_y > upper_y):
            raise ReaderFormatError(
                context=context,
                path=artifact,
                expected="finite, ordered cell bboxes",
                found=f"invalid bboxes in cell rows {start}:{stop}",
            )
        selected[start:stop] = box_overlap(batch, bbox)
    return source_ids[selected]


def _mask_spacing(
    group: Group, artifact: ArtifactFile, context: ReaderErrorContext, pixel_size: float
) -> tuple[float, float]:
    """Verify the physical-to-pixel transform against the manifest and recover XY spacing in micrometres."""
    units = group.attrs.get("spatial_units")
    if units != "microns":
        raise ReaderFormatError(
            context=context, path=artifact, expected="spatial_units='microns'", found=f"spatial_units={units!r}"
        )

    transform = array(group, "masks/homogeneous_transform")
    if transform.shape != _TRANSFORM_SHAPE or np.dtype(transform.dtype) != np.float32:
        raise ReaderFormatError(
            context=context,
            path=artifact,
            expected="a 4 x 4 float32 masks/homogeneous_transform",
            found=f"transform with shape {transform.shape} and dtype {transform.dtype}",
        )

    matrix = np.asarray(transform[:], dtype=np.float64)
    expected = np.diag([1 / pixel_size, 1 / pixel_size, 1, 1])
    if not np.isfinite(matrix).all() or not np.allclose(matrix, expected, rtol=_TRANSFORM_RTOL, atol=0):
        raise ReaderFormatError(
            context=context,
            path=artifact,
            expected=(
                f"physical-to-mask diagonal transform with zero translation and inverse XY gains "
                f"matching the manifest pixel size {pixel_size} µm"
            ),
            found=f"masks/homogeneous_transform {matrix.tolist()}",
        )
    # Invert the verified diagonal transform; xarray labels remain in YX order.
    return 1 / float(matrix[0, 0]), 1 / float(matrix[1, 1])


def _mask_source(group: Group, artifact: ArtifactFile, context: ReaderErrorContext, key: str) -> ZarrArraySource:
    """Capture the validated YX mask header for lazy reads after the ZIP closes."""
    node = array(group, key)
    dtype = np.dtype(node.dtype)
    if node.ndim != _MASK_RANK or min(node.shape) <= 0 or dtype != np.uint32:
        raise ReaderFormatError(
            context=context,
            path=artifact,
            expected=f"a nonempty YX uint32 label array at {key}",
            found=f"shape {node.shape} and dtype {dtype}",
        )
    return ZarrArraySource(artifact, "zip", key, 2, node.shape, node.chunks, dtype)


def _labels(
    sources: dict[str, ZarrArraySource], *, pixel_sizes: tuple[float, float], version: str, raster: RasterOptions
) -> dict[str, DataArray | DataTree]:
    """Register lazy mask arrays to the physical XY grid and apply the requested pyramid."""
    labels: dict[str, DataArray | DataTree] = {}
    for name, source in sources.items():
        context = ReaderErrorContext("atera", name, version)
        transformation = Scale(list(pixel_sizes), axes=("x", "y"))
        data = read_zarr(source, context=context)
        raster.validate_label_pyramid(data, element=name)
        labels[name] = Labels2DModel.parse(
            data,
            dims=("y", "x"),
            transformations={"global": transformation},
            scale_factors=raster.model_scale_factors,
            chunks=source.chunks,
        )
    return labels


def read_cells(  # noqa: PLR0913 - Product switches determine which native artifacts are accessed.
    artifact: ArtifactFile,
    *,
    pixel_size: float,
    cell_labels: bool,
    nucleus_labels: bool,
    cell_boundaries: bool,
    nucleus_boundaries: bool,
    table_target: Literal["cell_labels", "cell_boundaries"] | None,
    invalid_geometries: Literal["keep", "drop", "raise"],
    raster: RasterOptions,
    table_bbox: tuple[float, float, float, float] | None = None,
    cell_boundary_grid: GriddedCellSelection | None = None,
) -> Cells:
    """Return selected native masks, boundaries and packed cell identities."""
    mask_sources: dict[str, ZarrArraySource] = {}
    shapes: dict[str, GeoDataFrame] = {}
    boundaries_selected = cell_boundaries or nucleus_boundaries
    with open_group(artifact) as group:
        version = store_version(group, artifact)
        context = ReaderErrorContext("atera", "cells archive", version)
        count = _number_cells(group, artifact, context)

        # Masks alone only need the grid. Geometry and linkage also need the owner index.
        cell_ids = (
            _read_ids(group, artifact, context, count)
            if table_target is not None or boundaries_selected or table_bbox is not None
            else None
        )
        selected_ids = (
            _read_bbox_ids(group, cell_ids, table_bbox, artifact=artifact, context=context)
            if cell_ids is not None and table_bbox is not None
            else None
        )

        pixel_sizes = (
            _mask_spacing(group, artifact, context, pixel_size)
            if cell_labels or nucleus_labels or boundaries_selected
            else (pixel_size, pixel_size)
        )
        if cell_labels:
            mask_sources["cell_labels"] = _mask_source(group, artifact, context, "masks/1")
        if nucleus_labels:
            mask_sources["nucleus_labels"] = _mask_source(group, artifact, context, "masks/0")
        if len({source.shape for source in mask_sources.values()}) > 1:
            raise ReaderFormatError(
                context=context,
                path=artifact,
                expected="cell and nucleus masks on the same YX grid",
                found=f"mask shapes {[source.shape for source in mask_sources.values()]}",
            )

        if cell_ids is not None and boundaries_selected:
            source = BoundarySource.from_group(group, artifact=artifact, version=version, pixel_sizes=pixel_sizes)
            if cell_boundaries:
                shapes["cell_boundaries"] = (
                    read_boundaries(
                        group,
                        source,
                        kind="cell",
                        cell_ids=cell_ids,
                        policy=invalid_geometries,
                        require_complete=table_target == "cell_boundaries",
                    )
                    if cell_boundary_grid is None
                    else read_gridded_cells(
                        group, source, cell_ids=cell_ids, selection=cell_boundary_grid, policy=invalid_geometries
                    )
                )
            if nucleus_boundaries:
                shapes["nucleus_boundaries"] = read_boundaries(
                    group, source, kind="nucleus", cell_ids=cell_ids, policy=invalid_geometries
                )

    # Lazy masks retain their array headers and reopen the ZIP in pixel tasks.
    return Cells(
        _labels(mask_sources, pixel_sizes=pixel_sizes, version=version, raster=raster), shapes, cell_ids, selected_ids
    )
