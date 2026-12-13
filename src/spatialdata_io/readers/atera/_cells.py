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

Zero is mask background. A cell label is its ``cell_id`` row index plus one. A
nucleus label is its own polygon-set row index plus one. Several nuclei can
have the same owning cell. Verify the transform against the manifest and
invert the XY gains to register the masks in global micrometres.

A mask alone needs the archive declarations, mask header and calibration. Shapes, expression and
molecules that share this archive require its complete packed ID axis.
Reconcile it with the matrix before filtering. A table window alone reads IDs
and physical boxes in batches without requiring image calibration. When a
gridded outline selection also needs the boxes, retain them in memory for that
read. Each lazy mask task reopens its own ZIP.

References
----------
- `10x Genomics, Cell segmentation Zarr output
  <https://www.10xgenomics.com/support/jp/software/atera-onboard-analysis/latest/analysis/output-zarr-cell>`_
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
from spatialdata.models import Labels2DModel
from spatialdata.transformations import Scale

from spatialdata_io.readers._explorer.transforms import mask_spacing
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.image.zarr import ZarrArraySource, read_zarr
from spatialdata_io.readers.atera._archive import array, open_group
from spatialdata_io.readers.atera._geometry import BoundarySource, box_overlap, read_boundaries
from spatialdata_io.readers.atera._gridded import read_gridded_cells
from spatialdata_io.readers.atera._layout import BOUNDARIES, Segmentation
from spatialdata_io.readers.atera._schemas import cell_boxes, pack_ids
from spatialdata_io.readers.atera._tables import match_cells

if TYPE_CHECKING:
    from geopandas import GeoDataFrame
    from numpy.typing import NDArray
    from xarray import DataArray, DataTree
    from zarr import Group

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.atera._counts import Counts
    from spatialdata_io.readers.atera._layout import Box, CellIndex, Element, GriddedCellSelection

_TRANSFORM_SHAPE = (4, 4)
_MASK_RANK = 2
_MAX_ORDINAL = np.iinfo(np.uint32).max
_BOX_FIELDS = 4
_BOX_BATCH = 65_536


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
    positions: NDArray[np.intp] | None = None
    mask_grid: tuple[ArtifactFile, tuple[int, ...]] | None = None
    recovered_spacing: tuple[float, float] | None = None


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


def _read_boxes(  # noqa: PLR0913 - Shared box scan for two independent windows.
    group: Group, artifact: ArtifactFile, context: ReaderErrorContext, ids: pd.Index, bbox: Box | None, *, retain: bool
) -> tuple[pd.Index | None, NDArray[np.float64] | None]:
    """Select IDs by positive-area overlap and retain the full box array only for gridded outlines."""
    if bbox is None and not retain:
        return None, None
    boxes = cell_boxes(group, len(ids), artifact=artifact, context=context)
    selected = np.zeros(len(ids), dtype=bool) if bbox is not None else None
    bounds = np.empty((len(ids), _BOX_FIELDS), dtype=np.float64) if retain else None
    for start in range(0, len(ids), _BOX_BATCH):
        stop = min(start + _BOX_BATCH, len(ids))
        batch = np.asarray(boxes[start * _BOX_FIELDS : stop * _BOX_FIELDS], dtype=np.float64).reshape(-1, _BOX_FIELDS)
        if not np.isfinite(batch).all() or (batch[:, :2] > batch[:, 2:]).any():
            raise ReaderFormatError(
                context=context,
                path=artifact,
                expected="finite ordered cell boxes",
                found=f"invalid bboxes in cell rows {start}:{stop}",
            )
        if bounds is not None:
            bounds[start:stop] = batch
        if selected is not None and bbox is not None:
            selected[start:stop] = box_overlap(batch, bbox)
    return (ids[selected] if selected is not None else None), bounds


def _mask_spacing(
    group: Group, artifact: ArtifactFile, context: ReaderErrorContext, pixel_size: float | None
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
    return mask_spacing(matrix, pixel_size=pixel_size, context=context, path=artifact)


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
    return ZarrArraySource(artifact, key, 2, node.shape, node.chunks, dtype)


def _labels(
    sources: dict[str, ZarrArraySource], *, pixel_sizes: tuple[float, float], version: str, raster: RasterOptions
) -> dict[str, DataArray | DataTree]:
    """Register lazy mask arrays to the physical XY grid and apply the requested pyramid."""
    labels: dict[str, DataArray | DataTree] = {}
    for name, source in sources.items():
        context = ReaderErrorContext("atera", name, version)
        transformation = Scale(list(pixel_sizes), axes=("x", "y"))
        data = read_zarr(source, context=context)
        labels[name] = Labels2DModel.parse(
            data,
            dims=("y", "x"),
            transformations={"global": transformation},
            scale_factors=raster.label_scale_factors(data, element=name),
            chunks=raster.label_chunks(),
        )
    return labels


def read_cells(  # noqa: PLR0913 - Independent native selections and optional primary population.
    source: CellIndex,
    elements: frozenset[Element],
    *,
    raster: RasterOptions,
    invalid_geometries: Literal["keep", "drop", "raise"] = "keep",
    counts: Counts | None = None,
    grid: GriddedCellSelection | None = None,
) -> Cells:
    """Read selected identities, boxes and outlines and register lazy masks.

    When counts participate, match the complete cell populations before
    filtering. A table window alone requires no mask calibration. Lazy
    masks retain their source path and array selection after the ZIP closes.
    """
    artifact = source.path
    shapes: dict[str, GeoDataFrame] = {}
    with open_group(artifact) as (group, version):
        context = ReaderErrorContext("atera", "cells archive", version)
        discover_all = isinstance(source, Segmentation) and source.discover_all
        boundaries = not elements.isdisjoint(BOUNDARIES)
        if discover_all and grid is None and "polygon_set_names" not in group.attrs and "polygon_sets" not in group:
            boundaries = False
        count = _number_cells(group, artifact, context)
        need_ids = boundaries or not elements.isdisjoint(("table", "transcripts"))
        ids = _read_ids(group, artifact, context, count) if need_ids else None
        positions = match_cells(counts, ids, artifact) if counts is not None and ids is not None else None

        selected = boxes = None
        if ids is not None:
            window = counts.query.bbox if counts is not None else None
            selected, boxes = _read_boxes(group, artifact, context, ids, window, retain=grid is not None)
        if not isinstance(source, Segmentation):
            return Cells({}, {}, ids, selected, positions)

        spacing = _mask_spacing(group, artifact, context, source.pixel_size)
        masks = {
            name: _mask_source(group, artifact, context, key)
            for name, key in (("cell_labels", "masks/1"), ("nucleus_labels", "masks/0"))
            if name in elements and (not discover_all or key in group)
        }
        grids = {mask.shape for mask in masks.values()}
        if len(grids) > 1:
            raise ReaderFormatError(
                context=context,
                path=artifact,
                expected="cell and nucleus masks on the same YX grid",
                found=f"mask shapes {sorted(grids)}",
            )

        if boundaries and ids is not None:
            polygons = BoundarySource.from_group(group, artifact=artifact, version=version, pixel_sizes=spacing)
            if grid is not None and boxes is not None:
                shapes["cell_boundaries"] = read_gridded_cells(
                    group, polygons, cell_ids=ids, boxes=boxes, selection=grid, policy=invalid_geometries
                )
            elif "cell_boundaries" in elements and (not discover_all or "cell" in polygons.names):
                shapes["cell_boundaries"] = read_boundaries(
                    group, polygons, kind="cell", cell_ids=ids, policy=invalid_geometries
                )
            if "nucleus_boundaries" in elements and (not discover_all or "nucleus" in polygons.names):
                shapes["nucleus_boundaries"] = read_boundaries(
                    group, polygons, kind="nucleus", cell_ids=ids, policy=invalid_geometries
                )

        if (
            counts is not None
            and (target := counts.query.target) is not None
            and target not in masks
            and target not in shapes
        ):
            raise ReaderFormatError(
                context=context, path=artifact, found=f"missing {target}", expected="the selected table target"
            )
    labels = _labels(masks, pixel_sizes=spacing, version=version, raster=raster)
    return Cells(
        labels,
        shapes,
        ids,
        selected,
        positions,
        (artifact, grids.pop()) if grids else None,
        spacing if source.pixel_size is None else None,
    )
