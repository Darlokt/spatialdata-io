"""Build linked Visium HD bins from a native slide or a reduced deposit.

Matrix order determines instance identifiers. Native reads reuse positions
from slide calibration. For deposits, the finest selected grid supplies
the common registration and each additional grid independently checks it.
When that grid has too few independent sites, automatic selection falls
back to the stored pixel positions. An explicit source-points request
bypasses physical registration. Both paths reuse the reference shape,
which can require a scan of the grid indices if Parquet statistics are
missing. Each remaining grid is read and aligned in turn.

The bin table takes ownership of the aligned positions and feature
annotations after any nucleus aggregation. Physical targets use nominal
centres in global micrometres. Source points use measured full-resolution
XY pixels. Both use one-based uint32 IDs in matrix order. Tables and
square geometries are eager, while label pixels remain lazy.

References
----------
- `10x Genomics, Space Ranger spatial outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
- `Space Ranger bin position calculation
  <https://github.com/10XGenomics/spaceranger/blob/0bc95c49e1c4db6247a97ed57998f7fe3719e2fa/lib/rust/spatial/src/stages/bin_count_matrix.rs#L99-L124>`_
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from spatialdata.models import PointsModel
from spatialdata.transformations import Identity

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers.visium_hd._counts import read_counts, validate_population
from spatialdata_io.readers.visium_hd._geometry import bin_squares
from spatialdata_io.readers.visium_hd._labels import make_bin_labels
from spatialdata_io.readers.visium_hd._positions import PositionSelection, read_grid_shape, read_positions
from spatialdata_io.readers.visium_hd._schemas import bin_instance_ids
from spatialdata_io.readers.visium_hd._tables import link_table
from spatialdata_io.readers.visium_hd._transforms import SPOT_PITCH_UM, bin_centers

if TYPE_CHECKING:
    from collections.abc import Iterator

    import dask.dataframe as dd
    import geopandas as gpd
    from anndata import AnnData
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers.visium_hd._counts import Counts
    from spatialdata_io.readers.visium_hd._layout import BinLayout, DepositedBins, VisiumHDLayout
    from spatialdata_io.readers.visium_hd._transforms import SlideFrame


@dataclass(frozen=True, slots=True)
class AlignedBin:
    """One selected matrix with verified positions in barcode order and the full grid shape."""

    size_um: int
    shape: tuple[int, int]
    counts: Counts
    positions: pd.DataFrame


@dataclass(slots=True)
class BinProducts:
    """One spatial target and one linked table per emitted bin size."""

    labels: dict[str, DataArray | DataTree] = field(default_factory=dict)
    shapes: dict[str, gpd.GeoDataFrame] = field(default_factory=dict)
    points: dict[str, dd.DataFrame] = field(default_factory=dict)
    tables: dict[str, AnnData] = field(default_factory=dict)


def bin_name(size_um: int) -> str:
    """Use the same resolution key for the spatial target, table region and deposited metadata."""
    return f"square_{size_um:03d}um"


def read_bin(source: BinLayout, shape: tuple[int, int], frame: SlideFrame | None, *, version: str | None) -> AlignedBin:
    """Reconcile the selected count population with every stored site on this grid."""
    counts = read_counts(source.matrix.path, role=source.matrix.role, version=version)
    with reading(SourceIdentity("visium_hd", "matrix barcodes", version), counts.path):
        selected = PositionSelection(shape, counts.obs.index, source.size_um)
    with reading(SourceIdentity("visium_hd", f"{source.size_um} micrometre positions", version), source.positions):
        positions = read_positions(source.positions, selected, frame)
    validate_population(positions, source.matrix, source.positions, version=version)
    return AlignedBin(source.size_um, shape, counts, positions)


def native_bins(
    layout: VisiumHDLayout, shape: tuple[int, int], frame: SlideFrame, native: AlignedBin | None
) -> Iterator[AlignedBin]:
    """Reuse selected native rows and align one coarser matrix at a time.

    Round the coarser grid dimensions up so a partially covered edge bin
    retains its full nominal size. A calibration-only grid yields no table.
    """
    if native is not None:
        yield native

    for source in layout.coarse:
        factor = source.size_um // SPOT_PITCH_UM
        grid = ((shape[0] + factor - 1) // factor, (shape[1] + factor - 1) // factor)
        yield read_bin(source, grid, frame, version=layout.run_metadata.spaceranger_version)


def deposited_bins(layout: DepositedBins, first: AlignedBin, frame: SlideFrame | None) -> Iterator[AlignedBin]:
    """Check that calibrated grids can share one extent, allowing partial outer bins.

    Source points use each deposited grid independently. They do not
    establish a physical extent or require registration across sizes.
    """
    yield first
    version = layout.run_metadata.spaceranger_version
    # For n bins of k sites the native count is in ((n-1)k, nk].
    # Intersect the intervals, never assume that the last bin was full.
    factor = first.size_um // SPOT_PITCH_UM
    lower = [(n - 1) * factor + 1 for n in first.shape]
    upper = [n * factor for n in first.shape]

    for source in layout.bins[1:]:
        with reading(SourceIdentity("visium_hd", "tissue positions", version), source.positions):
            grid = read_grid_shape(source.positions)
        if frame is not None:
            factor = source.size_um // SPOT_PITCH_UM
            for axis, n in enumerate(grid):
                lower[axis] = max(lower[axis], (n - 1) * factor + 1)
                upper[axis] = min(upper[axis], n * factor)
                if lower[axis] > upper[axis]:
                    message = (
                        f"Expected one common native extent across selected grids. "
                        f"Found {source.size_um} µm grid {grid}."
                    )
                    failure = ReaderFormatError(message)
                    add_source_note(failure, SourceIdentity("visium_hd", "bin extent", version), source.positions)
                    raise failure
        yield read_bin(source, grid, frame, version=version)


def bin_products(  # noqa: PLR0913 - Calibration, output and table options.
    bins: Iterator[AlignedBin],
    frame: SlideFrame | None,
    *,
    version: str | None,
    squares: bool,
    raster: RasterOptions,
    make_var_names_unique: bool,
) -> BinProducts:
    """Build each target and its linked table from one set of matrix-order coordinates.

    Squares expose their final index directly. For points and lazy labels
    retain the IDs supplied to the model so linkage needs no Dask tasks.
    """
    products = BinProducts()
    for grid in bins:
        size = grid.size_um
        name = bin_name(size)
        counts = grid.counts
        positions = grid.positions
        if "filtered_barcodes" in counts.obs:
            positions["filtered_barcodes"] = counts.obs["filtered_barcodes"].array
        ids = bin_instance_ids(len(positions))
        positions["instance_id"] = ids
        identifiers = pd.Index(ids)

        if frame is None:
            centres = positions[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=np.float64)
            products.points[name] = PointsModel.parse(
                centres,
                annotation=pd.DataFrame(index=identifiers),
                sort=False,
                transformations={"fullres_pixels": Identity()},
            )
        else:
            rows = positions["array_row"].to_numpy(dtype=np.uint32)
            cols = positions["array_col"].to_numpy(dtype=np.uint32)
            if squares:
                shapes = bin_squares(rows, cols, size, frame, identifiers)
                products.shapes[name] = shapes
                identifiers = shapes.index
            else:
                products.labels[name] = make_bin_labels(
                    frame, rows, cols, grid.shape, size, instance_ids=ids, options=raster
                )
            centres = bin_centers(frame, rows, cols, float(size))

        with reading(SourceIdentity("visium_hd", "count matrix", version), counts.path):
            products.tables[name + "_table"] = link_table(
                counts.X,
                positions,
                counts.var,
                name,
                identifiers,
                centres=centres,
                position="stored bin position" if frame is None else "nominal bin centre",
                pixel_frame=frame is None,
                make_var_names_unique=make_var_names_unique,
            )
    return products
