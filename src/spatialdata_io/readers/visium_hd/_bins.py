"""Build linked Visium HD bins from a native slide or a reduced deposit.

Matrix order determines instance identifiers. Native reads reuse positions
from slide calibration. For deposits, the finest selected grid supplies
the common registration and each additional grid independently checks it.
When that grid has too few independent sites, automatic selection falls
back to the stored pixel positions. An explicit source-points request
bypasses physical registration. Both paths reuse the reference shape,
which can require a scan of the grid indices if Parquet statistics are
missing. Each remaining grid is read and aligned in turn. Tables and
square geometries are eager, while label pixels remain lazy.

References
----------
- `Space Ranger bin position calculation
  <https://github.com/10XGenomics/spaceranger/blob/0bc95c49e1c4db6247a97ed57998f7fe3719e2fa/lib/rust/spatial/src/stages/bin_count_matrix.rs#L99-L124>`_
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from spatialdata import SpatialData
from xarray import DataArray

from spatialdata_io.readers._utils.errors import ReaderErrorContext, warn_user
from spatialdata_io.readers._utils.provenance import set_reader_provenance
from spatialdata_io.readers.visium_hd._counts import read_counts, validate_population
from spatialdata_io.readers.visium_hd._metadata import dataset_metadata, deposited_metadata
from spatialdata_io.readers.visium_hd._positions import fit_slide_frame, read_grid_shape, read_positions
from spatialdata_io.readers.visium_hd._tables import make_bin, make_source_points

if TYPE_CHECKING:
    from collections.abc import Iterator

    import dask.dataframe as dd
    import geopandas as gpd
    import pandas as pd
    from anndata import AnnData
    from xarray import DataTree

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers.visium_hd._counts import Counts
    from spatialdata_io.readers.visium_hd._layout import BinGeometry, BinLayout, DepositedBins, VisiumHDLayout
    from spatialdata_io.readers.visium_hd._transforms import SlideFrame


def _read_bin(
    source: BinLayout, grid: tuple[int, int], frame: SlideFrame | None, *, version: str | None
) -> tuple[Counts, pd.DataFrame]:
    """Reconcile the selected count population with every stored site on this grid."""
    counts = read_counts(source.matrix.path, role=source.matrix.role, version=version)
    aligned = read_positions(
        source.positions, grid, counts.obs.index, source.size_um, frame, version=version, matrix_path=counts.path
    )
    validate_population(aligned, source.matrix, source.positions, version=version)
    return counts, aligned


def aligned_bins(
    layout: VisiumHDLayout,
    shape: tuple[int, int],
    frame: SlideFrame,
    native: Counts | None,
    positions: pd.DataFrame | None,
) -> Iterator[tuple[int, tuple[int, int], Counts, pd.DataFrame]]:
    """Reuse the calibrated native rows and align one coarser matrix at a time.

    Yield bin side in micrometres, grid shape, counts and matrix-ordered
    positions. Round the coarser grid dimensions up so a partially covered
    edge bin retains its full nominal size.
    """
    if native is not None and positions is not None:
        yield 2, shape, native, positions

    version = layout.identity.spaceranger_version
    for source in layout.coarse:
        size = source.size_um
        factor = size // 2
        grid = ((shape[0] + factor - 1) // factor, (shape[1] + factor - 1) // factor)

        counts, aligned = _read_bin(source, grid, frame, version=version)
        yield size, grid, counts, aligned


def _source_points(
    layout: DepositedBins, shape: tuple[int, int], attrs: dict[str, JsonValue], *, make_var_names_unique: bool
) -> SpatialData:
    """Reuse the first grid's shape and read the rest without projecting a slide extent."""
    attrs.update(
        bin_geometry="source_points",
        registration_source="unregistered",
        coordinate_units="pixels",
        coordinate_system="fullres_pixels",
    )

    version = layout.identity.spaceranger_version
    points: dict[str, dd.DataFrame] = {}
    tables: dict[str, AnnData] = {}

    for index, source in enumerate(layout.bins):
        grid = shape if index == 0 else read_grid_shape(source.positions, version=version)
        counts, aligned = _read_bin(source, grid, None, version=version)

        name, target, table = make_source_points(
            counts, aligned, source.size_um, make_var_names_unique=make_var_names_unique, version=version
        )
        points[name] = target
        tables[name + "_table"] = table

    result = SpatialData(points=points, tables=tables)
    result.attrs["visium_hd"] = attrs
    set_reader_provenance(result.attrs, reader="visium_hd")
    return result


def bin_products(  # noqa: PLR0913 - Calibration, output and table options.
    bins: Iterator[tuple[int, tuple[int, int], Counts, pd.DataFrame]],
    frame: SlideFrame,
    *,
    version: str | None,
    bin_geometry: BinGeometry,
    raster: RasterOptions,
    make_var_names_unique: bool,
) -> tuple[dict[str, DataArray | DataTree], dict[str, gpd.GeoDataFrame], dict[str, AnnData]]:
    """Construct linked physical bins identically for native and coarse references."""
    shapes: dict[str, gpd.GeoDataFrame] = {}
    tables: dict[str, AnnData] = {}
    labels: dict[str, DataArray | DataTree] = {}

    for size, grid, counts, aligned in bins:
        name, geometry, table = make_bin(
            counts,
            aligned,
            size,
            grid,
            frame,
            squares=bin_geometry == "squares",
            raster=raster,
            make_var_names_unique=make_var_names_unique,
            version=version,
        )

        tables[name + "_table"] = table
        if isinstance(geometry, DataArray):
            labels[name] = geometry
        else:
            shapes[name] = geometry

    return labels, shapes, tables


def _deposited_rows(
    layout: DepositedBins, shape: tuple[int, int], frame: SlideFrame, counts: Counts, aligned: pd.DataFrame
) -> Iterator[tuple[int, tuple[int, int], Counts, pd.DataFrame]]:
    """Check that all selected grids can have one extent, allowing partial outer bins."""
    first = layout.bins[0]
    yield first.size_um, shape, counts, aligned

    version = layout.identity.spaceranger_version

    # For n bins of k sites the native count is in ((n-1)k, nk].
    # Intersect the intervals, never assume that the last bin was full.
    lower = [(n - 1) * (first.size_um // 2) + 1 for n in shape]
    upper = [n * (first.size_um // 2) for n in shape]

    for source in layout.bins[1:]:
        grid = read_grid_shape(source.positions, version=version)
        factor = source.size_um // 2
        for axis, n in enumerate(grid):
            lower[axis] = max(lower[axis], (n - 1) * factor + 1)
            upper[axis] = min(upper[axis], n * factor)
            if lower[axis] > upper[axis]:
                raise ReaderErrorContext("visium_hd", "bin extent", version).error(
                    source.positions,
                    found=f"{source.size_um} µm grid {grid}",
                    expected="one common native extent across selected grids",
                )

        other, rows = _read_bin(source, grid, frame, version=version)
        yield source.size_um, grid, other, rows


def read_deposited_bins(
    layout: DepositedBins, *, bin_geometry: BinGeometry, raster: RasterOptions, make_var_names_unique: bool
) -> SpatialData:
    """Use the finest selected grid as the common registration witness for a reduced deposit."""
    attrs = {**dataset_metadata(layout.identity), **deposited_metadata(layout)}
    reference = layout.bins[0]
    version = layout.identity.spaceranger_version
    size = reference.size_um
    shape = read_grid_shape(reference.positions, version=version)

    # Four points can determine a homography without testing its predictions.
    if bin_geometry == "source_points" or min(shape) == 1 or shape == (2, 2):
        if bin_geometry in ("labels", "squares"):
            raise ReaderErrorContext("visium_hd", "coarse registration", version).error(
                reference.positions, found=f"grid {shape}", expected="a two-dimensional grid with more than four sites"
            )

        result = _source_points(layout, shape, attrs, make_var_names_unique=make_var_names_unique)
        if bin_geometry == "auto":
            warn_user(
                f"visium_hd: no native 2 µm grid and too few independent sites in {shape} for registration. "
                "Returning only bin points and linked tables in fullres_pixels without global calibration."
            )
        return result

    counts = read_counts(reference.matrix.path, role=reference.matrix.role, version=version)
    frame, aligned = fit_slide_frame(reference.positions, shape, version=version, matrix=counts, size_um=size)
    if aligned is None:
        message = "Missing selected reference positions."
        raise RuntimeError(message)
    validate_population(aligned, reference.matrix, reference.positions, version=version)

    labels, shapes, tables = bin_products(
        _deposited_rows(layout, shape, frame, counts, aligned),
        frame,
        version=version,
        bin_geometry=bin_geometry,
        raster=raster,
        make_var_names_unique=make_var_names_unique,
    )

    result = SpatialData(labels=labels, shapes=shapes, tables=tables)

    attrs.update(
        bin_geometry="squares" if bin_geometry == "squares" else "labels",
        coordinate_units="micrometres",
        coordinate_system="global",
        registration_source="coarse_positions",
        registration_bin_size_um=size,
        image_affine_max_residual_um=frame.max_residual_um,
        image_affine_rms_residual_um=frame.rms_residual_um,
    )
    result.attrs["visium_hd"] = attrs
    set_reader_provenance(result.attrs, reader="visium_hd")

    warn_user(
        f"visium_hd: no native 2 µm grid (square_002um). Fitted registration from the {size} µm grid. "
        "Only bins and linked tables are returned in global micrometres. The exact native extent is unknown, "
        "so origin and orientation may differ from a full import. Use bin_geometry='source_points' for stored pixels."
    )
    return result
