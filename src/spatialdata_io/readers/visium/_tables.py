"""Read the spot positions and the 10x counts and link them into one sparse Visium table.

The matrix barcodes determine the observations and their order. Each must
have exactly one position row. Unmatched position rows are dropped. Known
filtered matrices require ``in_tissue=1`` for each barcode. Raw matrices keep
spots outside tissue. For example, matrix barcodes B, A select the second
and first rows of a position file ordered A, B, C.

The table gains the grid fields as ``obs`` columns, the spot centre as
``obsm["spatial_pixels"]`` in ``x, y`` order (``pxl_col_in_fullres``,
``pxl_row_in_fullres``), the calibrated centre as ``obsm["spatial"]`` when
the original image declares a usable physical grid, the barcode again as the instance key ``spot_id``,
and ``region``. ``uns["spatial"][<dataset_id>]`` keeps the scale-factor JSON
and the optional HDF5 chemistry description and software version. Images are
separate SpatialData elements.

Positions are parsed with their declared Arrow types, projected to the six fields, with
quoted newlines allowed. Arrow checks every record's field count but not
strict quoting, so a malformed quote after the first record (which discovery
parses strictly) may be read as a different value.

The shared 10x readers preserve every feature type in source order.
Additional HDF5 tags use the shared column naming rules. Probe matrices
carry separate probe and gene IDs. Repeated
barcode/feature coordinates raise for HDF5 and add for Matrix Market. Integer
counts use float32 through 2**24 and float64 through 2**53.

References
----------
- `10x Genomics, Space Ranger spatial outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
- `10x Genomics, Space Ranger feature-barcode matrices
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/space-ranger-feature-barcode-matrices>`_
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
from anndata import AnnData
from anndata.utils import make_index_unique

from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.readers._utils.counts.h5 import read_10x_h5
from spatialdata_io.readers._utils.counts.mtx import read_10x_mtx
from spatialdata_io.readers._utils.csv.header import csv_errors
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError, add_reader_context
from spatialdata_io.readers._utils.names import sanitize_column_names
from spatialdata_io.readers._utils.table.annotations import prepare_anndata_dataframe
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.membership import TableLinkage
from spatialdata_io.readers.visium._geometry import CIRCLES, make_circles, pixel_frame
from spatialdata_io.readers.visium._layout import H5Counts
from spatialdata_io.readers.visium._schemas import (
    INSTANCE_KEY,
    OBS_POSITION_COLUMNS,
    POSITION_COLUMNS,
    POSITION_SOURCE_SCHEMA,
    REGION_KEY,
    SPOT_ID_DTYPE,
    XY_COLUMNS,
    normalize_positions,
    validate_axis,
)

if TYPE_CHECKING:
    from geopandas import GeoDataFrame
    from numpy.typing import NDArray

    from spatialdata_io._positions import PositionsMetadata
    from spatialdata_io.readers.visium._geometry import Grid
    from spatialdata_io.readers.visium._layout import SpotSource


def read_positions(layout: SpotSource) -> pd.DataFrame:
    """Read and validate all six position fields, including rows absent from the count matrix.

    For headerless records use the original Space Ranger column order.
    Named headers allow reordered or extra fields. Keep barcodes as
    literal text and return the validated rows in file order.
    """
    context = ReaderErrorContext("visium", "tissue positions", layout.version)

    try:
        with layout.positions.open("rb") as source, csv_errors(context=context, path=layout.positions):
            table = pacsv.read_csv(
                source,
                read_options=pacsv.ReadOptions(
                    column_names=list(POSITION_COLUMNS) if layout.position_format == "headerless" else None,
                ),
                # Quoted barcodes may span native Arrow CSV block boundaries.
                parse_options=pacsv.ParseOptions(newlines_in_values=True),
                convert_options=pacsv.ConvertOptions(
                    column_types=POSITION_SOURCE_SCHEMA,
                    include_columns=list(POSITION_COLUMNS),
                    null_values=[],
                    strings_can_be_null=False,
                ),
            )
    except pa.ArrowKeyError as error:
        raise ReaderFormatError(
            context=context,
            path=layout.positions,
            found=str(error),
            expected="required columns and consistent CSV record widths",
        ) from error
    except ReaderFormatError as error:
        if layout.position_format == "headerless":
            error.add_note(f"Headerless positions require the six fields in this order {POSITION_COLUMNS!r}.")
        raise
    except OSError as error:
        add_reader_context(error, context=context, path=layout.positions)
        raise

    return normalize_positions(table.to_pandas(types_mapper=pd.ArrowDtype), path=layout.positions, context=context)


def align_positions(positions: pd.DataFrame, barcodes: pd.Index, *, source: SpotSource) -> pd.DataFrame:
    """Gather exactly one position per matrix row and enforce the source's population.

    Positions can cover more spots than the matrix. Filtered matrices must
    contain only in-tissue barcodes. Raw and custom matrices keep every
    matched row, including those outside tissue.
    """
    context = ReaderErrorContext("visium", "count matrix", source.version)
    counts = source.counts
    path = counts.path if isinstance(counts, H5Counts) else counts.barcodes.file
    validate_axis(barcodes, "barcodes", path=path, context=context)
    if not barcodes.is_unique:
        duplicates = tuple(barcodes[barcodes.duplicated()].unique()[:5])
        raise ReaderFormatError(
            context=context,
            found=f"duplicate observation barcodes {duplicates!r}",
            expected="unique count-matrix barcodes",
            path=path,
        )

    row_indexer = positions.index.get_indexer(barcodes)
    # A missing barcode gives -1, which iloc would interpret as the last row.
    missing = row_indexer < 0
    if missing.any():
        raise ReaderFormatError(
            context=ReaderErrorContext("visium", "tissue positions", source.version),
            found=f"count barcodes absent from tissue positions {tuple(barcodes[missing][:5])!r}",
            expected="every count barcode exactly once in the position table",
            path=source.positions,
        )

    aligned = positions.iloc[row_indexer]
    if source.role == "filtered":
        outside = aligned["in_tissue"] == 0
        if outside.any():
            raise ReaderFormatError(
                context=context,
                path=path,
                found=f"filtered barcodes outside tissue {aligned.index[outside][:5].tolist()!r} in {source.positions}",
                expected="in_tissue=1 for every filtered count barcode",
            )
    return aligned


def _set_positions(table: AnnData, pixel_centres: NDArray[np.float64], grid: Grid, source: SpotSource) -> None:
    """Store each XY snapshot together with its units, frame and calibration.

    Always retain full-resolution pixel centres on the owned table.
    Add global micrometre coordinates only when the original image
    supplies a verified spacing. Preview scales alone relate pixel grids.
    """
    table.obsm["spatial_pixels"] = pixel_centres
    microns_per_pixel = grid.microns_per_pixel
    description: PositionsMetadata = {
        "schema_version": 1,
        "coordinates": {
            "spatial_pixels": {
                "axes": ["x", "y"],
                "units": "pixel",
                "frame": pixel_frame(grid.dataset_id),
                "position": "full-resolution spot centre",
            }
        },
    }

    if microns_per_pixel is not None:
        with np.errstate(over="ignore"):
            physical_centres = pixel_centres * microns_per_pixel
        if not np.isfinite(physical_centres).all():
            raise ReaderFormatError(
                context=ReaderErrorContext("visium", "tissue positions", source.version),
                path=source.positions,
                found=f"spot centre overflow at {microns_per_pixel:g} µm per pixel",
                expected="finite spot centres in micrometres",
            )

        table.obsm["spatial"] = physical_centres
        description["coordinates"]["spatial"] = {
            "axes": ["x", "y"],
            "units": "micrometer",
            "frame": "global",
            "position": "spot centre",
            "calibration": {"global": "Full-resolution TIFF OME PhysicalSizeX and PhysicalSizeY"},
        }

    table.uns[POSITIONS_KEY] = description


def build_spots(source: SpotSource, grid: Grid, *, make_var_names_unique: bool) -> tuple[GeoDataFrame, AnnData]:
    """Return barcode-indexed circles and their linked table in matrix order.

    Align positions only after validating the count axes. Use the same
    full-resolution XY array for the circle centres and the table's
    pixel coordinates. The source barcode links each row to its circle.
    """
    positions = read_positions(source)
    context = ReaderErrorContext("visium", "count matrix", source.version)
    matrix = source.counts
    metadata: dict[str, str] = {}
    if isinstance(matrix, H5Counts):
        path = feature_path = matrix.path
        counts, obs, var = read_10x_h5(path, context=context)
        # HDF5 feature tags share the column namespace with gene and probe IDs.
        var.columns = sanitize_column_names(list(var.columns), source="visium: HDF5 feature annotations")
        metadata = matrix.metadata.table_metadata()
    else:
        path, feature_path = matrix.matrix.file, matrix.features.file
        counts, obs, var = read_10x_mtx(matrix, context=context)

    validate_axis(var.index, "feature names", path=feature_path, context=context)
    for field in ("gene_ids", "probe_ids", "feature_types"):
        if field in var:
            validate_axis(pd.Index(var[field]), field, path=feature_path, context=context)
    if make_var_names_unique:
        var.index = make_index_unique(var.index)

    aligned = align_positions(positions, obs.index, source=source)
    for column in OBS_POSITION_COLUMNS:
        obs[column] = aligned[column].array
    obs[INSTANCE_KEY] = pd.Series(obs.index, dtype=SPOT_ID_DTYPE).array
    obs[REGION_KEY] = pd.Categorical(np.repeat(CIRCLES, len(obs)), categories=[CIRCLES])

    pixel_centres = aligned[list(XY_COLUMNS)].to_numpy(dtype=np.float64)
    circles = make_circles(aligned.index, pixel_centres, grid)

    prepare_anndata_dataframe(obs, context=context)
    prepare_anndata_dataframe(var, context=context)
    adata = AnnData(counts, obs=obs, var=var)
    _set_positions(adata, pixel_centres, grid, source)
    adata.uns["spatial"] = {
        grid.dataset_id: {"metadata": metadata, "scalefactors": grid.scales.values}  # noqa: PD011 - Vendor mapping.
    }

    table = parse_linked_table(
        adata,
        TableLinkage(regions=(CIRCLES,), region_key=REGION_KEY, instance_key=INSTANCE_KEY),
        context=context,
        path=path,
        expected_instance_ids={CIRCLES: circles.index},
    )
    return circles, table
