"""Read the spot positions and the 10x counts and link them into one sparse Visium table.

The matrix barcodes determine the observations and their order. Each must
have exactly one position row. Validate the entire grid before gathering
the matched rows. Known filtered matrices require ``in_tissue=1`` for each
barcode. Raw and custom matrices keep spots outside tissue. For example,
matrix barcodes B, A select the second and first rows of a position file
ordered A, B, C.

The table gains the grid fields as ``obs`` columns, the spot centre as
``obsm["spatial_pixels"]`` in ``x, y`` order (``pxl_col_in_fullres``,
``pxl_row_in_fullres``), the calibrated centre as ``obsm["spatial"]`` when
the original image declares a usable physical grid, and the link fields
``spot_id`` and ``region``. The table takes ``spot_id`` from the count index
and verifies it against the circle index from the gathered positions.
``uns["spatial"][<dataset_id>]`` keeps the scale-factor JSON
and the optional HDF5 chemistry description and software version. Images are
separate SpatialData elements.

Positions and counts are eager. Both readers close their sources before
returning. The position parser projects the six declared Arrow fields and
allows quoted newlines. Arrow checks every record's field count but not
strict quoting, so a malformed quote after the first record (which discovery
parses strictly) may be read as a different value.

The shared 10x readers preserve every feature type in source order.
Probe matrices carry separate probe and gene IDs. Validate the original
identifiers before repairing additional HDF5 tag names so that a tag such
as ``probe ids`` stays an annotation on a gene matrix. Repeated barcode/feature
coordinates raise for HDF5 and add for Matrix Market. Integer counts use
float32 through 2**24 and float64 through 2**53.

References
----------
- `10x Genomics, Space Ranger spatial outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
- `10x Genomics, Space Ranger feature-barcode matrices
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/space-ranger-feature-barcode-matrices>`_
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
from anndata import AnnData
from anndata.utils import make_index_unique

from spatialdata_io._positions import PositionDescriptions, set_position_metadata
from spatialdata_io.readers._utils.counts.h5 import FEATURE_ID_COLUMNS, read_10x_h5
from spatialdata_io.readers._utils.counts.mtx import read_10x_mtx
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.names import sanitize_column_names
from spatialdata_io.readers._utils.table.annotations import constant_categorical, prepare_anndata_dataframe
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
    XY_COLUMNS,
    normalize_positions,
    validate_barcodes,
    validate_features,
)

if TYPE_CHECKING:
    from geopandas import GeoDataFrame
    from numpy.typing import NDArray
    from scipy.sparse import csr_array

    from spatialdata_io.readers._utils.counts.mtx import MtxFiles
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.visium._geometry import Grid
    from spatialdata_io.readers.visium._layout import MatrixRole, SpotSource
    from spatialdata_io.readers.visium._schemas import PositionFormat


def read_positions(path: ArtifactFile, position_format: PositionFormat, *, context: ReaderErrorContext) -> pd.DataFrame:
    """Read and validate all six position fields, including rows absent from the count matrix.

    For headerless records use the original Space Ranger column order.
    Named headers allow reordered or extra fields. Keep barcodes as
    literal text and return the validated rows in file order.
    """
    columns = list(POSITION_COLUMNS)
    try:
        with open_csv_stream(path, context=context) as source:
            table = pacsv.read_csv(
                source,
                read_options=pacsv.ReadOptions(column_names=columns if position_format == "headerless" else None),
                # Quoted barcodes may span native Arrow CSV block boundaries.
                parse_options=pacsv.ParseOptions(newlines_in_values=True),
                convert_options=pacsv.ConvertOptions(
                    column_types=POSITION_SOURCE_SCHEMA,
                    include_columns=columns,
                    null_values=[],
                    strings_can_be_null=False,
                ),
            )
    except pa.ArrowKeyError as error:
        raise context.error(
            path, found=str(error), expected="required columns and consistent CSV record widths"
        ) from error
    except ReaderFormatError as error:
        if position_format == "headerless":
            error.add_note(f"Headerless positions require the six fields in this order {POSITION_COLUMNS!r}.")
        raise

    return normalize_positions(table.to_pandas(types_mapper=pd.ArrowDtype), path=path, context=context)


@dataclass(frozen=True, slots=True)
class _Counts:
    """Owned CSR and validated axes with the source paths needed after decoding.

    The matrix and its barcodes have separate files in MEX. Preserve both
    for diagnostics without making alignment or linkage interpret the format.
    """

    X: csr_array
    obs: pd.DataFrame
    var: pd.DataFrame
    path: ArtifactFile
    barcode_path: ArtifactFile


def _read_counts(matrix: H5Counts | MtxFiles, *, context: ReaderErrorContext, make_var_names_unique: bool) -> _Counts:
    """Decode counts in source order and validate the original feature and barcode axes.

    Report malformed features before barcode errors. Only HDF5 can add
    arbitrary tags, whose repaired names must preserve the scientific fields.
    Only MEX still needs NUL checks after decoding.
    """
    hdf5 = isinstance(matrix, H5Counts)
    if hdf5:
        path = barcode_path = matrix.path
        counts, obs, var = read_10x_h5(path, context=context)
        validate_features(var, path, context=context, check_nul=False)
        var.columns = sanitize_column_names(
            list(var.columns), source="visium: HDF5 feature annotations", reserved=FEATURE_ID_COLUMNS
        )
    else:
        path, barcode_path = matrix.matrix.file, matrix.barcodes.file
        counts, obs, var = read_10x_mtx(matrix, context=context)
        validate_features(var, matrix.features.file, context=context, check_nul=True)

    if make_var_names_unique:
        var.index = make_index_unique(var.index)

    validate_barcodes(obs.index, barcode_path, context=context, check_nul=not hdf5)
    return _Counts(counts, obs, var, path, barcode_path)


def align_positions(  # noqa: PLR0913 - Each population has its own diagnostic path.
    positions: pd.DataFrame,
    barcodes: pd.Index,
    *,
    role: MatrixRole,
    position_path: ArtifactFile,
    position_context: ReaderErrorContext,
    barcode_path: ArtifactFile,
    count_context: ReaderErrorContext,
) -> pd.DataFrame:
    """Gather exactly one position per validated matrix barcode in count order.

    Positions can cover more spots than the matrix. Filtered matrices must
    contain only in-tissue barcodes. Raw and custom matrices keep every
    matched row, including those outside tissue. A matching tissue mask
    alone cannot establish that the artifacts came from the same slide.
    Report a missing position against the position file and an off-tissue
    filtered barcode against the count source that selected it.
    """
    row_indexer = positions.index.get_indexer(barcodes)
    # A missing barcode gives -1, which iloc would interpret as the last row.
    missing = row_indexer < 0
    if missing.any():
        raise position_context.error(
            position_path,
            found=f"count barcodes absent from tissue positions {tuple(barcodes[missing][:5])!r}",
            expected="every count barcode exactly once in the position table",
        )

    aligned = positions.iloc[row_indexer]
    if role == "filtered":
        outside = aligned["in_tissue"] == 0
        if outside.any():
            raise count_context.error(
                barcode_path,
                found=f"filtered barcodes outside tissue {aligned.index[outside][:5].tolist()!r} in {position_path}",
                expected="in_tissue=1 for every filtered count barcode",
            )
    return aligned


def _set_positions(
    table: AnnData, pixel_centres: NDArray[np.float64], grid: Grid, *, path: ArtifactFile, context: ReaderErrorContext
) -> None:
    """Store each XY snapshot together with its units, frame and calibration.

    Always retain full-resolution pixel centres on the owned table.
    Add global micrometre coordinates only when the original image
    supplies a verified spacing. Preview scales alone relate pixel grids.
    """
    table.obsm["spatial_pixels"] = pixel_centres
    microns_per_pixel = grid.microns_per_pixel
    descriptions: PositionDescriptions = {
        "spatial_pixels": {
            "axes": ["x", "y"],
            "units": "pixel",
            "frame": pixel_frame(grid.dataset_id),
            "position": "full-resolution spot centre",
        }
    }

    if microns_per_pixel is not None:
        with np.errstate(over="ignore"):
            physical_centres = pixel_centres * microns_per_pixel
        if not np.isfinite(physical_centres).all():
            raise context.error(
                path,
                found=f"spot centre overflow at {microns_per_pixel:g} µm per pixel",
                expected="finite spot centres in micrometres",
            )

        table.obsm["spatial"] = physical_centres
        descriptions["spatial"] = {
            "axes": ["x", "y"],
            "units": "micrometer",
            "frame": "global",
            "position": "spot centre",
            "calibration": {"global": "Full-resolution TIFF OME PhysicalSizeX and PhysicalSizeY"},
        }

    set_position_metadata(table, descriptions)


def build_spots(source: SpotSource, grid: Grid, *, make_var_names_unique: bool) -> tuple[GeoDataFrame, AnnData]:
    """Return barcode-indexed circles and their linked table in matrix order.

    Align positions only after validating the count axes. Use the same
    full-resolution XY array for the circle centres and the table's
    pixel coordinates. The source barcode links each row to its circle.
    """
    version = source.version
    position_context = ReaderErrorContext("visium", "tissue positions", version)
    count_context = ReaderErrorContext("visium", "count matrix", version)

    positions = read_positions(source.positions, source.position_format, context=position_context)
    counts = _read_counts(source.counts, context=count_context, make_var_names_unique=make_var_names_unique)

    obs = counts.obs
    aligned = align_positions(
        positions,
        obs.index,
        role=source.role,
        position_path=source.positions,
        position_context=position_context,
        barcode_path=counts.barcode_path,
        count_context=count_context,
    )

    # Assign position values in gathered order without a second index alignment.
    for column in OBS_POSITION_COLUMNS:
        obs[column] = aligned[column].array
    obs[INSTANCE_KEY] = obs.index
    obs[REGION_KEY] = constant_categorical(CIRCLES, len(obs))

    pixel_centres = aligned[list(XY_COLUMNS)].to_numpy(dtype=np.float64)
    circles = make_circles(aligned.index, pixel_centres, grid)

    prepare_anndata_dataframe(obs, context=count_context)
    prepare_anndata_dataframe(counts.var, context=count_context)
    adata = AnnData(counts.X, obs=obs, var=counts.var)
    _set_positions(adata, pixel_centres, grid, path=source.positions, context=position_context)

    metadata = source.metadata
    adata.uns["spatial"] = {
        grid.dataset_id: {
            "metadata": metadata.table_metadata() if metadata else {},
            "scalefactors": grid.scales.values,  # noqa: PD011 - Vendor mapping.
        }
    }

    table = parse_linked_table(
        adata,
        TableLinkage(regions=(CIRCLES,), region_key=REGION_KEY, instance_key=INSTANCE_KEY),
        context=count_context,
        path=counts.path,
        expected_instance_ids={CIRCLES: circles.index},
    )
    return circles, table
