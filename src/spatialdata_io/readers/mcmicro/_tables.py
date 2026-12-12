"""Stream MCQuant tables into one finite sparse table linked to its label images.

MCQuant emits one CSV per measured mask. The first header fixes the
projection, including when its body is empty. Arrow decodes the remaining
CSVs by name under the same schema. Each Arrow batch yields sparse float64
expression and eager typed annotations. The 1 MiB block size applies to the
CSV source bytes. Each record must fit one block.

Only nonempty measurements contribute rows and regions. After their label
targets exist, link the aggregate table once by ``region`` and ``CellID``.
A ``CellID`` can recur across masks but must be unique within its region,
including across batch boundaries. No mask pixels are read for this check.

MCQuant's ``X_centroid``/``Y_centroid`` are scikit-image regionprops
centroids, zero-based pixel-index coordinates in which pixel ``(0, 0)`` has its
centre at ``(0, 0)``. They are kept unchanged in ``obsm["spatial_pixels"]``,
declared in frame ``<grid>_regionprops_indices``. The raster frames place the
pixel corner at the origin, so a calibrated position is
``(native + 0.5) * spacing_um`` in the image's micrometre frame
(``obsm["spatial"]``), computed only when every measured image is calibrated.

References
----------
- `MCQuant 1.6.0 writer and region properties
  <https://github.com/labsyspharm/quantification/blob/1.6.0/mcquant/SingleCellDataExtraction.py>`_
- `MCQuant 1.5.4 used by nf-core/mcmicro 2.0.0
  <https://github.com/labsyspharm/quantification/blob/1.5.4/SingleCellDataExtraction.py>`_
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
from scipy import sparse

from spatialdata_io._positions import POSITIONS_KEY, FixedFrame, PositionsMetadata, RowFrames
from spatialdata_io.readers._utils.centroids import scale_regionprops_centroids
from spatialdata_io.readers._utils.csv.header import csv_errors, csv_header
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.names import sanitize_column_names
from spatialdata_io.readers._utils.table.annotations import prepare_anndata_dataframe
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.membership import TableLinkage
from spatialdata_io.readers._utils.table.sparse import as_csr_array
from spatialdata_io.readers.mcmicro._schemas import (
    CELL_ID,
    CENTROIDS,
    MARKER_NAME,
    MARKERS_CONTEXT,
    QUANTIFICATION_CONTEXT,
    REGION_KEY,
    QuantificationColumns,
    quantification_columns,
    validate_measurements,
    validate_position_columns,
)

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.mcmicro._rasters import ImageGrid
    from spatialdata_io.readers.mcmicro._schemas import MarkerPanel

# A native batch can span the current block and the preceding partial record.
# At two source bytes per required marker, its float64 value payload is at most
# eight times this block target; parser allocations, dense copies and CSR are
# extra. Records fitting one block are supported regardless of alignment.
_BATCH_BYTES = 1024 * 1024
_NATIVE_FRAME_SUFFIX = "_regionprops_indices"
_NATIVE_POSITION = "source_regionprops_centroid_zero_based_pixel_index_centres"
_PHYSICAL_POSITION = "source_regionprops_centroid_in_raster_corner_frame"
_TABLE_CONTEXT = ReaderErrorContext("mcmicro", "cell table")
# Columns whose names the reader relies on or generates; source columns that
# equal one ignoring case are renamed rather than these.
_READER_OBS_COLUMNS = (REGION_KEY, CELL_ID, "spatial_frame", "spatial_pixel_frame")


@dataclass(frozen=True, slots=True)
class Quantification:
    """One CSV with the key, capacity and grid of its inspected instance mask."""

    path: ArtifactFile
    key: str
    grid: ImageGrid
    dtype: np.dtype[np.integer]


@dataclass(frozen=True, slots=True)
class Measurements:
    """Marker means and cell annotations from one MCQuant region.

    The CSR blocks and annotation table share the CSV row order. Every
    region uses the column roles established by the first region.
    """

    source: Quantification
    columns: QuantificationColumns
    blocks: list[sparse.csr_array]
    annotations: pa.Table


def _read_measurements(
    source: Quantification, features: tuple[str, ...], columns: QuantificationColumns | None, options: str
) -> Measurements:
    """Read one MCQuant region in batches, preserving source row order.

    The first header determines which fields represent panel intensities.
    Later files may reorder those fields but must expose the same names.
    Convert each dense batch to CSR in panel order and retain only the
    annotations for concatenation across regions.
    """
    path = source.path
    blocks: list[sparse.csr_array] = []
    annotations: list[pa.RecordBatch] = []

    with (
        open_csv_stream(path, context=QUANTIFICATION_CONTEXT, compressed=False) as handle,
        csv_errors(context=QUANTIFICATION_CONTEXT, path=path),
    ):
        header = csv_header(path, context=QUANTIFICATION_CONTEXT, source=handle)
        if columns is None:
            columns = quantification_columns(header, features, path, options)
        elif set(header) != set(columns.types.names):
            raise ReaderFormatError(
                context=QUANTIFICATION_CONTEXT,
                path=path,
                found=f"columns {header!r}",
                expected=f"the shared MCQuant schema {columns.types.names!r}",
            )

        annotation_names = [CELL_ID, *columns.morphology, *columns.text]
        handle.seek(0)
        with pacsv.open_csv(
            handle,
            read_options=pacsv.ReadOptions(block_size=_BATCH_BYTES, use_threads=False),
            parse_options=pacsv.ParseOptions(newlines_in_values=True),
            convert_options=pacsv.ConvertOptions(
                column_types=columns.types,
                include_columns=columns.types.names,
                null_values=[""],
                strings_can_be_null=False,
            ),
        ) as reader:
            for batch in reader:
                validate_measurements(batch, columns, source.dtype, path, source.grid.shape)

                dense = np.asarray(batch.select(columns.features).to_tensor(row_major=True))
                # Projection fixes shape and dtype, so a failed CSR conversion means a nonfinite intensity.
                try:
                    blocks.append(as_csr_array(dense))
                except ValueError as error:
                    raise ReaderFormatError(
                        context=QUANTIFICATION_CONTEXT,
                        path=path,
                        found="nonfinite marker intensities",
                        expected="finite float64 marker intensities",
                    ) from error

                annotations.append(batch.select(annotation_names))

    schema = pa.schema([columns.types.field(name) for name in annotation_names])
    return Measurements(source, columns, blocks, pa.Table.from_batches(annotations, schema=schema))


def _observations(
    measurements: list[Measurements], regions: list[str]
) -> tuple[pd.DataFrame, np.ndarray[tuple[int, int], np.dtype[np.float64]]]:
    """Associate rows with their mask keys and move XY centroids into a float64 array."""
    sizes = [measurement.annotations.num_rows for measurement in measurements]
    obs = pa.concat_tables([measurement.annotations for measurement in measurements]).to_pandas(
        types_mapper=pd.ArrowDtype
    )
    obs.index = pd.RangeIndex(len(obs)).astype(pd.ArrowDtype(pa.string()))
    spatial = np.column_stack([obs.pop(name).to_numpy(dtype=np.float64, copy=False) for name in CENTROIDS])
    obs.insert(
        0,
        REGION_KEY,
        pd.Categorical.from_codes(np.repeat(np.arange(len(regions)), sizes), categories=pd.Index(regions)),
    )
    return obs, spatial


def read_measurements(sources: list[Quantification], panel: MarkerPanel, options: str = "") -> list[Measurements]:
    """Read selected regions under the first CSV's schema, including an empty first CSV.

    Retain only regions with measured instances in source order. Reject an
    entirely empty measurement set before constructing the linked table.
    """
    columns = None
    measurements = []
    for source in sources:
        region = _read_measurements(source, panel.features, columns, options)
        columns = region.columns
        if region.annotations.num_rows:
            measurements.append(region)

    if not measurements:
        raise ReaderFormatError(
            context=QUANTIFICATION_CONTEXT,
            path=sources[0].path,
            found="no quantified cells",
            expected="at least one MCQuant row",
        )
    return measurements


def build_table(measurements: list[Measurements], panel: MarkerPanel) -> ad.AnnData:
    """Finalize coordinates, annotations and linkage after target construction."""
    columns = measurements[0].columns
    validate_position_columns(
        columns, multiple=len({m.source.grid.name for m in measurements}) > 1, path=measurements[0].source.path
    )
    regions = [m.source.key for m in measurements]

    obs, spatial = _observations(measurements, regions)
    obs.columns = sanitize_column_names(
        list(obs.columns), source="mcmicro: the quantification CSV header", reserved=_READER_OBS_COLUMNS
    )
    var = panel.var.set_axis(
        sanitize_column_names(
            list(panel.var.columns), source="mcmicro: the markers.csv header", reserved=(MARKER_NAME,)
        ),
        axis="columns",
    )

    expression = sparse.vstack([block for measurement in measurements for block in measurement.blocks], format="csr")
    embeddings, declaration = _positions(obs, spatial, measurements)
    table = ad.AnnData(
        X=expression,
        obs=prepare_anndata_dataframe(obs, context=_TABLE_CONTEXT, allow_float_nulls=True),
        var=prepare_anndata_dataframe(var, context=MARKERS_CONTEXT),
        uns={POSITIONS_KEY: declaration},
    )
    table.obsm.update(embeddings)
    return parse_linked_table(table, TableLinkage(tuple(regions), REGION_KEY, CELL_ID), context=_TABLE_CONTEXT)


def _physical_positions(
    native: np.ndarray[tuple[int, int], np.dtype[np.float64]], measurements: list[Measurements]
) -> np.ndarray[tuple[int, int], np.dtype[np.float64]] | None:
    """Scale contiguous measurement groups into their respective micrometre frames.

    Keep native XY indices intact. A partially calibrated table cannot
    represent every row in physical units, so omit the entire embedding.
    """
    calibrated = [(m, spacing) for m in measurements if (spacing := m.source.grid.spacing_um) is not None]
    if len(calibrated) != len(measurements):
        return None

    physical = native.copy()
    offset = 0
    for measurement, spacing in calibrated:
        stop = offset + measurement.annotations.num_rows
        scale_regionprops_centroids(
            physical[offset:stop],
            spacing,
            frame=measurement.source.grid.frame,
            context=QUANTIFICATION_CONTEXT,
            path=measurement.source.path,
        )
        offset = stop
    return physical


def _positions(
    obs: pd.DataFrame,
    native: np.ndarray[tuple[int, int], np.dtype[np.float64]],
    measurements: list[Measurements],
) -> tuple[dict[str, np.ndarray], PositionsMetadata]:
    """Return XY embeddings and record their frames on the owned observations.

    Preserve native regionprops indices for every row. Independent cores
    need per-row frame names. Add micrometre coordinates only when every
    contributing grid is calibrated.
    """
    embeddings = {"spatial_pixels": native}
    grids = [m.source.grid for m in measurements]
    names = pd.Index(list(dict.fromkeys(grid.name for grid in grids)))
    descriptions: dict[str, FixedFrame | RowFrames] = {}

    codes = None
    if len(names) > 1:
        codes = np.repeat(
            names.get_indexer(pd.Index([grid.name for grid in grids])), [m.annotations.num_rows for m in measurements]
        )

    if codes is None:
        descriptions["spatial_pixels"] = {
            "axes": ["x", "y"],
            "units": "pixel",
            "frame": f"{names[0]}{_NATIVE_FRAME_SUFFIX}",
            "position": _NATIVE_POSITION,
        }
    else:
        native_frames = pd.Index([f"{name}{_NATIVE_FRAME_SUFFIX}" for name in names])
        obs["spatial_pixel_frame"] = pd.Categorical.from_codes(codes, categories=native_frames)
        descriptions["spatial_pixels"] = {
            "axes": ["x", "y"],
            "units": "pixel",
            "frame_key": "spatial_pixel_frame",
            "position": _NATIVE_POSITION,
        }

    physical = _physical_positions(native, measurements)
    if physical is not None:
        embeddings["spatial"] = physical

        # Calibrated grids use their micrometre frame, never a pixel frame.
        evidence = {grid.frame: grid.calibration for grid in grids}
        if codes is None:
            descriptions["spatial"] = {
                "axes": ["x", "y"],
                "units": "micrometer",
                "frame": grids[0].frame,
                "position": _PHYSICAL_POSITION,
                "calibration": evidence,
            }
        else:
            frames = pd.Index(list(dict.fromkeys(grid.frame for grid in grids)))
            obs["spatial_frame"] = pd.Categorical.from_codes(codes, categories=frames)
            descriptions["spatial"] = {
                "axes": ["x", "y"],
                "units": "micrometer",
                "frame_key": "spatial_frame",
                "position": _PHYSICAL_POSITION,
                "calibration": evidence,
            }

    declaration: PositionsMetadata = {"schema_version": 1, "coordinates": descriptions}
    return embeddings, declaration
