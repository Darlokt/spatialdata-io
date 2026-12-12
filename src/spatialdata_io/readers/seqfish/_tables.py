"""Read one ROI's count matrix and cell coordinates into an exact sparse AnnData table.

``<ROI>_CellxGene.csv`` holds one row per cell: the cell ID, then one count
per feature. ``<ROI>_CellCoordinates.csv`` holds the same cells, possibly in
another row order, with their area and centroid (see :mod:`._schemas`)::

    ,GeneB,GeneA                    label,area,center_x,center_y
    9,3,0                           2,12.57,4.5,1.25
    2,0,5                           9,3.14,1.5,0.5

The table keeps the count-row order and the feature-header order. Cell metadata
is aligned by exact ID, so both files must contain the same unique IDs. Arrow
reads the counts as typed record batches of about 1 MiB of text, each stored
as canonical CSR; the dense expression matrix is never allocated. ``area``
(µm²) becomes an observation column, ``(center_x, center_y)`` (µm) becomes
``obsm["spatial"]``, and the cell ID becomes ``obs["instance_id"]``.
Observation names are positional strings starting at ``"0"``.

Transcript-only reads use the feature header. If the event CSV has a
``cell`` column, the original CellxGene IDs are also needed to check
assignments. Neither projection allocates expression.

References
----------
Example export, https://exampledata.scverse.org/spatialdata/raw_data/seqfish-2-test-dataset.zip
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import TYPE_CHECKING, Literal

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
from scipy import sparse

from spatialdata_io._positions import POSITIONS_KEY, PositionsMetadata
from spatialdata_io.readers._utils.csv.header import csv_errors, csv_header
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.table.annotations import prepare_anndata_dataframe
from spatialdata_io.readers._utils.table.counts import count_batch_to_csr, finalize_count_arrays
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.membership import TableLinkage
from spatialdata_io.readers.seqfish._schemas import (
    CELL_TYPES,
    CELLS_CONTEXT,
    COUNTS_CONTEXT,
    count_types,
    validate_cell_columns,
    validate_cell_ids,
    validate_cell_values,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_TABLE_CONTEXT = ReaderErrorContext("seqfish", "table")
# A native batch can span the current block and the preceding partial record.
# At two source bytes per count, its uint64 value payload is at most eight
# times this block target; parser allocations, dense copies and CSR are extra.
_BATCH_BYTES = 1024 * 1024


@dataclass(frozen=True, slots=True)
class Counts:
    """Projected CellxGene columns in original order, before geometry filtering."""

    features: tuple[str, ...]
    ids: pd.Index | None = None
    expression: sparse.csr_array | None = None


def read_counts(path: ArtifactFile, projection: Literal["features", "ids", "matrix"]) -> Counts:
    """Read the feature header alone, the original ID column or the full sparse matrix.

    All three modes validate the positional ID header and preserve feature
    order. Row reads additionally require unique positive IDs. Only the
    matrix mode parses expression, converting complete rows to sparse
    storage as each batch arrives.
    """
    ids: list[pa.Array] = []
    blocks: list[sparse.csr_array] = []
    with open_csv_stream(path, context=COUNTS_CONTEXT, compressed=False) as stream:
        raw = stream.readline(_BATCH_BYTES + 1)
        if len(raw) > _BATCH_BYTES:
            raise ReaderFormatError(
                context=COUNTS_CONTEXT,
                path=path,
                found="oversized count header",
                expected=f"at most {_BATCH_BYTES} bytes including the line ending",
            )

        header = csv_header(path, context=COUNTS_CONTEXT, source=BytesIO(raw))
        types = count_types(header, path)
        features = header[1:]
        if projection == "features":
            return Counts(features)

        # Rewind so Arrow only treats a BOM at the start of the file as metadata.
        stream.seek(0)
        with (
            csv_errors(context=COUNTS_CONTEXT, path=path),
            pacsv.open_csv(
                stream,
                read_options=pacsv.ReadOptions(
                    column_names=types.names, skip_rows=1, block_size=_BATCH_BYTES, use_threads=False
                ),
                convert_options=pacsv.ConvertOptions(
                    column_types=types,
                    include_columns=types.names if projection == "matrix" else types.names[:1],
                    null_values=[],
                    strings_can_be_null=False,
                ),
            ) as reader,
        ):
            for batch in reader:
                ids.append(batch.column(0))
                if projection == "matrix":
                    # Counts are final per row. Stacking promotes all blocks if any needs float64.
                    blocks.append(
                        count_batch_to_csr(batch.select(range(1, batch.num_columns)), context=COUNTS_CONTEXT, path=path)
                    )

    if not ids:
        raise ReaderFormatError(
            context=COUNTS_CONTEXT, path=path, found="no count rows", expected="a nonempty cell population"
        )
    identifiers = validate_cell_ids(pa.chunked_array(ids), context=COUNTS_CONTEXT, path=path)
    return Counts(features, identifiers, sparse.vstack(blocks, format="csr") if blocks else None)


def read_cells(path: ArtifactFile, *, ids: pd.Index | None, align: bool) -> pd.DataFrame:
    """Check all coordinates against any count IDs. Only a table dictates row order."""
    with open_csv_stream(path, context=CELLS_CONTEXT, compressed=False) as stream:
        header = csv_header(path, context=CELLS_CONTEXT, source=stream)
        validate_cell_columns(header, path)
        stream.seek(0)
        with csv_errors(context=CELLS_CONTEXT, path=path):
            source = pacsv.read_csv(
                stream,
                read_options=pacsv.ReadOptions(column_names=list(header), skip_rows=1),
                parse_options=pacsv.ParseOptions(newlines_in_values=True),
                convert_options=pacsv.ConvertOptions(
                    column_types=CELL_TYPES, include_columns=list(CELL_TYPES), null_values=[], strings_can_be_null=False
                ),
            )

    validate_cell_values(source, path)
    index = validate_cell_ids(source["label"], context=CELLS_CONTEXT, path=path)
    cells = source.drop_columns(["label"]).to_pandas(types_mapper=pd.ArrowDtype).set_axis(index)

    if ids is not None and not index.equals(ids):
        positions = index.get_indexer(ids)
        if len(index) != len(ids) or (positions < 0).any():
            raise ReaderFormatError(
                context=CELLS_CONTEXT,
                path=path,
                found="different count and metadata IDs",
                expected="identical unique cell populations",
            )
        if align:
            return cells.iloc[positions]
    return cells


def make_table(  # noqa: PLR0913 - Separate expression, aligned annotations and final linkage.
    counts: Counts,
    cells: pd.DataFrame,
    xy: NDArray[np.float64],
    *,
    path: ArtifactFile,
    frame: str,
    keep: NDArray[np.bool_] | None,
    region: str | None,
    target: pd.Index | None,
) -> ad.AnnData:
    """Keep original observation numbers after filtering and link only the chosen target.

    The caller supplies filtered cells and XY centroids in micrometres.
    The matrix still has all rows, so apply the same mask to counts and
    original observation numbers. A shape index permits a membership
    check. A label target stays lazy.
    """
    expression = counts.expression
    if expression is None:
        message = "A table requires the matrix projection."
        raise TypeError(message)

    rows = np.arange(expression.shape[0])
    if keep is not None:
        rows = rows[keep]
        (expression,) = finalize_count_arrays((expression[keep],), context=COUNTS_CONTEXT, path=path)

    observations = pd.DataFrame(
        {"area": cells["area"].array, "instance_id": cells.index.array}, index=pd.Index(rows.astype(str))
    )
    if region is not None:
        observations.insert(1, "region", pd.Series(region, index=observations.index, dtype="category"))
    variables = pd.DataFrame(index=pd.Index(counts.features))
    positions: PositionsMetadata = {
        "schema_version": 1,
        "coordinates": {
            "spatial": {
                "axes": ["x", "y"],
                "units": "micrometer",
                "frame": frame,
                "position": "vendor cell centroid",
                "calibration": {frame: "Spatial Genomics CellCoordinates center_x/center_y in micrometres"},
            }
        },
    }

    table = ad.AnnData(
        X=expression,
        obs=prepare_anndata_dataframe(observations, context=_TABLE_CONTEXT),
        var=prepare_anndata_dataframe(variables, context=_TABLE_CONTEXT),
        uns={POSITIONS_KEY: positions},
    )
    table.obsm["spatial"] = xy

    if region is None:
        return table
    return parse_linked_table(
        table,
        TableLinkage((region,), "region", "instance_id"),
        context=_TABLE_CONTEXT,
        path=path,
        expected_instance_ids={region: target} if target is not None else None,
    )
