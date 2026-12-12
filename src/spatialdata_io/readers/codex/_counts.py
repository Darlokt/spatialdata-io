"""Read one CODEX regional cell table (CSV or FCS 3.1) with optional sparse expression.

The processor writes one table per region, as CSV or as FCS 3.1 list-mode
events, with compensated and uncompensated variants (``reg001_compensated.csv``,
``reg001_uncompensated.fcs``, ...). Both containers carry the same named fields,
described in :mod:`spatialdata_io.readers.codex._schemas`.

CSV
    Arrow reads uint64 cell IDs, float64 XY and intensities, and literal
    region/annotation strings in batches with a 1 MiB source target. Each batch
    is checked for finite intensities and converted to CSR before reading the
    next batch. Each record must fit in one source block for reliable parsing.
FCS
    The readfcs decoder loads all events eagerly. ``$PnN`` keywords name
    the fields and optional ``$PnS`` keywords label expression markers.

Full and geometry-only reads share the same identity and position validation.
A circles-only CSV read projects just cell ID, region and XY. FCS decoding
still materializes every event field. Only a table request retains extra
annotations and constructs expression.

References
----------
- https://help.codex.bio/codex/processor/technical-notes/fcs-format
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import readfcs
from scipy import sparse

from spatialdata_io.readers._utils.csv.header import csv_errors, csv_header
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import add_reader_context
from spatialdata_io.readers._utils.names import sanitize_column_names
from spatialdata_io.readers._utils.table.sparse import as_csr_array
from spatialdata_io.readers.codex._schemas import (
    CELL_TABLE_CONTEXT,
    REQUIRED_COLUMNS,
    STRING_DTYPE,
    cell_columns,
    csv_column_names,
    csv_types,
    expression_dtype,
    fcs_cell_ids,
    fcs_columns,
    region_name,
    schema_error,
    validate_csv_annotations,
    validate_fcs_metadata,
    validate_observations,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import BinaryIO

    import numpy.typing as npt

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.codex._layout import CellTableSource

# A native batch may join the previous partial record to one source block.
# Required float64 values have at least one digit plus a separator: their
# payload is at most eight times this source target, before the dense tensor
# copy, sparse output, Arrow alignment and parser/annotation allocations.
_CSV_BLOCK_BYTES = 1024 * 1024


@dataclass(frozen=True, slots=True)
class Expression:
    """Canonical CSR and matching feature annotations."""

    X: sparse.csr_array
    var: pd.DataFrame


@dataclass(frozen=True, slots=True)
class Cells:
    """Aligned annotations, literal source region and native positions."""

    obs: pd.DataFrame
    expression: Expression | None
    cell_ids: npt.NDArray[np.uint64]
    coordinates: npt.NDArray[np.number]
    region: str


def _csr_expression(values: npt.NDArray[np.number], path: ArtifactFile) -> sparse.csr_array:
    """Convert a typed 2D buffer and report nonfinite intensities with the source context."""
    try:
        # NaN and infinity are retained by the dense-to-CSR conversion and
        # shared construction checks their finiteness on the stored values.
        return as_csr_array(values)
    except ValueError as error:
        raise schema_error(
            path, found="nonfinite cycle intensities", expected="finite real cycle intensities"
        ) from error


def _csv_expression(batch: pa.RecordBatch, features: list[str], path: ArtifactFile) -> sparse.csr_array:
    """Convert one bounded float64 expression batch directly to canonical CSR."""
    values = np.asarray(batch.select(features).to_tensor(row_major=True))
    return _csr_expression(values, path)


def _read_csv(path: ArtifactFile, *, full: bool, native: bool) -> tuple[pd.DataFrame, Expression | None]:
    """Read typed CSV batches, retaining expression sparsely and annotations in Arrow."""
    columns, labels = csv_column_names(list(csv_header(path, context=CELL_TABLE_CONTEXT)), path)
    features, metadata = cell_columns(columns, path, native=native or labels is not None)
    if not full:
        metadata = ["cell_id", "region", "x", "y"]
    types = csv_types(columns, features)

    blocks: list[sparse.csr_array] = []
    annotations: list[pa.RecordBatch] = []
    with (
        open_csv_stream(path, context=CELL_TABLE_CONTEXT, compressed=False) as source,
        csv_errors(context=CELL_TABLE_CONTEXT, path=path),
        pacsv.open_csv(
            source,
            read_options=pacsv.ReadOptions(
                column_names=columns, skip_rows=1, block_size=_CSV_BLOCK_BYTES, use_threads=False
            ),
            parse_options=pacsv.ParseOptions(newlines_in_values=True),
            convert_options=pacsv.ConvertOptions(
                column_types=types,
                include_columns=columns if full else metadata,
                null_values=[],
                strings_can_be_null=False,
            ),
        ) as reader,
    ):
        for batch in reader:
            if full:
                blocks.append(_csv_expression(batch, features, path))
            annotations.append(batch.select(metadata))
    if not annotations:
        raise schema_error(path, found="no cells", expected="a nonempty cell population")

    fields = pa.Table.from_batches(annotations)
    validate_csv_annotations(fields, path)
    obs = fields.to_pandas(types_mapper=pd.ArrowDtype)
    if not full:
        return obs, None

    expression = blocks[0] if len(blocks) == 1 else sparse.vstack(blocks, format="csr")
    var = pd.DataFrame(index=pd.Index(features, dtype=STRING_DTYPE))
    if labels is not None:
        var["marker"] = pd.Series(labels, index=columns, dtype=STRING_DTYPE).reindex(features)
    return obs, Expression(expression, var)


def _read_fcs(path: ArtifactFile, *, full: bool) -> tuple[pd.DataFrame, Expression | None]:
    """Read FCS events and distinguish parameter IDs from marker labels."""
    # ReadFCS forwards file-like inputs to FlowIO despite its path-only annotation.
    # Own the handle so even unexpected low-level parser failures close it.
    read_fcs = cast("Callable[[BinaryIO], readfcs.ReadFCS]", readfcs.ReadFCS)
    try:
        with path.open("rb") as handle:
            source = read_fcs(handle)
    except ValueError as error:
        # FlowIO can fail while advancing to a second advertised dataset.
        raise schema_error(path, found=str(error), expected="one readable list-mode FCS dataset") from error
    except Exception as error:
        # The third-party decoder raises arbitrary exception types for malformed bytes.
        add_reader_context(error, context=CELL_TABLE_CONTEXT, path=path)
        raise

    frame = source.data
    columns = fcs_columns(source.meta, source.channels, frame.shape, path)
    features, metadata = cell_columns(columns, path, native=True)
    frame.columns = columns
    obs = frame[metadata if full else ["cell_id", "region", "x", "y"]]
    validate_fcs_metadata(obs, path)
    obs["cell_id"] = fcs_cell_ids(obs["cell_id"], path)
    if not full:
        return obs, None

    values = frame[features].to_numpy(dtype=expression_dtype(frame, features, path), copy=False)
    var = pd.DataFrame(index=pd.Index(features, dtype=STRING_DTYPE))
    if any(f"p{i}s" in source.meta for i in range(1, len(columns) + 1)):
        markers = [source.meta.get(f"p{i}s", "") for i in range(1, len(columns) + 1)]
        var["marker"] = pd.Series(markers, index=columns, dtype=STRING_DTYPE).reindex(features)
    return obs, Expression(_csr_expression(values, path), var)


def read_cells(source: CellTableSource, *, full: bool, expected_region: str | None = None) -> Cells:
    """Read one region and check the complete population across batch boundaries.

    Geometry-only reads retain the identifiers, region and native XY positions.
    Full reads also preserve annotations and sparse expression in source order.
    """
    path = source.path
    if source.kind == "fcs":
        obs, expression = _read_fcs(path, full=full)
    else:
        obs, expression = _read_csv(path, full=full, native=source.native)

    coordinates = validate_observations(obs, path)
    identifiers = obs["cell_id"].to_numpy(dtype=np.uint64, copy=False)
    region = region_name(obs["region"], path, expected_region=expected_region)

    if full:
        obs.index = pd.RangeIndex(len(obs)).astype(STRING_DTYPE)
        obs.columns = sanitize_column_names(
            list(obs.columns), source="codex: the cell table header", reserved=REQUIRED_COLUMNS
        )
    return Cells(obs, expression, identifiers, coordinates, region)
