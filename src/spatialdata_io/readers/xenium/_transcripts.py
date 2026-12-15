"""Construct lazy, projected Xenium transcript points with known feature categories.

Inspect the header or footer at construction. Each task opens its source,
reads the projected fields and validates assignments against the full
matrix axes, including cells and features excluded from the table.

Notes
-----
Parquet row groups have known divisions from the footer. Plain CSV uses
newline-aligned blocks with a 64 MiB target, file-order row labels and
unknown divisions. A gzip-only source forms one partition capped at
128 MiB of decompressed input.

Projected fields must be complete, floating-point measurements finite
and ``overlaps_nucleus`` binary. The declared assignment type determines
the unassigned value, ``-1`` for signed integers or ``UNASSIGNED`` for text.

Points retain source order and all quality scores. To compare with gene
counts, select ``qv >= 20`` and match both the cell and the gene to the
returned table. Columns stay Arrow-backed, except the NumPy
coordinates ``x``, ``y``, ``z`` and the categorical ``feature_name`` that
:class:`~spatialdata.models.PointsModel` requires.

References
----------
- `10x Genomics, Understanding Xenium outputs
  <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-understanding-outputs>`_
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import dask
import dask.dataframe as dd
import pandas as pd
import pyarrow as pa
from spatialdata.transformations import Identity

from spatialdata_io.readers._utils.csv.blocks import read_csv_blocks
from spatialdata_io.readers._utils.csv.header import csv_header
from spatialdata_io.readers._utils.csv.records import parse_csv_records
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.points import categorize_features, parse_transcript_points
from spatialdata_io.readers.xenium._schemas import (
    CELL_ID,
    STRING,
    TRANSCRIPT_REQUIRED,
    arrow_series,
    cast_column,
    decimal_ids,
    header_types,
    normalize_ids,
    normalize_text,
    require_finite,
    require_no_nulls,
    validate_header,
    validate_membership,
    validate_parquet_types,
)
from spatialdata_io.readers.xenium._tabular import open_parquet

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers.xenium._layout import TabularSource

# Measured on 5 M rows (569 MB): streaming partitions is about 20 % faster than with
# the shared 8 MiB default, for about a third more peak memory.
_BLOCK_BYTES = 64 * 1024 * 1024
_GZIP_BYTES = 2 * _BLOCK_BYTES
_GZIP_HEADER_BYTES = 64 * 1024
_COORDINATES = {"x_location": "x", "y_location": "y", "z_location": "z"}
_FEATURE = "feature_name"


@dataclass(frozen=True, slots=True)
class _Partitioning:
    """Immutable state shared by every partition task.

    ``cells`` holds only assigned cell IDs; the unassigned sentinel is checked separately.
    """

    source: TabularSource
    features: pd.Index
    cells: pd.Index
    context: ReaderErrorContext


def _normalize(table: pa.Table, spec: _Partitioning) -> pd.DataFrame:
    """Validate one projected partition and return its output columns.

    Match features and assigned cell IDs against the complete matrix
    axes. Return numeric XYZ in micrometres and categorical feature names
    for PointsModel, retaining Arrow-backed annotations and all rows.
    """
    path, context = spec.source.file, spec.context
    require_no_nulls(table, path=path, context=context)

    columns: dict[str, pd.Series | pd.Categorical | np.ndarray] = {}
    for field in spec.source.types:
        name, kind = field.name, field.type
        column = table[name]
        if name == CELL_ID:
            if spec.source.kind != "parquet" and pa.types.is_integer(kind):
                assignments = decimal_ids(column, kind, path=path, context=context)
            else:
                assignments = normalize_ids(column, kind, path=path, context=context)
            ids = arrow_series(assignments)
            # Unassigned molecules have no corresponding cell row.
            unassigned = -1 if pa.types.is_integer(kind) else "UNASSIGNED"
            distinct = pd.Index(ids.unique())
            validate_membership(distinct[distinct != unassigned], spec.cells, name, path=path, context=context)
            columns[name] = ids
        elif pa.types.is_string(kind):
            text = arrow_series(normalize_text(column, name, path=path, context=context))
            text.name = name
            columns[name] = (
                categorize_features(text, spec.features, context=context, path=path) if name == _FEATURE else text
            )
        else:
            values = cast_column(column, kind, name, path=path, context=context)
            if name == "overlaps_nucleus" and (values.to_numpy() > 1).any():
                raise context.error(path, found="nonbinary overlaps_nucleus", expected="0 or 1")
            if pa.types.is_floating(kind):
                numbers = values.to_numpy()
                require_finite(numbers, name, path=path, context=context)
                if name in _COORDINATES:
                    columns[_COORDINATES[name]] = numbers
                    continue
            columns[name] = arrow_series(values)

    return pd.DataFrame(columns)


def _read_row_group(spec: _Partitioning, row_group: int, offset: int) -> pd.DataFrame:
    """Read one projected Parquet row group and restore its absolute source row positions."""
    with open_parquet(spec.source.file, context=spec.context) as parquet:
        table = parquet.read_row_group(row_group, columns=spec.source.types.names)

    return _normalize(table, spec).set_axis(pd.RangeIndex(offset, offset + table.num_rows))


def _normalize_block(block: pd.DataFrame, spec: _Partitioning) -> pd.DataFrame:
    """Normalize the CSV fields and retain the source block's row labels."""
    # Arrow-backed columns convert without copying; a thread pool would only add start-up time.
    table = pa.Table.from_pandas(block, preserve_index=False, nthreads=1)
    frame = _normalize(table, spec)
    frame.index = block.index
    return frame


def _gzip_partition(spec: _Partitioning, names: tuple[str, ...], schema: pa.Schema) -> pd.DataFrame:
    """Decode a legacy stream once per execution, including concatenated gzip members."""
    path = spec.source.file
    with open_csv_stream(path, context=spec.context, compressed=True) as stream:
        header = csv_header(path, context=spec.context, source=stream, max_bytes=_GZIP_HEADER_BYTES)
        if header != names:
            raise spec.context.error(path, found="changed transcript header", expected="the original CSV header")
        remaining = _GZIP_BYTES - stream.tell()
        block = bytearray()
        while chunk := stream.read(min(1024 * 1024, remaining - len(block) + 1)):
            if len(block) + len(chunk) > remaining:
                raise spec.context.error(
                    path,
                    found="more than 128 MiB of decoded transcripts",
                    expected="Parquet or a decompressed CSV (stage with python -m gzip -d transcripts.csv.gz)",
                )
            block.extend(chunk)
    frame = parse_csv_records(block, header=names, schema=schema, context=spec.context, path=path)
    return _normalize_block(frame, spec)


def read_transcripts(
    source: TabularSource,
    *,
    features: pd.Index,
    feature_path: Path,
    cells: pd.Index,
    context: ReaderErrorContext,
) -> dd.DataFrame:
    """Return micrometre transcript points; construction reads only a header or footer.

    Parameters
    ----------
    source
        ``transcripts.parquet`` or a plain or gzip-compressed transcript CSV.
    features
        Count-matrix feature names in source order; the known categories of
        ``feature_name``.
    feature_path
        Matrix or feature file declaring the transcript vocabulary.
    cells
        Cell IDs a transcript may be assigned to (uint64 for integer IDs).
    context
        Reader and artifact identity for header and partition failures.
    """
    frame = _partitions(source, features=features, cells=cells, context=context)
    return parse_transcript_points(
        frame,
        axes="xyz",
        feature_key=_FEATURE,
        instance_key=CELL_ID,
        transformations={"global": Identity()},
        sort=frame.known_divisions,
        context=replace(context, artifact="cell-feature matrix"),
        path=feature_path,
    )


def _partitions(
    source: TabularSource, *, features: pd.Index, cells: pd.Index, context: ReaderErrorContext
) -> dd.DataFrame:
    """Build lazy event partitions from the selected encoding."""
    path = source.file
    row_counts: list[int] = []
    required = tuple(TRANSCRIPT_REQUIRED)
    if source.kind == "parquet":
        with open_parquet(path, context=context) as parquet:
            footer = parquet.schema_arrow
            names = tuple(footer.names)
            validate_header(names, required, path=path, context=context)
            validate_parquet_types(footer, source.types, path=path, context=context)
            row_counts = [parquet.metadata.row_group(index).num_rows for index in range(parquet.num_row_groups)]
    else:
        compressed = source.kind == "csv_gz"
        names = csv_header(
            path, context=context, compressed=compressed, max_bytes=_GZIP_HEADER_BYTES if compressed else None
        )
        validate_header(names, required, path=path, context=context)

    types = header_types(names, source.types, keep_extra=False)
    projected = replace(source, types=pa.schema(types))
    spec = _Partitioning(projected, features, cells, context)
    # CSV assignments start as text so hexadecimal cannot wrap to the signed sentinel.
    schema = projected.types if source.kind == "parquet" else pa.schema(types | {CELL_ID: STRING})
    meta = _normalize(schema.empty_table(), spec)
    # Share the vocabularies so workers do not receive a copy with every partition task.
    shared = dask.delayed(spec, pure=True)

    if source.kind == "parquet":
        parts = []
        offsets = [0]
        for index, rows in enumerate(row_counts):
            if rows:
                parts.append(dask.delayed(_read_row_group)(shared, index, offsets[-1]))
                offsets.append(offsets[-1] + rows)
        if not parts:
            return dd.from_pandas(meta, npartitions=1)
        # Dask includes the final division in the last partition.
        return dd.from_delayed(parts, meta=meta, divisions=(*offsets[:-1], offsets[-1] - 1))

    if source.kind == "csv_gz":
        partition = dask.delayed(_gzip_partition)(shared, names, schema)
        return dd.from_delayed([partition], meta=meta)
    blocks = read_csv_blocks(path, header=names, schema=schema, context=context, block_bytes=_BLOCK_BYTES)
    return blocks.map_partitions(_normalize_block, shared, meta=meta)
