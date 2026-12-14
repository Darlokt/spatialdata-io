"""Construct lazy, projected Xenium transcript points with known feature categories.

Parquet partitions follow row groups; their row counts come from the footer, so
partitions carry a global, monotonic row index with known divisions. A plain CSV
is split into newline-aligned blocks with a 64 MiB target.
Each block assigns unique row labels using its file-order ordinal; divisions
remain unknown. Every numeric field must hold a number, so an empty one is a
malformed record. Integer cell IDs (XOA 1.0-1.2) are signed to keep ``-1``.
The CSV reader checks for decimal digits or ``-1`` before casting, because
Arrow's grammar would wrap hexadecimal ``0xffffffffffffffff`` to ``-1``.
A plain transcript CSV takes precedence over its gzip companion. A gzip-only
source is one lazy partition limited to 128 MiB of decompressed input.

Tasks read the documented fields and validate each partition on demand.
Values must be non-null, floating-point measurements finite and
``overlaps_nucleus`` binary. Features and assigned cells are checked against
the full matrix axes even when the returned table is filtered. Unassigned
transcripts carry ``UNASSIGNED`` or, for integer IDs, ``-1``.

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

import io
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import dask
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pyarrow as pa
from spatialdata.models import PointsModel
from spatialdata.transformations import Identity

from spatialdata_io.readers._utils.csv.blocks import read_csv_blocks
from spatialdata_io.readers._utils.csv.header import csv_header
from spatialdata_io.readers._utils.csv.records import parse_csv_records
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.points import (
    categorize_features,
    require_known_categories,
    suppress_points_index_warning,
)
from spatialdata_io.readers.xenium._parquet import open_parquet
from spatialdata_io.readers.xenium._schemas import (
    CELL_ID,
    STRING,
    arrow_series,
    cast_column,
    decimal_ids,
    normalize_ids,
    normalize_text,
    require_finite,
    require_no_nulls,
    transcript_columns,
    validate_membership,
    validate_parquet_types,
)

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.xenium._layout import TabularSource
    from spatialdata_io.readers.xenium._version import Family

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
    types: tuple[tuple[str, pa.DataType], ...]
    features: pd.Index
    cells: pd.Index
    unassigned: int | str
    context: ReaderErrorContext


def _empty(spec: _Partitioning) -> pa.Table:
    """Build a zero-row table with the projected transcript types for Dask metadata."""
    return pa.table({name: pa.array([], type=kind) for name, kind in spec.types})


def _normalize(table: pa.Table, spec: _Partitioning) -> pd.DataFrame:
    """Validate one projected partition and return its output columns.

    Match features and assigned cell IDs against the complete matrix
    axes. Return numeric XYZ in micrometres and categorical feature names
    for PointsModel, retaining Arrow-backed annotations and all rows.
    """
    path = spec.source.file
    require_no_nulls(table, path=path, context=spec.context)

    columns: dict[str, pd.Series | pd.Categorical | np.ndarray] = {}
    for name, kind in spec.types:
        column = table[name]

        if name == _FEATURE:
            # Decode XOA 1.0 binary names before matching them to the shared feature vocabulary.
            names = arrow_series(normalize_text(column, name, path=path, context=spec.context))
            categories = categorize_features(names, spec.features)
            if categories is None:
                unknown = pd.Index(names.unique()).difference(spec.features, sort=False)[:5].tolist()
                raise ReaderFormatError(
                    context=spec.context,
                    path=path,
                    found=f"unknown {name} values {unknown!r}",
                    expected=f"{name} values from the count matrix",
                )
            columns[name] = categories

        elif name == CELL_ID:
            ids = arrow_series(normalize_ids(column, kind, path=path, context=spec.context))
            # The sentinel is a valid assignment status but has no corresponding cell row.
            validate_membership(ids[ids != spec.unassigned], spec.cells, name, path=path, context=spec.context)
            columns[name] = ids
        elif pa.types.is_string(kind):
            columns[name] = arrow_series(normalize_text(column, name, path=path, context=spec.context))

        else:
            values = cast_column(column, kind, name, path=path, context=spec.context)
            if name == "overlaps_nucleus" and (values.to_numpy() > 1).any():
                raise ReaderFormatError(
                    context=spec.context, path=path, found="nonbinary overlaps_nucleus", expected="0 or 1"
                )

            if name in _COORDINATES:
                # Reuse the required NumPy coordinate vector for validation and PointsModel.
                coordinates = values.to_numpy()
                require_finite(coordinates, name, path=path, context=spec.context)
                columns[_COORDINATES[name]] = coordinates
            else:
                if pa.types.is_floating(kind):
                    require_finite(values.to_numpy(), name, path=path, context=spec.context)
                columns[name] = arrow_series(values)

    return pd.DataFrame(columns)


def _read_row_group(spec: _Partitioning, row_group: int, offset: int) -> pd.DataFrame:
    """Read one projected Parquet row group and restore its absolute source row positions."""
    with open_parquet(spec.source.file, context=spec.context) as parquet:
        table = parquet.read_row_group(row_group, columns=[name for name, _ in spec.types])

    return _normalize(table, spec).set_axis(pd.RangeIndex(offset, offset + table.num_rows))


def _normalize_block(block: pd.DataFrame, spec: _Partitioning) -> pd.DataFrame:
    """Normalize the CSV fields and retain the source block's row labels."""
    # Arrow-backed columns convert without copying; a thread pool would only add start-up time.
    table = pa.Table.from_pandas(block, preserve_index=False, nthreads=1)
    kind = dict(spec.types)[CELL_ID]
    if pa.types.is_integer(kind):
        ids = decimal_ids(table[CELL_ID], kind, path=spec.source.file, context=spec.context)
        table = table.set_column(table.column_names.index(CELL_ID), CELL_ID, ids)

    frame = _normalize(table, spec)
    frame.index = block.index
    return frame


def _gzip_header(path: ArtifactFile, context: ReaderErrorContext) -> tuple[str, ...]:
    """Bound header discovery even if an old compressed export lacks a newline."""
    with open_csv_stream(path, context=context, compressed=True) as stream:
        header = stream.readline(_GZIP_HEADER_BYTES + 1)
    if len(header) > _GZIP_HEADER_BYTES:
        raise ReaderFormatError(
            context=context, path=path, found="oversized transcript header", expected="a gzip CSV header up to 64 KiB"
        )
    with io.BytesIO(header) as source:
        return csv_header(path, context=context, source=source)


def _gzip_partition(spec: _Partitioning, names: tuple[str, ...], schema: pa.Schema) -> pd.DataFrame:
    """Decode a legacy stream once per execution, including concatenated gzip members."""
    path = spec.source.file
    with open_csv_stream(path, context=spec.context, compressed=True) as stream:
        header = stream.readline(_GZIP_HEADER_BYTES + 1)
        with io.BytesIO(header) as source:
            if len(header) > _GZIP_HEADER_BYTES or csv_header(path, context=spec.context, source=source) != names:
                raise ReaderFormatError(
                    context=spec.context,
                    path=path,
                    found="changed transcript header",
                    expected="the original CSV header",
                )
        remaining = _GZIP_BYTES - len(header)
        block = bytearray()
        while chunk := stream.read(min(1024 * 1024, remaining - len(block) + 1)):
            if len(block) + len(chunk) > remaining:
                raise ReaderFormatError(
                    context=spec.context,
                    path=path,
                    found="more than 128 MiB of decoded transcripts",
                    expected="Parquet or a decompressed CSV (stage with python -m gzip -d transcripts.csv.gz)",
                )
            block.extend(chunk)
    frame = parse_csv_records(block, header=names, schema=schema, context=spec.context, path=path)
    return _normalize_block(frame, spec)


def read_transcripts(  # noqa: PLR0913 - Each vocabulary has its own source and error context.
    source: TabularSource,
    family: Family,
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
    family
        Identifier family of the bundle.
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
    frame = _partitions(source, family, features=features, cells=cells, context=context)
    require_known_categories(
        frame[_FEATURE], context=replace(context, artifact="cell-feature matrix"), path=feature_path
    )
    with suppress_points_index_warning():
        return PointsModel.parse(
            frame,
            coordinates={"x": "x", "y": "y", "z": "z"},
            feature_key=_FEATURE,
            instance_key=CELL_ID,
            transformations={"global": Identity()},
            sort=frame.known_divisions,
        )


def _partitions(
    source: TabularSource, family: Family, *, features: pd.Index, cells: pd.Index, context: ReaderErrorContext
) -> dd.DataFrame:
    """Build lazy event partitions from the selected encoding."""
    path = source.file
    row_counts: list[int] = []
    if source.kind == "parquet":
        with open_parquet(path, context=context) as parquet:
            schema = parquet.schema_arrow
            names = tuple(schema.names)
            types = transcript_columns(names, source.types, path=path, context=context)
            validate_parquet_types(schema, source.types, path=path, context=context)
            row_counts = [parquet.metadata.row_group(index).num_rows for index in range(parquet.num_row_groups)]
    else:
        names = _gzip_header(path, context) if source.kind == "csv_gz" else csv_header(path, context=context)
        types = transcript_columns(names, source.types, path=path, context=context)

    spec = _Partitioning(
        source, tuple(types.items()), features, cells, -1 if family == "integer_ids" else "UNASSIGNED", context
    )
    meta = _normalize(_empty(spec), spec)
    # One graph node holds the vocabularies that every partition task references.
    shared = dask.delayed(spec, pure=True)

    if source.kind == "parquet":
        groups = [(index, rows) for index, rows in enumerate(row_counts) if rows]
        if not groups:
            return dd.from_pandas(meta, npartitions=1)
        offsets = np.cumsum([0, *(rows for _, rows in groups)]).tolist()
        parts = [
            dask.delayed(_read_row_group)(shared, index, offset)
            for (index, _), offset in zip(groups, offsets, strict=False)
        ]
        divisions = (*offsets[:-1], offsets[-1] - 1)
        return dd.from_delayed(parts, meta=meta, divisions=divisions)

    # Integer cell IDs are read as text: Arrow would wrap hexadecimal in their signed type.
    csv_schema = pa.schema(types | {CELL_ID: STRING})
    if source.kind == "csv_gz":
        partition = dask.delayed(_gzip_partition)(shared, names, csv_schema)
        return dd.from_delayed([partition], meta=meta)
    blocks = read_csv_blocks(
        path,
        header=names,
        schema=csv_schema,
        context=context,
        block_bytes=_BLOCK_BYTES,
    ).to_delayed()
    parts = [dask.delayed(_normalize_block)(block, shared) for block in blocks]
    return dd.from_delayed(parts, meta=meta)
