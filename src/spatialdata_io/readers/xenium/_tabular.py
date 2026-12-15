"""Read Xenium cell annotations and polygon vertices from Parquet or CSV.

Check the header and any Parquet storage types before reading rows.
Full cell tables retain annotations in file order. Circle and boundary
reads select only the declared fields. Each eager read closes its file
before returning an Arrow table.

The transcript reader borrows the same Parquet context manager for
footer inspection and reopens the file inside each lazy row-group task.

References
----------
- `10x Genomics, Understanding Xenium outputs
  <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-understanding-outputs>`_
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from spatialdata_io.readers._utils.csv.header import csv_header
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import add_reader_context
from spatialdata_io.readers.xenium._schemas import header_types, validate_header, validate_parquet_types

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.xenium._layout import TabularSource


@contextmanager
def open_parquet(path: ArtifactFile, *, context: ReaderErrorContext) -> Generator[pq.ParquetFile]:
    """Keep footer and payload reads under one source owner and attach artifact context."""
    try:
        with pq.ParquetFile(path) as source:
            yield source
    except pa.ArrowInvalid as error:
        raise context.error(
            path, found=f"malformed Parquet ({error})", expected="a readable Parquet artifact"
        ) from error
    except OSError as error:
        add_reader_context(error, context=context, path=path)
        raise


def read_records(
    source: TabularSource,
    required: Sequence[str],
    *,
    context: ReaderErrorContext,
    null_values: list[str],
    keep_extra: bool = False,
) -> pa.Table:
    """Read an eager projection, preserving undeclared annotations only for the full cells table."""
    path, types = source.file, source.types

    def columns(names: Sequence[str]) -> dict[str, pa.DataType]:
        validate_header(names, required, path=path, context=context)
        return header_types(names, types, keep_extra=keep_extra)

    if source.kind == "parquet":
        with open_parquet(path, context=context) as parquet:
            schema = parquet.schema_arrow
            selected = columns(schema.names)
            validate_parquet_types(schema, types, path=path, context=context)
            return parquet.read(columns=None if keep_extra else list(selected))

    compressed = source.kind == "csv_gz"
    selected = columns(csv_header(path, context=context, compressed=compressed))
    with open_csv_stream(path, context=context, compressed=compressed) as stream:
        return pacsv.read_csv(
            stream,
            convert_options=pacsv.ConvertOptions(
                column_types=selected,
                include_columns=list(selected),
                null_values=null_values,
                strings_can_be_null=False,
            ),
        )
