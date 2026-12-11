"""Decode headerless physical CSV records from a plain or decompressed block.

A line with an odd number of double quotes is malformed. This rejects quoted
fields spanning lines, which a block reader may split at a physical
line boundary, and also a single stray quote inside an unquoted
field (``5" tall``). Within a line Arrow's quoting applies: quoted delimiters
and doubled quotes are read, and some malformed quoting is accepted, such as
two stray quotes kept literally. A line that combines a stray quote with a
quoted field left open is malformed CSV with an undefined result.

Columns are text unless the caller supplies Arrow types. No text is a null:
empty fields are empty strings, and an empty field in a column with a non-text
type is a malformed record. Arrow uses a 1 MiB parser block, enlarged for an
individual long record so its position in the partition does not change whether
it can be decoded. A partition size target does not bound the allocation of an oversized record.
"""

from __future__ import annotations

import codecs
import re
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

from spatialdata_io.readers._utils.csv.header import csv_errors
from spatialdata_io.readers._utils.errors import ReaderFormatError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


_ARROW_BLOCK_BYTES = 1024 * 1024
_QUOTE, _NEWLINE = ord('"'), ord("\n")
# Quotes are counted in cache-sized slices: NumPy releases the GIL, so threaded
# partitions check their blocks in parallel.
_QUOTE_SLICE_BYTES = 1024 * 1024


def _empty_frame(schema: pa.Schema) -> pd.DataFrame:
    """Return an empty frame with the projected Arrow-backed columns of ``schema``."""
    return schema.empty_table().to_pandas(types_mapper=pd.ArrowDtype)


def _paired_quotes(block: bytes | bytearray) -> bool:
    """Return whether every line of a block has an even number of double quotes."""
    if b'"' not in block:
        return True
    data = np.frombuffer(block, dtype=np.uint8)
    quotes = 0
    for offset in range(0, len(data), _QUOTE_SLICE_BYTES):
        part = data[offset : offset + _QUOTE_SLICE_BYTES]
        marks = part[(part == _QUOTE) | (part == _NEWLINE)]
        newlines = np.flatnonzero(marks == _NEWLINE)
        # Every line is even exactly when the quotes before each newline (those
        # of earlier slices plus its position among the marks minus the
        # newlines before it) and the quotes in total are even.
        if ((quotes + newlines - np.arange(len(newlines))) % 2).any():
            return False
        quotes += len(marks) - len(newlines)
    return quotes % 2 == 0


def _csv_data_buffer(
    block: bytes | bytearray, /, *, context: ReaderErrorContext, path: ArtifactFile
) -> bytes | bytearray:
    """Prepare headerless physical CSV records for Arrow without changing field values.

    A partition owner calls this on a complete record block before Arrow
    parsing so the validity of a record cannot depend on block boundaries.
    The input buffer is reused unless a literal initial U+FEFF needs protection.
    """
    if b"\r" in block and re.search(rb"\r(?!\n)", block):
        raise ReaderFormatError(
            context=context,
            path=path,
            found="a bare carriage return in CSV records",
            expected="LF or CRLF line endings",
        )
    if not _paired_quotes(block):
        start = 0
        while start < len(block):
            end = block.find(b"\n", start)
            end = len(block) if end < 0 else end
            if block.count(b'"', start, end) % 2:
                preview = block[start : min(end, start + 80)].decode(errors="replace")
                raise ReaderFormatError(
                    context=context,
                    path=path,
                    found=f"a line with an odd number of double quotes ({preview!r})",
                    expected="one record per line with paired quotes; quoted fields cannot span lines",
                )
            start = end + 1

    # Arrow treats the start of each input as a possible file BOM. A blank
    # record protects a literal U+FEFF in the first field of a data block.
    return b"\n" + block if block.startswith(codecs.BOM_UTF8) else block


def _parser_block_size(records: bytes | bytearray) -> int:
    """Size Arrow blocks to fit whole records regardless of partition alignment."""
    size = boundary = _ARROW_BLOCK_BYTES
    while boundary < len(records):
        # Only a record crossing a nominal boundary can exceed the default.
        # Jump past it so even a record spanning many blocks is visited once.
        start = records.rfind(b"\n", 0, boundary) + 1
        newline = records.find(b"\n", boundary)
        end = len(records) if newline == -1 else newline + 1
        size = max(size, end - start)
        boundary = (end // _ARROW_BLOCK_BYTES + 1) * _ARROW_BLOCK_BYTES
    return size


def parse_csv_records(
    block: bytes | bytearray,
    /,
    *,
    header: Sequence[str],
    schema: pa.Schema,
    context: ReaderErrorContext,
    path: ArtifactFile,
) -> pd.DataFrame:
    """Parse a headerless block of complete physical CSV records for a lazy points partition.

    The owner supplies the source header and projected Arrow schema. Empty text
    stays literal, and malformed records fail with their source context. The
    returned columns are Arrow-backed, including for an empty partition.
    """
    if not block:
        return _empty_frame(schema)
    records = _csv_data_buffer(block, context=context, path=path)
    size = _parser_block_size(records)
    try:
        options = pacsv.ReadOptions(column_names=list(header), block_size=size, use_threads=False)
    except OverflowError as error:
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"a {size}-byte CSV record",
            expected="a record fitting an Arrow parser block",
        ) from error

    with pa.BufferReader(records) as source, csv_errors(context=context, path=path):
        table = pacsv.read_csv(
            source,
            read_options=options,
            convert_options=pacsv.ConvertOptions(
                include_columns=schema.names,
                column_types=schema,
                null_values=[],
                strings_can_be_null=False,
            ),
        )

    return table.to_pandas(types_mapper=pd.ArrowDtype)
