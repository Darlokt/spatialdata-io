"""Partition an uncompressed CSV lazily into newline-aligned byte blocks parsed by Arrow.

The file is divided into byte blocks that start and end at a newline, so
every record must occupy one physical line. Readers choose the block size
(``block_bytes``, default ``CSV_BLOCK_BYTES``): larger blocks mean fewer tasks
and faster streaming of large files, smaller blocks less memory per computed
partition. Each block task reads its byte range from the path, removes the
header line from the first block, checks the quotes of every line, and parses
the requested columns with Arrow, which checks that every record has the
header's width even for unprojected columns. A record longer than a block
leaves the blocks it spans empty; they become empty partitions. Building the
frame reads no record; the caller has already read the header with
:func:`~spatialdata_io.readers._utils.csv.header.csv_header`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import dask.dataframe as dd
import pandas as pd
from dask import delayed

from spatialdata_io.readers._utils.csv.records import _empty_frame, parse_csv_records
from spatialdata_io.readers._utils.errors import add_reader_context

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import BinaryIO

    import pyarrow as pa

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


CSV_BLOCK_BYTES = 8 * 1024 * 1024
"""Default approximate bytes per partition; one partition holds whole records only."""

_ALIGN_BYTES = 64 * 1024


@dataclass(frozen=True, slots=True)
class _BlockSpec:
    """Immutable parsing state shared by every block task of one file."""

    path: ArtifactFile
    names: tuple[str, ...]
    schema: pa.Schema
    context: ReaderErrorContext


def _skip_line(source: BinaryIO, remaining: int) -> None:
    """Advance through the next LF, reading at most the given number of bytes."""
    while remaining:
        part = source.readline(min(remaining, _ALIGN_BYTES))
        if not part or part.endswith(b"\n"):
            return
        remaining -= len(part)


def _read_range(spec: _BlockSpec, start: int, stop: int, size: int) -> bytes:
    """Open a literal local range and align both boundaries forward to LF or EOF."""
    try:
        with spec.path.open("rb") as source:
            if start:
                source.seek(start)
                _skip_line(source, min(stop + 1, size) - start)
                start = source.tell()
                # With no LF before or at the ending boundary, both boundaries
                # align to the same point. Avoid rescanning the long record.
                if start > stop or start == size:
                    return b""
            source.seek(stop)
            _skip_line(source, size - stop)
            stop = source.tell()
            source.seek(start)
            return source.read(stop - start)
    except OSError as error:
        add_reader_context(error, context=spec.context, path=spec.path)
        raise


def _read_block(spec: _BlockSpec, ordinal: int, block_count: int, size: int) -> pd.DataFrame:
    """Read one partition, drop the file header from the first, and decode the projected records."""
    block = _read_range(spec, size * ordinal // block_count, size * (ordinal + 1) // block_count, size)
    if ordinal == 0:
        newline = block.find(b"\n")
        block = block[newline + 1 :] if newline >= 0 else b""
    frame = parse_csv_records(block, header=spec.names, schema=spec.schema, context=spec.context, path=spec.path)
    # Distinct residues give independent blocks unique labels without counting preceding rows.
    frame.index = pd.RangeIndex(ordinal, ordinal + len(frame) * block_count, block_count)
    return frame


def read_csv_blocks(  # noqa: PLR0913, RUF100 - Explicit file, schema, error origin and partition size.
    path: ArtifactFile,
    /,
    *,
    header: Sequence[str],
    schema: pa.Schema,
    context: ReaderErrorContext,
    block_bytes: int = CSV_BLOCK_BYTES,
) -> dd.DataFrame:
    """Return projected CSV columns as lazy partitions of newline-aligned blocks.

    Parameters
    ----------
    path
        Validated uncompressed CSV file whose first physical line is ``header``.
    header
        All header names in source order, as validated by the reader.
    schema
        Projected header names and their Arrow types in output order.
    context
        Reader and artifact identity for malformed records, raised when a
        partition is computed.
    block_bytes
        Target block size in bytes. Like the other arguments it is trusted: a
        positive reader constant, not a public option. Larger blocks give
        fewer partitions and less scheduling overhead, but each computed
        partition holds more source bytes and parsed columns at once.

    Returns
    -------
    dask.dataframe.DataFrame
        One partition per block, in file order, with unknown divisions and
        unique integer row labels determined by the source partitioning. A file
        of ``size`` bytes has ``max(1, size // block_bytes)`` blocks of nearly equal size.
        Columns use :class:`pandas.ArrowDtype`.

    Notes
    -----
    Construction lists the file size only; no record is read. Every task opens
    its byte range by literal local path and closes it. Computing a partition raises
    :class:`ReaderFormatError` for unpaired quotes, bare carriage returns or
    malformed records. LF and CRLF delimit physical lines. Only a BOM in the
    file header is an encoding marker.
    """
    spec = _BlockSpec(path, tuple(header), schema, context)
    try:
        size = path.stat().st_size
    except OSError as error:
        add_reader_context(error, context=context, path=path)
        raise
    block_count = max(1, size // block_bytes)
    parts = [delayed(_read_block)(spec, ordinal, block_count, size) for ordinal in range(block_count)]
    return dd.from_delayed(parts, meta=_empty_frame(schema))
