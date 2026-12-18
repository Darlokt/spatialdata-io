"""Read the first physical CSV line with Arrow and reject duplicate names."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, overload

import pyarrow as pa
import pyarrow.csv as pacsv

from spatialdata_io.readers._utils.csv import streams
from spatialdata_io.readers._utils.errors import ReaderFormatError

if TYPE_CHECKING:
    import io
    from typing import IO


_HEADER_READ_BYTES = 64 * 1024
_MAX_ARROW_BLOCK_BYTES = 2**31 - 1  # ReadOptions.block_size is a signed 32-bit integer.


def _header_line(source: IO[bytes] | io.BufferedIOBase, limit: int) -> bytes:
    """Read one LF or CRLF header, leaving the stream at the first data record.

    A bare CR is invalid. Check each piece as it arrives so a CR-delimited
    file cannot be mistaken for one wide header. Arrow must be able to
    represent the complete header length as a block size.
    """
    pieces: list[bytes] = []
    size = 0

    while part := source.readline(min(_HEADER_READ_BYTES, limit - size + 1)):
        # A split CRLF needs one more byte unless the CR already proves overflow.
        if part.endswith(b"\r") and size + len(part) <= limit:
            part += source.read(1)
        size += len(part)
        if size > limit:
            expected = f"a header of at most {limit} bytes including the line ending"
            if limit == _MAX_ARROW_BLOCK_BYTES:
                expected = "a header fitting an Arrow parser block"
            message = f"Expected {expected}. Found a CSV header exceeding {limit} bytes."
            raise ReaderFormatError(message)
        if b"\r" in part.removesuffix(b"\r\n"):
            message = "Expected LF or CRLF line endings. Found a bare carriage return in the CSV header."
            raise ReaderFormatError(message)

        pieces.append(part)
        if part.endswith(b"\n"):
            break

    return b"".join(pieces)


@overload
def csv_header(
    source: Path, /, *, compressed: bool = False, delimiter: str = ",", max_bytes: int | None = None
) -> tuple[str, ...]: ...


@overload
def csv_header(
    source: IO[bytes] | io.BufferedIOBase, /, *, delimiter: str = ",", max_bytes: int | None = None
) -> tuple[str, ...]: ...


def csv_header(
    source: Path | IO[bytes] | io.BufferedIOBase,
    /,
    *,
    compressed: bool = False,
    delimiter: str = ",",
    max_bytes: int | None = None,
) -> tuple[str, ...]:
    """Parse the header record of a CSV with Arrow's grammar.

    Parameters
    ----------
    source
        A path to open and close, or a borrowed decompressed binary stream.
        Consume one physical line and leave a borrowed stream open for the records.
    compressed
        Open the path as gzip when selected by the reader. A caller providing
        a stream owns its decompression.
    delimiter
        Field delimiter, such as a tab for a named TSV artifact.
    max_bytes
        Optional positive limit on the decompressed header, including any
        UTF-8 byte-order mark and the line ending.

    Returns
    -------
    tuple of str
        The header names in source order, as Arrow reads them: a UTF-8
        byte-order mark is removed, quoted names are unquoted, and empty names
        are kept.

    Raises
    ------
    ReaderFormatError
        If the line is not a header Arrow can parse (empty, not UTF-8, a quoted
        name spanning lines, or the last line of a file without a final
        newline), exceeds the limit, or a name occurs more than once.
    OSError
        If the source cannot be read.

    Notes
    -----
    The raw physical header line is held in memory and must fit in one Arrow
    parser block. The stream is read in smaller increments so a bare carriage
    return is detected promptly.
    """
    limit = _MAX_ARROW_BLOCK_BYTES if max_bytes is None else min(max_bytes, _MAX_ARROW_BLOCK_BYTES)
    if limit <= 0:
        message = "max_bytes must be positive"
        raise ValueError(message)
    if isinstance(source, Path):
        with streams.open_binary_stream(source, compressed=compressed) as stream:
            line = _header_line(stream, limit)
    else:
        line = _header_line(source, limit)

    with streams.csv_errors():
        names = pacsv.read_csv(
            pa.py_buffer(line),
            read_options=pacsv.ReadOptions(block_size=max(1, len(line)), use_threads=False),
            parse_options=pacsv.ParseOptions(delimiter=delimiter),
        ).column_names

    repeated = sorted(name for name, count in Counter(names).items() if count > 1)
    if repeated:
        message = f"Expected unique column names. Found repeated column names {repeated!r}."
        raise ReaderFormatError(message)
    return tuple(names)
