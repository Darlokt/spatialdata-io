"""Own sequential plain and gzip streams and report CSV failures with reader context."""

from __future__ import annotations

import io
import zlib
from contextlib import contextmanager
from typing import TYPE_CHECKING, override

import pyarrow as pa

from spatialdata_io.readers._utils.errors import add_reader_context

if TYPE_CHECKING:
    from collections.abc import Buffer, Generator
    from pathlib import Path
    from typing import BinaryIO

    from spatialdata_io.readers._utils.errors import ReaderErrorContext

_READ_BYTES = 128 * 1024
_GZIP_WINDOW = 31  # zlib's gzip mode validates the member header and trailer.


class _GzipStream(io.RawIOBase):
    """Read concatenated gzip members as one sequential byte stream.

    Keep compressed input left over from the previous call. At a member
    boundary these bytes belong to the next decoder. Within a member they
    belong to the current decoder. The caller owns the underlying stream.
    """

    def __init__(self, source: BinaryIO) -> None:
        """Initialize the gzip decoder over a binary stream owned by the caller."""
        super().__init__()
        self._source = source
        self._decoder = zlib.decompressobj(_GZIP_WINDOW)
        self._pending = b""
        self._position = 0

    @override
    def tell(self) -> int:
        """Report decompressed bytes across members. BufferedReader subtracts unread bytes."""
        return self._position

    @override
    def readable(self) -> bool:
        """Return whether this stream supports sequential reads."""
        return True

    def _next_member(self) -> bool:
        """Skip zero padding after a verified member and continue if another follows."""
        pending = self._pending.lstrip(b"\0")
        while not pending:
            chunk = self._source.read(_READ_BYTES)
            if not chunk:
                return False
            pending = chunk.lstrip(b"\0")
        self._pending = pending
        self._decoder = zlib.decompressobj(_GZIP_WINDOW)
        return True

    @override
    def readinto(self, buffer: Buffer, /) -> int:
        """Fill up to the requested byte count, raising EOFError for a truncated member."""
        view = memoryview(buffer).cast("B")
        if not view:
            return 0

        while True:
            if self._decoder.eof and not self._next_member():
                return 0

            chunk = self._pending or self._source.read(_READ_BYTES)
            decoded = self._decoder.decompress(chunk, len(view))
            self._pending = self._decoder.unused_data if self._decoder.eof else self._decoder.unconsumed_tail

            if decoded:
                view[: len(decoded)] = decoded
                self._position += len(decoded)
                return len(decoded)
            if not chunk and not self._decoder.eof:
                message = "compressed file ended before the end of a gzip member"
                raise EOFError(message)


@contextmanager
def open_binary_stream(
    path: Path, /, *, context: ReaderErrorContext, compressed: bool
) -> Generator[io.BufferedReader | io.BufferedReader[_GzipStream]]:
    """Open a plain or gzip stream for raw bytes, including Matrix Market records.

    The reader selects compression during artifact interpretation. Gzip input
    may contain concatenated members and zero padding. The decoder verifies
    each member as it reads. A caller reading just the CSV header need not
    reach the end of the first member.

    Raises
    ------
    ReaderFormatError
        If the gzip decoder encounters corruption while reading the stream.
    OSError
        If opening or reading the file fails, with reader and path context.
    """
    try:
        with path.open("rb") as source:
            if compressed:
                with io.BufferedReader(_GzipStream(source)) as stream:
                    yield stream
            else:
                yield source
    except (EOFError, zlib.error) as error:
        if not compressed:
            raise
        raise context.error(path, found=f"invalid gzip data: {error}", expected="a readable gzip stream") from error
    except OSError as error:
        add_reader_context(error, context=context, path=path)
        raise


@contextmanager
def csv_errors(*, context: ReaderErrorContext, path: Path) -> Generator[None]:
    """Report malformed CSV in a borrowed stream or buffer with artifact context.

    For files, :func:`open_csv_stream` already applies this handler.

    Raises
    ------
    ReaderFormatError
        If Arrow raises :class:`pyarrow.ArrowInvalid` or :class:`UnicodeDecodeError`.
        Preserve the parser message, including any column and row, in ``found``.
    """
    try:
        yield
    except (pa.ArrowInvalid, UnicodeDecodeError) as error:
        raise context.error(
            path,
            found=f"malformed CSV ({error})",
            expected="UTF-8 records of the header's width whose fields parse as their declared types",
        ) from error


@contextmanager
def open_csv_stream(
    path: Path, /, *, context: ReaderErrorContext, compressed: bool = False
) -> Generator[io.BufferedReader | io.BufferedReader[_GzipStream]]:
    """Open a CSV for eager reads or batch iteration with contextual parse errors.

    Pass the stream to Arrow and consume all requested batches inside the
    block. Plain input is the default even when the resolved path ends in
    ``.gz``. Set ``compressed=True`` for gzip based on the logical artifact.

    The stream closes on success or failure. :func:`csv_errors` translates
    Arrow parse failures and :func:`open_binary_stream` handles I/O errors.
    """
    with (
        open_binary_stream(path, context=context, compressed=compressed) as stream,
        csv_errors(context=context, path=path),
    ):
        yield stream
