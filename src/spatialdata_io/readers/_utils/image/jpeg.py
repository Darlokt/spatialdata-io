"""Inspect JPEG frame headers and read JPEG pixels as one delayed whole-frame task.

A JPEG is a sequence of ``0xFF``-prefixed markers: ``SOI``, metadata segments
(``APPn``, ``DQT``, ``DHT``, ...), one start-of-frame (``SOFn``) segment with
precision, height, width and component count, then the scans. Inspection walks
the segment lengths up to the first ``SOF`` without reading entropy-coded data.

Only 8-bit baseline, extended sequential and progressive Huffman frames
(``SOF0``-``SOF2``) with one (``y, x``) or three (``y, x, s``, an interleaved
samples axis) components are supported; they decode to uint8. The decoder
returns three components as R, G, B samples (JFIF stores them as YCbCr and the
decoder converts them), so they declare ``color="rgb"``; one component is
grayscale. EXIF orientation is never applied.
"""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING

import numpy as np

from spatialdata_io.readers._utils.errors import RasterFormatError, reading
from spatialdata_io.readers._utils.image._encoded import HEADER_BUFFER_SIZE, _EncodedHeader, encoded_result, read_exact

if TYPE_CHECKING:
    from pathlib import Path
    from typing import BinaryIO

    from spatialdata_io.readers._utils.errors import SourceIdentity
    from spatialdata_io.readers._utils.image.raster import LazyRaster
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_SUPPORTED_SOF = frozenset({0xC0, 0xC1, 0xC2})
# DHT, JPG and DAC share the marker range with the start-of-frame markers.
_ALL_SOF = frozenset(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}
_STANDALONE_MARKERS = frozenset({0x01, *range(0xD0, 0xD8)})
_SEGMENT_LENGTH_BYTES = 2
_SOF_HEADER = struct.Struct(">BHHB")
_SUPPORTED_PRECISION = 8


def _next_marker(stream: BinaryIO) -> int:
    """Return the next marker code, skipping ``0xFF`` fill bytes before it."""
    if read_exact(stream, 1, field="JPEG marker prefix") != b"\xff":
        message = "JPEG contains non-marker data before the first scan."
        raise RasterFormatError(message)
    marker = read_exact(stream, 1, field="JPEG marker")
    while marker == b"\xff":
        marker = read_exact(stream, 1, field="JPEG marker padding")
    if marker == b"\x00":
        message = "JPEG contains a stuffed zero byte before the first scan."
        raise RasterFormatError(message)
    return marker[0]


def _read_sof(stream: BinaryIO, marker: int, size: int) -> _EncodedHeader:
    """Read the fixed frame fields before trusting the declared component data size."""
    if marker not in _SUPPORTED_SOF:
        message = f"JPEG uses unsupported SOF marker 0xFF{marker:02X}."
        raise RasterFormatError(message)
    if size < _SOF_HEADER.size:
        message = "JPEG has a truncated SOF segment."
        raise RasterFormatError(message)

    header = read_exact(stream, _SOF_HEADER.size, field="JPEG SOF header")
    precision, height, width, components = _SOF_HEADER.unpack(header)
    if precision != _SUPPORTED_PRECISION:
        message = f"JPEG has unsupported sample precision {precision}; expected {_SUPPORTED_PRECISION}."
        raise RasterFormatError(message)
    if components not in {1, 3}:
        message = f"JPEG has unsupported component count {components}; expected 1 or 3."
        raise RasterFormatError(message)
    if size != _SOF_HEADER.size + 3 * components:
        message = "JPEG has inconsistent SOF component metadata."
        raise RasterFormatError(message)
    read_exact(stream, 3 * components, field="JPEG SOF components")

    if components == 1:
        return _EncodedHeader((height, width), np.dtype(np.uint8), None)
    return _EncodedHeader((height, width, components), np.dtype(np.uint8), "rgb")


def inspect_jpeg_header(path: Path) -> _EncodedHeader:
    """Inspect JPEG frame metadata without decoding pixels or retaining ancillary data."""
    with path.open("rb", buffering=HEADER_BUFFER_SIZE) as stream:
        if read_exact(stream, 2, field="JPEG SOI") != b"\xff\xd8":
            message = "File does not contain a JPEG SOI marker."
            raise RasterFormatError(message)
        while True:
            marker = _next_marker(stream)
            if marker in _STANDALONE_MARKERS:
                continue
            if marker in {0xD8, 0xD9, 0xDA}:
                message = f"JPEG reached marker 0xFF{marker:02X} before a supported SOF marker."
                raise RasterFormatError(message)

            length = int.from_bytes(read_exact(stream, _SEGMENT_LENGTH_BYTES, field="JPEG segment length"), "big")
            if length < _SEGMENT_LENGTH_BYTES:
                message = f"JPEG has invalid segment length {length} at marker 0xFF{marker:02X}."
                raise RasterFormatError(message)
            payload_size = length - _SEGMENT_LENGTH_BYTES
            if marker in _ALL_SOF:
                return _read_sof(stream, marker, payload_size)
            stream.seek(payload_size, 1)


def read_jpeg(path: ArtifactFile, /, *, identity: SourceIdentity) -> LazyRaster:
    """Read JPEG pixels as one delayed whole-frame task.

    Metadata inspection is eager and skips ancillary payloads; pixel decoding is lazy. Computing
    any selection decodes the complete JPEG frame. EXIF orientation is not
    applied implicitly.

    Parameters
    ----------
    path
        Validated regular JPEG file. Its byte signature and header are
        validated here; file names and extensions remain reader concerns.
    identity
        Reader and artifact identity added to inspection and delayed decoding failures.

    Returns
    -------
    LazyRaster
        One whole-frame Dask source chunk in exact decoder axis order; three
        components declare RGB samples.

    Raises
    ------
    RasterFormatError
        If the header is malformed or describes an unsupported JPEG.
    OSError
        If the file cannot be read.

    Notes
    -----
    Inspection and decoding failures keep their type and gain a note naming ``identity``
    and ``path``.
    """
    with reading(identity, path):
        header = inspect_jpeg_header(path)
    return encoded_result(path, "jpeg", header, identity=identity)
