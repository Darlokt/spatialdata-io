"""Inspect PNG headers and read PNG pixels as one delayed whole-frame task.

A PNG starts with an 8-byte signature and an ``IHDR`` chunk (width, height, bit
depth, color type, interlace), followed by chunks up to the first ``IDAT``::

    signature | IHDR | [PLTE] [tRNS] [ancillary ...] | IDAT ... | IEND

Inspection reads only those headers, skipping ancillary payloads, and derives
the decoded shape, dtype and declared sample colours. One sample per pixel
decodes to ``(y, x)``, several to ``(y, x, s)`` with an interleaved samples axis
``s``. 16-bit images decode to uint16, all others to uint8. Unknown critical
chunks are rejected.

The colour type declares the samples; palette entries are RGB triples, and a
``tRNS`` chunk adds an alpha sample::

    colour type          samples (without / with tRNS)    color
    0 grayscale          gray / gray, alpha               None
    2 RGB                R, G, B / R, G, B, A             "rgb" / "rgba"
    3 palette            R, G, B / R, G, B, A             "rgb" / "rgba"
    4 grayscale + alpha  gray, alpha                      None
    6 RGB + alpha        R, G, B, A                       "rgba"

See the PNG specification: https://www.w3.org/TR/png/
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
    from spatialdata_io.readers._utils.image.raster import LazyRaster, SampleColor
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_CHUNK_HEADER = struct.Struct(">I4s")
_IHDR = struct.Struct(">IIBBBBB")
_GRAYSCALE = 0
_RGB = 2
_INDEXED = 3
_GRAYSCALE_ALPHA = 4
_RGBA = 6
_UINT16_DEPTH = 16
_VALID_DEPTHS = {
    _GRAYSCALE: frozenset({1, 2, 4, 8, _UINT16_DEPTH}),
    _RGB: frozenset({8, _UINT16_DEPTH}),
    _INDEXED: frozenset({1, 2, 4, 8}),
    _GRAYSCALE_ALPHA: frozenset({8, _UINT16_DEPTH}),
    _RGBA: frozenset({8, _UINT16_DEPTH}),
}
_BASE_CHANNELS = {_GRAYSCALE: 1, _RGB: 3, _INDEXED: 3, _GRAYSCALE_ALPHA: 2, _RGBA: 4}


def _read_ihdr(stream: BinaryIO) -> tuple[int, int, int, int]:
    """Validate the PNG signature and image header before scanning optional chunks."""
    if read_exact(stream, len(_PNG_SIGNATURE), field="PNG signature") != _PNG_SIGNATURE:
        message = "File does not contain a PNG signature."
        raise RasterFormatError(message)
    header = read_exact(stream, _CHUNK_HEADER.size, field="PNG IHDR chunk header")
    length, name = _CHUNK_HEADER.unpack(header)
    if name != b"IHDR":
        message = "PNG does not start with an IHDR chunk."
        raise RasterFormatError(message)
    if length != _IHDR.size:
        message = f"PNG has an invalid IHDR chunk length {length}."
        raise RasterFormatError(message)

    payload = read_exact(stream, length, field="PNG IHDR payload")
    width, height, bit_depth, color_type, compression, filtering, interlace = _IHDR.unpack(payload)
    if compression != 0 or filtering != 0 or interlace not in {0, 1}:
        message = "PNG uses unsupported IHDR methods."
        raise RasterFormatError(message)
    if bit_depth not in _VALID_DEPTHS.get(color_type, ()):
        message = f"PNG has unsupported color type {color_type} and bit depth {bit_depth}."
        raise RasterFormatError(message)
    return width, height, bit_depth, color_type


def _next_chunk(stream: BinaryIO) -> tuple[int, bytes]:
    """Consume the previous CRC and read the next chunk header after IHDR."""
    read_exact(stream, 4, field="PNG chunk CRC")
    header = read_exact(stream, _CHUNK_HEADER.size, field="PNG chunk header")
    length, name = _CHUNK_HEADER.unpack(header)
    if not name.isalpha():
        message = f"PNG contains an invalid chunk type {name!r}."
        raise RasterFormatError(message)
    if name[2] & 0x20:
        message = "PNG contains a chunk with a lowercase reserved type byte."
        raise RasterFormatError(message)
    if name == b"IHDR":
        message = "PNG contains more than one IHDR chunk."
        raise RasterFormatError(message)
    if name == b"IEND":
        message = "PNG ended before its first IDAT chunk."
        raise RasterFormatError(message)
    return length, name


def _validate_transparency(color_type: int, length: int, palette_entries: int) -> None:
    """Require one transparent sample value or at most one alpha byte per palette entry."""
    if color_type == _INDEXED:
        valid = 0 < length <= palette_entries
    else:
        valid = length == {_GRAYSCALE: 2, _RGB: 6}.get(color_type)
    if not valid:
        message = f"PNG has invalid tRNS length {length} for color type {color_type}."
        raise RasterFormatError(message)


def _has_transparency(stream: BinaryIO, color_type: int, bit_depth: int) -> bool:
    """Validate palette and transparency declarations up to the first image data chunk."""
    palette_entries = 0
    transparent = False
    while True:
        length, name = _next_chunk(stream)
        if name == b"IDAT":
            if color_type == _INDEXED and not palette_entries:
                message = "Indexed PNG has no PLTE chunk before image data."
                raise RasterFormatError(message)
            return transparent
        if name == b"PLTE":
            entries, remainder = divmod(length, 3)
            if (
                color_type in {_GRAYSCALE, _GRAYSCALE_ALPHA}
                or palette_entries
                or remainder
                or not 1 <= entries <= min(256, 2**bit_depth)
            ):
                message = f"PNG has an invalid PLTE chunk length {length}."
                raise RasterFormatError(message)
            palette_entries = entries
        elif name == b"tRNS":
            if transparent:
                message = "PNG contains more than one tRNS chunk."
                raise RasterFormatError(message)
            _validate_transparency(color_type, length, palette_entries)
            transparent = True
        elif not name[0] & 0x20:
            message = f"PNG contains unsupported critical chunk {name!r}."
            raise RasterFormatError(message)
        stream.seek(length, 1)


def inspect_png_header(path: Path) -> _EncodedHeader:
    """Predict the expanded sample layout without decoding pixels or checking CRCs."""
    with path.open("rb", buffering=HEADER_BUFFER_SIZE) as stream:
        width, height, bit_depth, color_type = _read_ihdr(stream)
        transparent = _has_transparency(stream, color_type, bit_depth)

    channels = _BASE_CHANNELS[color_type] + transparent
    shape = (height, width) if channels == 1 else (height, width, channels)
    color: SampleColor | None = None
    if color_type in {_RGB, _INDEXED, _RGBA}:
        color = "rgba" if color_type == _RGBA or transparent else "rgb"
    dtype = np.dtype(np.uint16 if bit_depth == _UINT16_DEPTH else np.uint8)
    return _EncodedHeader(shape, dtype, color)


def read_png(path: ArtifactFile, /, *, identity: SourceIdentity) -> LazyRaster:
    """Read PNG pixels as one delayed whole-frame task.

    Metadata inspection is eager and skips ancillary payloads; pixel decoding is lazy. Computing
    any selection decodes the complete PNG frame because PNG is not a tiled
    source format at this boundary.

    Parameters
    ----------
    path
        Validated regular PNG file. Its byte signature and header are
        validated here; file names and extensions remain reader concerns.
    identity
        Reader and artifact identity added to inspection and delayed decoding failures.

    Returns
    -------
    LazyRaster
        One whole-frame Dask source chunk in exact decoder axis order, with
        the sample colours its colour type declares.

    Raises
    ------
    RasterFormatError
        If the header is malformed or describes an unsupported PNG.
    OSError
        If the file cannot be read.

    Notes
    -----
    Inspection and decoding failures keep their type and gain a note naming ``identity``
    and ``path``.
    """
    with reading(identity, path):
        header = inspect_png_header(path)
    return encoded_result(path, "png", header, identity=identity)
