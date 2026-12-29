"""Build the one-task Dask graph shared by the PNG and JPEG readers.

Neither codec offers bounded spatial selection here, so the whole frame is one
chunk whose task memory-maps the file, decodes it with ``imagecodecs`` and
checks the result against the inspected shape and dtype.
"""

from __future__ import annotations

import mmap
from dataclasses import dataclass
from functools import partial
from math import prod
from typing import TYPE_CHECKING

import imagecodecs
import numpy as np
from dask.array.core import Array
from dask.base import tokenize

from spatialdata_io.readers._utils.errors import RasterFormatError, add_source_note
from spatialdata_io.readers._utils.image.raster import LazyRaster

if TYPE_CHECKING:
    from typing import BinaryIO, Literal

    from numpy.typing import NDArray

    from spatialdata_io.readers._utils.errors import SourceIdentity
    from spatialdata_io.readers._utils.image.raster import SampleColor
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


# Limit read-ahead when skipping large metadata segments between small header fields.
HEADER_BUFFER_SIZE = 4096


@dataclass(frozen=True, slots=True)
class _EncodedHeader:
    """Private decoder output facts established by bounded inspection."""

    shape: tuple[int, int] | tuple[int, int, int]
    dtype: np.dtype[np.generic]
    color: SampleColor | None

    def __post_init__(self) -> None:
        """Reject invalid dimensions before constructing a lazy array."""
        if min(self.shape) <= 0:
            message = f"Encoded raster dimensions must be positive; found {self.shape}."
            raise RasterFormatError(message)
        if prod(self.shape) * self.dtype.itemsize > np.iinfo(np.intp).max:
            message = f"Decoded raster allocation overflows platform address space: {self.shape}, {self.dtype}."
            raise RasterFormatError(message)

    @property
    def axes(self) -> tuple[str, ...]:
        """Both decoders return YX with an optional trailing samples axis."""
        return ("y", "x", "s")[: len(self.shape)]


def read_exact(stream: BinaryIO, size: int, /, *, field: str) -> bytes:
    """Read one fixed-size header field and identify it on truncation."""
    data = stream.read(size)
    if len(data) != size:
        message = f"Truncated {field}."
        raise RasterFormatError(message)
    return data


def _decode_encoded(
    path: ArtifactFile, codec: Literal["png", "jpeg"], header: _EncodedHeader, identity: SourceIdentity
) -> NDArray[np.generic]:
    """Decode one PNG or JPEG file and check it against the inspected shape and dtype."""
    try:
        with (
            path.open("rb") as stream,
            mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as encoded,
        ):
            result = imagecodecs.png_decode(encoded) if codec == "png" else imagecodecs.jpeg8_decode(encoded)
    except Exception as error:
        error.add_note(f"Failed to decode {codec.upper()} source.")
        add_source_note(error, identity, path)
        raise

    if result.shape != header.shape or result.dtype != header.dtype:
        message = (
            f"Decoded {codec.upper()} result does not match "
            "inspected metadata: "
            f"expected shape={header.shape}, dtype={header.dtype}; "
            f"got shape={result.shape}, dtype={result.dtype}."
        )
        error = RasterFormatError(message)
        add_source_note(error, identity, path)
        raise error
    return result


def encoded_result(
    path: ArtifactFile, codec: Literal["png", "jpeg"], metadata: _EncodedHeader, *, identity: SourceIdentity
) -> LazyRaster:
    """Construct a one-task lazy array for a previously inspected encoded image."""
    name = f"spatialdata-io-{codec}-{tokenize(path, codec, metadata, identity)}"
    key = (name, *(0 for _ in metadata.shape))
    # A bare codec string in a tuple task can refer to a key in another Dask graph.
    decode = partial(_decode_encoded, path, codec)
    graph = {key: (decode, metadata, identity)}
    chunks = tuple((size,) for size in metadata.shape)
    meta = np.empty((0,) * len(metadata.shape), dtype=metadata.dtype)
    data = Array(graph, name, chunks, dtype=metadata.dtype, meta=meta)
    return LazyRaster(data=data, axes=metadata.axes, path=path, color=metadata.color)
