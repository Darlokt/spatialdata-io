"""Read an inspected local Zarr array as lazy, native logical chunks.

The reader supplies a canonical directory or ZIP, array key, storage format,
shape, logical chunk size and dtype after inspecting its vendor metadata.
Building the Dask graph reads no samples. A selected task opens the store
read-only, requests its storage-order slice, checks the returned shape and
dtype, and closes the store before returning the NumPy chunk.

Directory reads apply path containment when a metadata, chunk or shard key
is requested. Absent chunks retain the array's Zarr fill semantics. ZIP
tasks reopen the central directory and can read byte ranges within stored
members. The calling reader owns the axes, coordinate transforms and choice
of SpatialData model.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal, override

import dask.array as da
import numpy as np
import zarr
from dask.base import tokenize
from zarr.storage import LocalStore, ZipStore

from spatialdata_io.readers._utils.errors import RasterFormatError, ReaderFormatError, add_reader_context

if TYPE_CHECKING:
    from collections.abc import Iterable

    from numpy.typing import NDArray
    from zarr.abc.store import ByteRequest
    from zarr.core.buffer import Buffer, BufferPrototype

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.paths import ArtifactDirectory, ArtifactFile, PathPolicy


@dataclass(frozen=True, slots=True)
class ZarrArraySource:
    """Closed metadata of one inspected array in a local directory or ZIP store.

    Parameters
    ----------
    path
        Validated canonical path to the store.
    storage
        Store kind, independent of the canonical path's suffix.
    key
        Exact array path within the store. The empty string selects a root array.
    zarr_format
        Zarr storage format version, either 2 or 3.
    shape, chunks, dtype
        Array extent, logical chunk size, and dtype in storage order.
        For sharded arrays, use the inner chunk sizes.
    path_policy
        Under ``"strict"``, directory members must resolve inside the store.
        ``"relaxed"`` allows symlinks to external targets. All keys must still
        be relative to the store.
    """

    path: ArtifactDirectory | ArtifactFile
    storage: Literal["directory", "zip"]
    key: str
    zarr_format: Literal[2, 3]
    shape: tuple[int, ...]
    chunks: tuple[int, ...]
    dtype: np.dtype[np.generic]
    path_policy: PathPolicy = "strict"

    @property
    def ndim(self) -> int:
        """Return the array rank required by Dask."""
        return len(self.shape)


class _ContainedLocalStore(LocalStore):
    """Validate metadata and pixel keys when the decoder requests them."""

    def __init__(self, path: Path, *, path_policy: PathPolicy, context: ReaderErrorContext) -> None:
        """Open a read-only local store with the reader's key containment policy."""
        super().__init__(path, read_only=True)
        self._path_policy = path_policy
        self._context = context

    def _checked_key(self, key: str) -> str:
        """Reject unsafe key syntax and enforce target containment in strict mode."""
        relative = Path(key)
        if relative.anchor or ".." in relative.parts or "\\" in key:
            raise ReaderFormatError(
                context=self._context, path=self.root, found=repr(key), expected="a relative Zarr storage key"
            )
        if self._path_policy == "relaxed":
            return key
        path = self.root / relative
        # A missing chunk or shard is a normal Zarr fill. Resolve any symlinks
        # in its prefix without requiring the final key to exist.
        target = path.resolve()
        if not target.is_relative_to(self.root):
            raise ReaderFormatError(
                context=self._context,
                path=path,
                found=f"a Zarr member resolving outside the store to {str(target)!r}",
                expected=f"a path contained by Zarr store {str(self.root)!r}",
            )
        return target.relative_to(self.root).as_posix()

    @override
    async def get(
        self,
        key: str,
        prototype: BufferPrototype | None = None,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        """Read a single checked key through Zarr's asynchronous interface."""
        return await super().get(self._checked_key(key), prototype, byte_range)

    @override
    def get_sync(
        self,
        key: str,
        *,
        prototype: BufferPrototype | None = None,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        """Read a single checked key through Zarr's synchronous interface."""
        return super().get_sync(self._checked_key(key), prototype=prototype, byte_range=byte_range)

    @override
    async def get_partial_values(
        self, prototype: BufferPrototype, key_ranges: Iterable[tuple[str, ByteRequest | None]]
    ) -> list[Buffer | None]:
        """Read the requested byte ranges after checking their storage keys."""
        return await super().get_partial_values(
            prototype, ((self._checked_key(key), byte_range) for key, byte_range in key_ranges)
        )


def _read_selection(
    source: ZarrArraySource, selection: tuple[slice, ...], *, context: ReaderErrorContext
) -> NDArray[np.generic]:
    """Open a task-owned store and verify one decoded chunk against inspection metadata."""
    expected_shape = tuple(part.stop - part.start for part in selection)
    if 0 in expected_shape:
        return np.empty(expected_shape, dtype=source.dtype)

    try:
        store = (
            ZipStore(source.path, mode="r")
            if source.storage == "zip"
            else _ContainedLocalStore(source.path, path_policy=source.path_policy, context=context)
        )
        with store:
            array = zarr.open_array(store=store, path=source.key, mode="r", zarr_format=source.zarr_format)
            result = np.asarray(array[selection])
    except Exception as error:
        error.add_note(f"Zarr array {source.key!r}, selection {selection}.")
        add_reader_context(error, context=context, path=source.path)
        raise

    if result.shape != expected_shape or result.dtype != source.dtype:
        message = (
            f"{context.describe(path=source.path)}. Zarr array {source.key!r}, selection {selection}. "
            f"Expected chunk shape {expected_shape} and dtype {source.dtype}, "
            f"found shape {result.shape} and dtype {result.dtype}."
        )
        raise RasterFormatError(message)
    return result


def read_zarr(source: ZarrArraySource, *, context: ReaderErrorContext) -> da.Array:
    """Construct a lazy, storage-order Dask array from inspected Zarr metadata.

    Parameters
    ----------
    source
        Selected array metadata from the reader's already validated local store.
    context
        Reader and artifact identity used in delayed read errors.

    Returns
    -------
    dask.array.Array
        The stored array with one source task per logical chunk. Each task
        opens its store read-only and closes it before returning.

    Notes
    -----
    A ZIP task reads the archive's central directory when it opens the store.
    Bounded byte-range reads from sharded ZIP arrays require uncompressed,
    unencrypted ZIP members. Chunk-internal codecs still apply.
    """
    return da.from_array(
        source,
        chunks=source.chunks,
        name=f"zarr-raster-{tokenize(source, context)}",
        getitem=partial(_read_selection, context=context),
        meta=np.empty((0,) * source.ndim, dtype=source.dtype),
    )
