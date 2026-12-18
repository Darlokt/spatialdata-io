"""Read an inspected local Zarr array as lazy, native logical chunks.

The reader supplies a canonical directory or ZIP, array key, storage format,
shape, logical chunk size and dtype after inspecting its vendor metadata.
Building the Dask graph reads no samples. A selected task opens the store
read-only, requests its storage-order slice, checks the returned shape and
dtype, and closes the store before returning the NumPy chunk.

Directory reads apply path containment when a metadata, chunk or shard key
is requested. Absent chunks retain the declared Zarr fill value. A
missing v2 chunk with null fill has undefined contents and fails only when
its selection is read. ZIP tasks reopen the central directory and can read
byte ranges within stored members. The calling reader owns the axes, coordinate transforms and choice
of SpatialData model.

References
----------
- `Zarr v2 chunks <https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html#chunks>`_
"""

from __future__ import annotations

import stat
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal, override

import dask.array as da
import numpy as np
import zarr
from dask.base import tokenize
from zarr.core.metadata.v2 import ArrayV2Metadata
from zarr.errors import ChunkNotFoundError
from zarr.storage import LocalStore, ZipStore

from spatialdata_io.readers._utils.errors import RasterFormatError, ReaderFormatError, add_source_note
from spatialdata_io.readers._utils.paths.artifacts import DatasetRoot

if TYPE_CHECKING:
    from collections.abc import Iterable

    from numpy.typing import NDArray
    from zarr.abc.store import ByteRequest
    from zarr.core.buffer import Buffer, BufferPrototype

    from spatialdata_io.readers._utils.errors import SourceIdentity
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, PathPolicy


@dataclass(frozen=True, slots=True)
class ZarrArraySource:
    """Closed metadata of one inspected array in a local directory or ZIP store.

    Parameters
    ----------
    store
        A validated directory root with its path policy, or a ZIP artifact.
        The choice is independent of the path suffix.
    key
        Exact array path within the store. The empty string selects a root array.
    zarr_format
        Zarr storage format version, either 2 or 3.
    shape, chunks, dtype
        Array extent, logical chunk size, and dtype in storage order.
        For sharded arrays, use the inner chunk sizes.

    Notes
    -----
    Strict directory roots constrain members to the store. Relaxed roots allow
    links to external targets. Keys must always be relative. Only absent
    chunks have fill semantics. Dangling links and wrong file kinds raise.
    """

    store: DatasetRoot | ArtifactFile
    key: str
    zarr_format: Literal[2, 3]
    shape: tuple[int, ...]
    chunks: tuple[int, ...]
    dtype: np.dtype[np.generic]

    @property
    def ndim(self) -> int:
        """Return the array rank required by Dask."""
        return len(self.shape)


class _ContainedLocalStore(LocalStore):
    """Apply the reader's path policy to each local Zarr key at read time.

    A missing chunk may represent fill data. A dangling symlink or an
    existing entry of the wrong kind must fail even when fill is allowed.
    Lazy reads repeat these checks because files can change after discovery.
    """

    def __init__(self, path: Path, *, path_policy: PathPolicy) -> None:
        """Open a read-only local store with the reader's key containment policy."""
        super().__init__(path, read_only=True)
        self._path_policy = path_policy

    def _resolve_member(self, path: Path) -> Path:
        """Resolve the existing prefix, distinguishing fill from a malformed entry."""
        # LocalStore treats wrong kinds and broken links as missing chunks.
        # Locate the deepest present entry without following the last link,
        # then resolve it strictly before allowing a fill for an absent suffix.
        entry = path
        while True:
            try:
                mode = entry.lstat().st_mode
                break
            except FileNotFoundError:
                if entry == self.root:
                    raise
                entry = entry.parent

        try:
            target = entry.resolve(strict=True)
            if stat.S_ISLNK(mode):
                mode = target.stat().st_mode
        except FileNotFoundError as error:
            message = f"Expected an existing target. Found a dangling Zarr member {entry}."
            raise ReaderFormatError(message) from error

        if entry == path and not stat.S_ISREG(mode):
            message = f"Expected a regular file. Found a non-file Zarr member {path}."
            raise ReaderFormatError(message)
        if entry != path:
            target /= path.relative_to(entry)
        return target

    def _checked_key(self, key: str) -> str:
        """Reject unsafe key syntax and enforce target containment in strict mode."""
        relative = Path(key)
        if relative.anchor or ".." in relative.parts or "\\" in key:
            message = f"Expected a relative Zarr storage key. Found {key!r}."
            raise ReaderFormatError(message)
        path = self.root / relative
        target = self._resolve_member(path)
        if self._path_policy == "relaxed":
            return key
        if not target.is_relative_to(self.root):
            message = (
                f"Expected a path contained by Zarr store {str(self.root)!r}. "
                f"Found a Zarr member {path} resolving outside the store to {str(target)!r}."
            )
            raise ReaderFormatError(message)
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
    source: ZarrArraySource, selection: tuple[slice, ...], *, identity: SourceIdentity
) -> NDArray[np.generic]:
    """Open the selected directory or ZIP store for one chunk and close it on every exit.

    A missing Zarr v2 chunk with no fill value has no defined pixels.
    Require that chunk to exist. For all sources, check the returned shape
    and dtype against the metadata used to build the graph.
    """
    expected_shape = tuple(part.stop - part.start for part in selection)
    if 0 in expected_shape:
        return np.empty(expected_shape, dtype=source.dtype)

    location = source.store
    path = location.path if isinstance(location, DatasetRoot) else location
    try:
        store = (
            _ContainedLocalStore(path, path_policy=location.path_policy)
            if isinstance(location, DatasetRoot)
            else ZipStore(path, mode="r")
        )
        with store:
            array = zarr.open_array(store=store, path=source.key, mode="r", zarr_format=source.zarr_format)
            if isinstance(array.metadata, ArrayV2Metadata) and array.metadata.fill_value is None:
                array = array.with_config({"read_missing_chunks": False})
            result = np.asarray(array[selection])
    except ChunkNotFoundError as error:
        message = f"Expected stored chunks for {source.key!r} at {selection}. Found {error!s}."
        failure = ReaderFormatError(message)
        add_source_note(failure, identity, path)
        raise failure from error
    except Exception as error:
        error.add_note(f"Zarr array {source.key!r}, selection {selection}.")
        add_source_note(error, identity, path)
        raise

    if result.shape != expected_shape or result.dtype != source.dtype:
        message = (
            f"Zarr array {source.key!r}, selection {selection}. "
            f"Expected chunk shape {expected_shape} and dtype {source.dtype}, "
            f"found shape {result.shape} and dtype {result.dtype}."
        )
        failure = RasterFormatError(message)
        add_source_note(failure, identity, path)
        raise failure
    return result


def read_zarr(source: ZarrArraySource, *, identity: SourceIdentity) -> da.Array:
    """Construct a lazy, storage-order Dask array from inspected Zarr metadata.

    Parameters
    ----------
    source
        Selected array metadata from the reader's already validated local store.
    identity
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
        name=f"zarr-raster-{tokenize(source, identity)}",
        getitem=partial(_read_selection, identity=identity),
        meta=np.empty((0,) * source.ndim, dtype=source.dtype),
    )
