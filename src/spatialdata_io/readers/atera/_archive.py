"""Own each Atera ZIP for the duration of one eager read or delayed task.

The native arrays use lossless Zarr v2 compression. A missing chunk with null
fill has undefined contents. Request strict chunk reads on those arrays only.
Honor declared fill values, including implicit zero chunks. Allow lossless
byte compressors and the variable-length UTF-8 filter. Some native annotation
arrays encode only the actual items in the last UTF-8 chunk. Decode that edge
directly and check its length. All other chunks follow the Zarr decoder's
normal shape checks.

References
----------
- `Zarr v2 chunks <https://zarr-specs.readthedocs.io/en/latest/v2/v2.0.html#chunks>`_
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, cast
from zipfile import BadZipFile

import numpy as np
import zarr
from zarr.core.metadata.v2 import ArrayV2Metadata
from zarr.core.sync import sync
from zarr.errors import ChunkNotFoundError, GroupNotFoundError
from zarr.storage import ZipStore

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError, add_reader_context
from spatialdata_io.readers.atera._version import store_version

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from numpy.typing import NDArray
    from zarr.abc.numcodec import Numcodec
    from zarr.core.metadata import ArrayMetadata

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


# Restrict decoding to lossless byte compressors and the native string filter.
# A codec registered in the environment can deserialize arbitrary Python objects.
_BYTE_COMPRESSORS = frozenset({"blosc", "bz2", "gzip", "lz4", "lzma", "zlib", "zstd"})


@contextmanager
def open_group(
    artifact: ArtifactFile,
    *,
    path: str | None = None,
    version: str | Callable[[zarr.Group, ArtifactFile], str] = store_version,
) -> Generator[tuple[zarr.Group, str]]:
    """Bind the root version once, or reuse it when a task opens a subgroup.

    The group and its arrays are borrowed until the context exits. Each
    lazy task reopens its own subgroup by path using the version detected
    at discovery.
    """
    context = ReaderErrorContext("atera", artifact.name, version if isinstance(version, str) else None)
    try:
        # Zarr 3.2 cannot close a ZIP whose initial open failed.
        with sync(ZipStore.open(artifact, mode="r")) as store:
            root = zarr.open_group(store, mode="r", path=path, zarr_format=2, use_consolidated=False)
            detected = version if isinstance(version, str) else version(root, artifact)
            context = ReaderErrorContext("atera", artifact.name, detected)
            yield root, detected
    except ChunkNotFoundError as error:
        raise ReaderFormatError(
            context=context,
            path=artifact,
            expected="all selected chunks with undefined fill to exist",
            found=str(error),
        ) from error
    except (BadZipFile, GroupNotFoundError) as error:
        raise ReaderFormatError(
            context=context, path=artifact, expected="a ZIP containing a native Zarr v2 group", found=str(error)
        ) from error
    except (ValueError, KeyError, OSError) as error:
        add_reader_context(error, context=context, path=artifact)
        raise


def validate_codecs(node: zarr.Array[ArrayMetadata]) -> None:
    """Accept numerical and UTF-8 array codecs used by the native v2 stores."""
    metadata = node.metadata
    if isinstance(metadata, ArrayV2Metadata):
        compressor = metadata.compressor
        filters = tuple(codec.codec_id for codec in metadata.filters or ())
        if (compressor is None or compressor.codec_id in _BYTE_COMPRESSORS) and filters in ((), ("vlen-utf8",)):
            return
    raise ReaderFormatError(
        context=ReaderErrorContext("atera", node.path),
        expected="a Zarr v2 numeric or vlen-utf8 array with supported lossless byte compression",
        found="unsupported array encoding",
    )


def array(group: zarr.Group, name: str) -> zarr.Array[ArrayMetadata]:
    """Resolve a required array and its storage encoding before decoding values."""
    node = group.get(name)
    if not isinstance(node, zarr.Array):
        raise ReaderFormatError(
            context=ReaderErrorContext("atera", f"{group.path}/{name}"),
            expected="a native array",
            found=type(node).__name__,
        )
    return checked_array(node)


def checked_array(node: zarr.Array[ArrayMetadata]) -> zarr.Array[ArrayMetadata]:
    """Require stored chunks when the array declares no fill value."""
    validate_codecs(node)
    if node.metadata.fill_value is None:
        # Zarr overloads require a concrete array type even after the metadata check.
        return cast("zarr.Array[ArrayV2Metadata]", node).with_config({"read_missing_chunks": False})
    return node


def group_at(group: zarr.Group, name: str) -> zarr.Group:
    """Resolve a required native subgroup."""
    node = group.get(name)
    if not isinstance(node, zarr.Group):
        raise ReaderFormatError(
            context=ReaderErrorContext("atera", f"{group.path}/{name}"),
            expected="a native group",
            found=type(node).__name__,
        )
    return node


def matrix_error(artifact: ArtifactFile, *, found: str, expected: str) -> ReaderFormatError:
    """Identify the matrix archive and its invalid field or encoding."""
    return ReaderFormatError(
        context=ReaderErrorContext("atera", artifact.name), path=artifact, found=found, expected=expected
    )


def _read_utf8(node: zarr.Array[ArrayMetadata], metadata: ArrayV2Metadata, utf8: Numcodec) -> NDArray[np.generic]:
    """Read variable-length text, including the shortened final chunk written by early exports."""
    size, chunk = node.shape[0], node.chunks[0]
    edge = size % chunk
    if not edge:
        return np.asarray(node[:])

    # Older Atera stores write only the actual items in the last vlen-UTF8
    # chunk. Zarr reshapes the decoded chunk to its nominal size. Handle the
    # one physical edge directly, without patching the codec or reopening ZIP.
    tail_index = size // chunk
    chunk_path = node.store_path / metadata.encode_chunk_key((tail_index,))
    encoded = sync(chunk_path.get())
    if encoded is None:
        return np.asarray(node[:])

    raw = encoded.to_bytes()
    codec = metadata.compressor
    data = np.asarray(utf8.decode(codec.decode(raw) if codec is not None else raw))
    if data.shape not in {(edge,), (chunk,)}:
        message = f"{node.path} trailing chunk has {data.shape} items; expected {(edge,)} or {(chunk,)}."
        raise ValueError(message)

    tail = data[:edge]
    if tail_index == 0:
        return tail
    return np.concatenate((np.asarray(node[: tail_index * chunk]).astype(object), tail))


def array_values(node: zarr.Array[ArrayMetadata], artifact: ArtifactFile) -> NDArray[np.generic]:
    """Decode a native annotation array with contextual errors and vlen-UTF8 edge support."""
    try:
        metadata = node.metadata
        if isinstance(metadata, ArrayV2Metadata) and node.ndim == 1:
            filters = metadata.filters or ()
            if len(filters) == 1 and filters[0].codec_id == "vlen-utf8":
                return _read_utf8(node, metadata, filters[0])
        return np.asarray(node[:])
    except ChunkNotFoundError:
        raise
    except (RuntimeError, ValueError) as error:
        raise matrix_error(
            artifact, found=f"{node.path}: {error}", expected="decodable native annotation chunks"
        ) from error
