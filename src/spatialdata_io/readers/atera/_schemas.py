"""Define Atera's native Zarr node, array and identifier contracts.

Eager reads and delayed tasks own their read-only Zarr v2 ZIP while decoding
the required members. Check array codecs before decoding, accepting lossless
byte compression and the native variable-length UTF-8 filter. AnnData slot
attributes describe wire encodings such as ``encoding-type='csr_matrix'``
and ``encoding-version='0.1.0'``. The transcript schema declares native
numeric arrays and the Arrow types of returned annotations.

Cells and molecule assignments store ``(prefix, suffix)`` uint32 pairs.
Pack the prefix in the low word and the suffix in the high word to match
the table's signed int64 IDs. For example, ``(5, 1)`` becomes ``4294967301``.
The pair of all-ones words is the unassigned-molecule sentinel.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING
from zipfile import BadZipFile

import numpy as np
import zarr
from zarr.core.metadata.v2 import ArrayV2Metadata
from zarr.core.sync import sync
from zarr.errors import GroupNotFoundError
from zarr.storage import ZipStore

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError, add_reader_context

if TYPE_CHECKING:
    from collections.abc import Generator

    import pyarrow as pa
    from numpy.typing import NDArray
    from zarr.core.metadata import ArrayMetadata

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


# Restrict decoding to lossless byte compressors and the native string filter.
# A codec registered in the environment can deserialize arbitrary Python objects.
_BYTE_COMPRESSORS = frozenset({"blosc", "bz2", "gzip", "lz4", "lzma", "zlib", "zstd"})


@contextmanager
def open_group(artifact: ArtifactFile, *, path: str | None = None) -> Generator[zarr.Group]:
    """Own one read-only ZIP and open its root or a named group directly."""
    context = ReaderErrorContext("atera", artifact.name)
    try:
        # Zarr 3.2 cannot close a ZIP whose initial open failed.
        with sync(ZipStore.open(artifact, mode="r")) as store:
            root = zarr.open_group(store, mode="r", path=path, zarr_format=2, use_consolidated=False)
            yield root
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
    validate_codecs(node)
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


def cell_boxes(
    group: zarr.Group, count: int, *, artifact: ArtifactFile, context: ReaderErrorContext
) -> zarr.Array[ArrayMetadata]:
    """Resolve the packed float32 cell bounding boxes in physical XY order."""
    boxes = array(group, "bboxes")
    units = group.attrs.get("spatial_units")
    if units != "microns" or boxes.dtype != np.float32 or boxes.shape != (4 * count,):
        raise ReaderFormatError(
            context=context,
            path=artifact,
            expected="one flat float32 XY box in micrometres per cell",
            found=f"bboxes shape {boxes.shape}, dtype {boxes.dtype}, units {units!r}",
        )
    return boxes


def pack_ids(pairs: NDArray[np.uint32]) -> NDArray[np.int64]:
    """Interpret validated (prefix, suffix) uint32 columns as native signed cell IDs."""
    words = pairs[:, 1].astype(np.uint64)
    words <<= np.uint64(32)
    words |= pairs[:, 0]
    return words.view(np.int64)


# The native Atera transcript tile uses one row per molecule. All values in this
# declaration are numerical one- or multi-column Zarr arrays.
TRANSCRIPT_ARRAYS = (
    ("location", np.dtype(np.float32), 3),
    ("quality_score", np.dtype(np.float16), 1),
    ("codeword_identity", np.dtype(np.uint32), 1),
    ("cell_id", np.dtype(np.uint32), 2),
    ("overlaps_nucleus", np.dtype(np.uint8), 1),
)


def transcript_annotation_types() -> dict[str, pa.DataType]:
    """Return Arrow types for Atera point annotations other than the categorical feature."""
    import pyarrow as pa  # noqa: PLC0415 - Only transcript reads need Arrow annotations.

    return {
        "qv": pa.float32(),
        "codeword": pa.uint32(),
        "feature_index": pa.uint32(),
        "cell_id": pa.int64(),
        "overlaps_nucleus": pa.bool_(),
    }


TABLE_OBS_REQUIRED = ("barcode", "cell_id")
TABLE_VAR_REQUIRED = ("feature_id", "feature_name", "feature_type")
CONTROL_FEATURE_TYPES = frozenset(
    {
        "Deprecated Codeword",
        "Genomic Control",
        "Negative Control Codeword",
        "Negative Control Probe",
        "Unassigned Codeword",
    }
)
TABLE_CENTROIDS = ("centroid_column", "centroid_row")
TABLE_OBS_RESERVED = ("region", "label_id")

ANNDATA_ENCODING = ("anndata", "0.1.0")
DATAFRAME_ENCODING = ("dataframe", "0.2.0")
ARRAY_ENCODING = ("array", "0.2.0")
STRING_ARRAY_ENCODING = ("string-array", "0.2.0")
CATEGORICAL_ENCODING = ("categorical", "0.2.0")
MAPPING_ENCODING = ("dict", "0.1.0")
CSR_ENCODING = ("csr_matrix", "0.1.0")
CSC_ENCODING = ("csc_matrix", "0.1.0")


def anndata_encoding(node: zarr.Array[ArrayMetadata] | zarr.Group) -> tuple[object, object]:
    """Return the declared AnnData encoding kind and wire version."""
    return node.attrs.get("encoding-type"), node.attrs.get("encoding-version")
