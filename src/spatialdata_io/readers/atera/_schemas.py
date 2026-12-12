"""Define Atera's native Zarr node, array and identifier contracts.

Validate physical box arrays and AnnData headers while the caller owns the
ZIP. Require the declared index and column order to identify each annotation
uniquely. Check categorical child encodings before decoding. The transcript
schema pairs native array widths and dtypes with the Arrow types used for
returned annotations.

Cells and molecule assignments store ``(prefix, suffix)`` uint32 pairs. In the
observed native layout, pack the prefix in the low word and the suffix in the
high word to match the table's signed int64 IDs. For example, ``(5, 1)``
becomes ``4294967301``. The pair of all-ones words is the unassigned-molecule
sentinel.

References
----------
- `10x Genomics, Cell segmentation Zarr output
  <https://www.10xgenomics.com/support/jp/software/atera-onboard-analysis/latest/analysis/output-zarr-cell>`_
- `10x Genomics, Transcript Zarr output
  <https://www.10xgenomics.com/support/cn/software/atera-onboard-analysis/latest/analysis/output-zarr-tx>`_
- `10x Genomics, Cell-feature matrix Zarr output
  <https://www.10xgenomics.com/support/jp/software/atera-onboard-analysis/latest/analysis/output-zarr-cfmatrix>`_
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers.atera._archive import array, group_at, matrix_error

if TYPE_CHECKING:
    import pyarrow as pa
    import zarr
    from numpy.typing import NDArray
    from zarr.core.metadata import ArrayMetadata

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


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


@dataclass(frozen=True, slots=True)
class FrameSource:
    """Declared order and index for one frame borrowed from an open matrix ZIP."""

    artifact: ArtifactFile
    group: zarr.Group
    identifier: str
    columns: tuple[str, ...]


def frame_source(root: zarr.Group, artifact: ArtifactFile, name: str, required: tuple[str, ...]) -> FrameSource:
    """Validate the annotation frame header and retain its declared column order."""
    group = group_at(root, name)
    header = group.attrs.get("column-order")
    encoding = anndata_encoding(group)
    if encoding != DATAFRAME_ENCODING or group.attrs.get("_index") != required[0]:
        raise matrix_error(
            artifact,
            found=f"{name} encoding {encoding!r}, index {group.attrs.get('_index')!r}",
            expected=f"AnnData encoding {DATAFRAME_ENCODING!r} and index {required[0]!r}",
        )
    if not isinstance(header, list) or not all(isinstance(item, str) and item for item in header):
        raise matrix_error(artifact, found=f"invalid {name} column-order", expected="a list of nonempty column names")

    columns = tuple(item for item in header if isinstance(item, str))
    if not set(required).issubset(columns) or len(set(columns)) != len(columns):
        raise matrix_error(
            artifact, found=f"missing or repeated {name} columns", expected=f"distinct columns including {required!r}"
        )
    return FrameSource(artifact, group, required[0], columns)


def validate_strings(values: pd.Index, artifact: ArtifactFile, name: str, *, unique: bool = True) -> None:
    """Require nonempty literal strings, optionally with unique values."""
    if not all(isinstance(value, str) and value for value in values) or (unique and values.has_duplicates):
        raise matrix_error(
            artifact, found=f"invalid {name} values", expected=f"{'unique ' if unique else ''}nonempty literal strings"
        )


def cell_index(values: pd.Series, artifact: ArtifactFile) -> pd.Index:
    """Check packed matrix cell identifiers for dtype, uniqueness and the reserved sentinel."""
    ids = pd.Index(values)
    if ids.dtype != np.dtype(np.int64) or ids.has_duplicates or -1 in ids:
        raise matrix_error(
            artifact, found="invalid obs cell_id", expected="unique packed int64 cell IDs without sentinel"
        )

    return ids


def category_arrays(
    node: zarr.Group, artifact: ArtifactFile
) -> tuple[zarr.Array[ArrayMetadata], zarr.Array[ArrayMetadata], bool]:
    """Require the native AnnData encoding on categorical children."""
    codes = array(node, "codes")
    categories = array(node, "categories")
    order = node.attrs.get("ordered")
    if (
        codes.ndim != 1
        or codes.dtype.kind not in "iu"
        or categories.ndim != 1
        or type(order) is not bool
        or anndata_encoding(codes) != ARRAY_ENCODING
        or anndata_encoding(categories) not in (STRING_ARRAY_ENCODING, ARRAY_ENCODING)
    ):
        raise matrix_error(
            artifact,
            found=f"invalid categorical encoding in {node.path}/codes or categories",
            expected="integer array codes, categories and order",
        )
    return codes, categories, order
