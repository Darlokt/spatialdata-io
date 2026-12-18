"""Visium HD tabular contracts for positions, barcodes and feature identity.

Every bin size has one ``spatial/tissue_positions.parquet`` with one row per
grid square, including squares outside the tissue and without counts::

    column              Arrow type  meaning
    barcode             string      s_<size:03d>um_<row:05d>_<col:05d>-1
    in_tissue           uint8       0 or 1, the tissue mask
    array_row           uint32      bin row on the grid of that size
    array_col           uint32      bin column on the grid of that size
    pxl_row_in_fullres  float64     image y of the bin, full-resolution pixels
    pxl_col_in_fullres  float64     image x of the bin, full-resolution pixels

Space Ranger 4.0 and later also write ``barcode_mappings.parquet``, one row per
2 µm square, assigning it to a segmented cell::

    column        Arrow type  meaning
    square_002um  string      the 2 µm barcode
    cell_id       string      cellid_<id:09d>-1, null outside cells
    in_cell       bool        the square lies in a cell
    in_nucleus    bool        the square lies in that cell's nucleus

Further ``square_XXXum`` columns name the coarser bins of the same square and
are not read. Named fields may appear in any order beside extra columns;
duplicate column names are rejected. Values must be nonnull (``cell_id``
exactly where ``in_cell`` holds), pixel positions finite, and a nucleus square
must lie in a cell.

Open each Parquet source within its schema check and leave projection and
batch sizes to the consuming reader. Validate matrix barcodes in bounded
slices. Only matrix-to-position alignment needs to keep the decoded sites.
Nucleus aggregation matches the original barcodes directly.

References
----------
- `10x Genomics, Space Ranger spatial outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
- `10x Genomics, Space Ranger feature-barcode matrices
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/space-ranger-feature-barcode-matrices>`_
- `10x Genomics, Space Ranger segmented outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/segmented-outputs>`_
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from spatialdata_io.readers._utils.errors import ReaderFormatError

if TYPE_CHECKING:
    from collections.abc import Generator

    from numpy.typing import NDArray

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

POSITIONS_SCHEMA = pa.schema(
    [
        pa.field("barcode", pa.string(), nullable=False),
        pa.field("in_tissue", pa.uint8(), nullable=False),
        pa.field("array_row", pa.uint32(), nullable=False),
        pa.field("array_col", pa.uint32(), nullable=False),
        pa.field("pxl_row_in_fullres", pa.float64(), nullable=False),
        pa.field("pxl_col_in_fullres", pa.float64(), nullable=False),
    ]
)
MAPPINGS_SCHEMA = pa.schema(
    [
        pa.field("square_002um", pa.string(), nullable=False),
        pa.field("cell_id", pa.string()),
        pa.field("in_cell", pa.bool_(), nullable=False),
        pa.field("in_nucleus", pa.bool_(), nullable=False),
    ]
)
NUCLEUS_FEATURE_COLUMNS = ("gene_ids", "genome", "feature_types")
MAX_CELL_ID = 999_999_999


def _validate_probe_annotations(obs: pd.DataFrame, var: pd.DataFrame) -> None:
    """Require aligned boolean flags and an unambiguous identity for every probe."""
    for frame, field in ((obs, "filtered_barcodes"), (var, "filtered_probes")):
        if field not in frame or not pd.api.types.is_bool_dtype(frame[field].dtype) or frame[field].isna().any():
            message = f"Expected nonnull boolean {field} flags. Found missing, null or non-boolean {field}."
            raise ReaderFormatError(message)

    if "probe_ids" not in var:
        message = "Expected separate probe IDs and gene IDs. Found missing probe or gene IDs."
        raise ReaderFormatError(message)
    probes = var["probe_ids"]
    if probes.isna().any() or probes.eq("").any() or probes.duplicated().any():
        message = "Expected nonempty unique probe IDs. Found null, empty or duplicate probe IDs."
        raise ReaderFormatError(message)
    if "probe_name" in var:
        message = (
            "Expected probe names in matrix/features/name. "
            "Found feature annotation 'probe_name' conflicts with the stored probe names."
        )
        raise ReaderFormatError(message)


def bin_instance_ids(count: int) -> NDArray[np.uint32]:
    """Generate one uint32 row ID per selected bin, reserving zero for label background."""
    if count > np.iinfo(np.uint32).max:
        message = "The number of bin instances exceeds uint32 label capacity."
        raise ValueError(message)
    return np.arange(1, count + 1, dtype=np.uint32)


def parse_cell_barcodes(names: pd.Index[str]) -> NDArray[np.uint32]:
    """Decode canonical positive cell barcodes without accepting alternate spellings."""
    valid = names.str.fullmatch(r"cellid_[0-9]{9}-1", na=False)
    if not valid.all():
        message = "Expected cellid_{positive_id:09d}-1. Found noncanonical cell barcode."
        raise ReaderFormatError(message)

    values = names.str.slice(7, 16).to_numpy(dtype=np.uint32)
    if np.any(values == 0):
        message = "Expected positive cell IDs. Found zero cell ID."
        raise ReaderFormatError(message)
    return values


def boundary_cell_ids(frame: pd.DataFrame) -> NDArray[np.uint32]:
    """Require one unique, positive vendor cell ID per boundary feature."""
    expected = f"unique nonnull integer cell_id properties from 1 through {MAX_CELL_ID}"
    if "cell_id" not in frame:
        message = f"Expected {expected}. Found missing cell_id."
        raise ReaderFormatError(message)
    ids = frame["cell_id"]
    if ids.isna().any() or not pd.api.types.is_integer_dtype(ids.dtype):
        message = f"Expected {expected}. Found null or non-integer cell_id."
        raise ReaderFormatError(message)
    if ((ids <= 0) | (ids > MAX_CELL_ID)).any() or ids.duplicated().any():
        message = f"Expected {expected}. Found duplicate or out-of-range cell_id."
        raise ReaderFormatError(message)
    return ids.to_numpy(dtype=np.uint32)


def boundary_centroids(frame: pd.DataFrame, name: str) -> NDArray[np.float64] | None:
    """Return optional vendor centroid properties as one finite XY pair per feature."""
    if name not in frame:
        return None
    expected = "one finite [x, y] centroid per polygon"
    try:
        centroids = np.array(frame[name].tolist(), dtype=np.float64)
    except (TypeError, ValueError) as error:
        message = f"Expected {expected}. Found malformed centroid property."
        raise ReaderFormatError(message) from error
    if centroids.shape != (len(frame), 2) or not np.isfinite(centroids).all():
        message = f"Expected {expected}. Found missing or nonfinite centroid property."
        raise ReaderFormatError(message)
    return centroids


@contextmanager
def open_parquet(path: ArtifactFile, schema: pa.Schema, *, expected: str) -> Generator[pq.ParquetFile]:
    """Own a schema-checked source through footer inspection and projected batch reads."""
    try:
        with pq.ParquetFile(path) as source:
            validate_schema(source.schema_arrow, schema)
            yield source
    except pa.ArrowInvalid as error:
        message = f"Expected {expected}. Found {error!s}."
        failure = ReaderFormatError(message)
        # A projected scan can fail after the caller has identified the affected grid.
        for note in getattr(error, "__notes__", ()):
            failure.add_note(note)
        raise failure from error


def validate_schema(schema: pa.Schema, required: pa.Schema) -> None:
    """Require exact types for named fields and reject duplicate names even among extra fields."""
    if len(set(schema.names)) != len(schema.names):
        message = "Expected unique column names. Found duplicate column names."
        raise ReaderFormatError(message)

    for field in required:
        if field.name not in schema.names or schema.field(field.name).type != field.type:
            message = f"Expected column {field.name!r} with type {field.type}. Found {schema!s}."
            raise ReaderFormatError(message)


def _barcode_coordinates(
    names: pa.Array,
    size_um: int,
) -> tuple[NDArray[np.uint32], NDArray[np.uint32]]:
    """Decode row and column from square barcodes for the requested bin size."""
    prefix = f"s_{size_um:03d}um_"
    valid = pc.call_function(
        "match_substring_regex", [names], options=pc.MatchSubstringOptions(rf"^{prefix}[0-9]{{5}}_[0-9]{{5}}-1$")
    )
    if not pc.call_function("all", [valid]).as_py():
        first = pc.index(valid, False).as_py()
        message = f"Expected {prefix}RRRRR_CCCCC-1. Found {names[first].as_py()!r}."
        raise ReaderFormatError(message)
    # The validated alphabet is ASCII, so byte offsets are exact.
    encoded = names.cast(pa.binary())
    start = len(prefix)
    rows = pc.call_function("binary_slice", [encoded], options=pc.SliceOptions(start, start + 5)).cast(pa.uint32())
    cols = pc.call_function("binary_slice", [encoded], options=pc.SliceOptions(start + 6, start + 11)).cast(pa.uint32())
    return rows.to_numpy(), cols.to_numpy()


def validate_bin_barcodes(
    names: pd.Index[str],
    size_um: int,
    shape: tuple[int, int],
    *,
    out: tuple[NDArray[np.uint32], NDArray[np.uint32]] | None = None,
) -> None:
    """Check all sites, optionally filling the caller's matrix-order row and column buffers."""
    batch_size = 131_072
    for start in range(0, len(names), batch_size):
        window = slice(start, start + batch_size)
        values = pa.array(names[window], type=pa.string())
        r, c = _barcode_coordinates(values, size_um)
        outside = (r >= shape[0]) | (c >= shape[1])
        if outside.any():
            message = f"Expected indices within grid {shape}. Found {values[int(outside.argmax())].as_py()!r}."
            raise ReaderFormatError(message)
        if out is not None:
            out[0][window], out[1][window] = r, c


def validate_position_barcodes(batch: pa.RecordBatch, size_um: int) -> None:
    """Check all sites, including those absent from the returned population."""
    rows, cols = _barcode_coordinates(batch.column("barcode"), size_um)
    mismatch = (rows != batch.column("array_row").to_numpy()) | (cols != batch.column("array_col").to_numpy())
    if mismatch.any():
        i = int(mismatch.argmax())
        message = (
            f"Expected the canonical barcode for each array row and column. "
            f"Found barcode differs at grid site: {batch.column('barcode')[i].as_py()!r}."
        )
        raise ReaderFormatError(message)


def validate_features(obs: pd.DataFrame, var: pd.DataFrame, *, probes: bool) -> None:
    """Check decoded matrix identity before assigning feature or probe semantics.

    The HDF5 decoder has checked every text field for embedded NULs.
    Require nonempty identifiers here and unique probe IDs for raw probes.
    """
    if not probes and "probe_ids" in var:
        message = "Expected feature counts, not a probe matrix. Found probe identifiers."
        raise ReaderFormatError(message)
    for field in ("gene_ids", "feature_types"):
        if field not in var:
            message = f"Expected gene_ids and feature_types. Found missing {field}."
            raise ReaderFormatError(message)
    for field, values in (
        ("feature names", var.index),
        ("gene_ids", pd.Index(var["gene_ids"])),
        ("feature_types", pd.Index(var["feature_types"])),
    ):
        if values.hasnans or (values == "").any():
            message = f"Expected nonempty feature identifiers. Found invalid {field}."
            raise ReaderFormatError(message)
    if probes:
        _validate_probe_annotations(obs, var)


def validate_position_batch(batch: pa.RecordBatch) -> None:
    """Validate nonnull source values and finite pixel coordinates."""
    if any(column.null_count for column in batch.columns):
        message = "Expected nonnull position fields. Found null positions."
        raise ReaderFormatError(message)

    tissue = batch.column("in_tissue").to_numpy()
    if np.any(tissue > 1):
        message = "Expected binary tissue flags. Found in_tissue outside {0, 1}."
        raise ReaderFormatError(message)

    for name in ("pxl_col_in_fullres", "pxl_row_in_fullres"):
        if not np.isfinite(batch.column(name).to_numpy()).all():
            message = f"Expected finite pixel coordinates. Found nonfinite {name}."
            raise ReaderFormatError(message)


def validate_mappings(batch: pa.RecordBatch) -> NDArray[np.bool_]:
    """Check nullability and cell membership, returning the validated nucleus membership mask."""
    for field in MAPPINGS_SCHEMA:
        if not field.nullable and batch.column(field.name).null_count:
            message = f"Expected nonnull bin and membership fields. Found null {field.name}."
            raise ReaderFormatError(message)

    in_cell = batch.column("in_cell").to_numpy(zero_copy_only=False)
    in_nucleus = batch.column("in_nucleus").to_numpy(zero_copy_only=False)
    if np.any(batch.column("cell_id").is_valid().to_numpy(zero_copy_only=False) != in_cell):
        message = "Expected cell_id present exactly for in_cell bins. Found cell_id nullability contradicts in_cell."
        raise ReaderFormatError(message)
    if np.any(in_nucleus & ~in_cell):
        message = "Expected in_nucleus implies in_cell. Found nucleus bin outside a cell."
        raise ReaderFormatError(message)
    return in_nucleus
