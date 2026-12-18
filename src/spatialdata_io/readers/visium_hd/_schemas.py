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

from spatialdata_io.readers._utils.errors import ReaderErrorContext, add_reader_context

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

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


def _validate_probe_annotations(
    obs: pd.DataFrame, var: pd.DataFrame, path: Path, *, context: ReaderErrorContext
) -> None:
    """Require aligned boolean flags and an unambiguous identity for every probe."""
    for frame, field in ((obs, "filtered_barcodes"), (var, "filtered_probes")):
        if field not in frame or not pd.api.types.is_bool_dtype(frame[field].dtype) or frame[field].isna().any():
            raise context.error(
                path, found=f"missing, null or non-boolean {field}", expected=f"nonnull boolean {field} flags"
            )

    if "probe_ids" not in var:
        raise context.error(path, found="missing probe or gene IDs", expected="separate probe IDs and gene IDs")
    probes = var["probe_ids"]
    if probes.isna().any() or probes.eq("").any() or probes.duplicated().any():
        raise context.error(path, found="null, empty or duplicate probe IDs", expected="nonempty unique probe IDs")
    if "probe_name" in var:
        raise context.error(
            path,
            found="feature annotation 'probe_name' conflicts with the stored probe names",
            expected="probe names in matrix/features/name",
        )


def bin_instance_ids(count: int) -> NDArray[np.uint32]:
    """Generate one uint32 row ID per selected bin, reserving zero for label background."""
    if count > np.iinfo(np.uint32).max:
        message = "The number of bin instances exceeds uint32 label capacity."
        raise ValueError(message)
    return np.arange(1, count + 1, dtype=np.uint32)


def parse_cell_barcodes(names: pd.Index[str], path: Path, *, version: str | None) -> NDArray[np.uint32]:
    """Decode canonical positive cell barcodes without accepting alternate spellings."""
    context = ReaderErrorContext("visium_hd", "cell barcodes", version)
    valid = names.str.fullmatch(r"cellid_[0-9]{9}-1", na=False)
    if not valid.all():
        raise context.error(path, found="noncanonical cell barcode", expected="cellid_{positive_id:09d}-1")

    values = names.str.slice(7, 16).to_numpy(dtype=np.uint32)
    if np.any(values == 0):
        raise context.error(path, found="zero cell ID", expected="positive cell IDs")
    return values


def boundary_cell_ids(frame: pd.DataFrame, path: Path, *, context: ReaderErrorContext) -> NDArray[np.uint32]:
    """Require one unique, positive vendor cell ID per boundary feature."""
    expected = f"unique nonnull integer cell_id properties from 1 through {MAX_CELL_ID}"
    if "cell_id" not in frame:
        raise context.error(path, found="missing cell_id", expected=expected)
    ids = frame["cell_id"]
    if ids.isna().any() or not pd.api.types.is_integer_dtype(ids.dtype):
        raise context.error(path, found="null or non-integer cell_id", expected=expected)
    if ((ids <= 0) | (ids > MAX_CELL_ID)).any() or ids.duplicated().any():
        raise context.error(path, found="duplicate or out-of-range cell_id", expected=expected)
    return ids.to_numpy(dtype=np.uint32)


def boundary_centroids(
    frame: pd.DataFrame, name: str, path: Path, *, context: ReaderErrorContext
) -> NDArray[np.float64] | None:
    """Return optional vendor centroid properties as one finite XY pair per feature."""
    if name not in frame:
        return None
    expected = "one finite [x, y] centroid per polygon"
    try:
        centroids = np.array(frame[name].tolist(), dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise context.error(path, found="malformed centroid property", expected=expected) from error
    if centroids.shape != (len(frame), 2) or not np.isfinite(centroids).all():
        raise context.error(path, found="missing or nonfinite centroid property", expected=expected)
    return centroids


@contextmanager
def open_parquet(
    path: ArtifactFile, schema: pa.Schema, *, context: ReaderErrorContext, expected: str
) -> Generator[pq.ParquetFile]:
    """Own a schema-checked source through footer inspection and projected batch reads."""
    try:
        with pq.ParquetFile(path) as source:
            validate_schema(source.schema_arrow, schema, path, context=context)
            yield source
    except pa.ArrowInvalid as error:
        raise context.error(path, found=str(error), expected=expected) from error
    except OSError as error:
        add_reader_context(error, context=context, path=path)
        raise


def validate_schema(schema: pa.Schema, required: pa.Schema, path: Path, *, context: ReaderErrorContext) -> None:
    """Require exact types for named fields and reject duplicate names even among extra fields."""
    if len(set(schema.names)) != len(schema.names):
        raise context.error(path, found="duplicate column names", expected="unique column names")

    for field in required:
        if field.name not in schema.names or schema.field(field.name).type != field.type:
            raise context.error(path, found=str(schema), expected=f"column {field.name!r} with type {field.type}")


def _barcode_coordinates(
    names: pa.Array, size_um: int, path: Path, context: ReaderErrorContext
) -> tuple[NDArray[np.uint32], NDArray[np.uint32]]:
    """Decode row and column from square barcodes for the requested bin size."""
    prefix = f"s_{size_um:03d}um_"
    valid = pc.call_function(
        "match_substring_regex", [names], options=pc.MatchSubstringOptions(rf"^{prefix}[0-9]{{5}}_[0-9]{{5}}-1$")
    )
    if not pc.call_function("all", [valid]).as_py():
        first = pc.index(valid, False).as_py()
        raise context.error(path, found=repr(names[first].as_py()), expected=f"{prefix}RRRRR_CCCCC-1")
    # The validated alphabet is ASCII, so byte offsets are exact.
    encoded = names.cast(pa.binary())
    start = len(prefix)
    rows = pc.call_function("binary_slice", [encoded], options=pc.SliceOptions(start, start + 5)).cast(pa.uint32())
    cols = pc.call_function("binary_slice", [encoded], options=pc.SliceOptions(start + 6, start + 11)).cast(pa.uint32())
    return rows.to_numpy(), cols.to_numpy()


def validate_bin_barcodes(  # noqa: PLR0913 - Grid, matrix barcodes, diagnostics and optional output buffers.
    names: pd.Index[str],
    size_um: int,
    shape: tuple[int, int],
    path: Path,
    *,
    version: str | None,
    out: tuple[NDArray[np.uint32], NDArray[np.uint32]] | None = None,
) -> None:
    """Check all sites, optionally filling the caller's matrix-order row and column buffers."""
    context = ReaderErrorContext("visium_hd", "matrix barcodes", version)
    batch_size = 131_072
    for start in range(0, len(names), batch_size):
        window = slice(start, start + batch_size)
        values = pa.array(names[window], type=pa.string())
        r, c = _barcode_coordinates(values, size_um, path, context)
        outside = (r >= shape[0]) | (c >= shape[1])
        if outside.any():
            raise context.error(
                path, found=repr(values[int(outside.argmax())].as_py()), expected=f"indices within grid {shape}"
            )
        if out is not None:
            out[0][window], out[1][window] = r, c


def validate_position_barcodes(batch: pa.RecordBatch, size_um: int, path: Path, *, context: ReaderErrorContext) -> None:
    """Check all sites, including those absent from the returned population."""
    rows, cols = _barcode_coordinates(batch.column("barcode"), size_um, path, context)
    mismatch = (rows != batch.column("array_row").to_numpy()) | (cols != batch.column("array_col").to_numpy())
    if mismatch.any():
        i = int(mismatch.argmax())
        raise context.error(
            path,
            found=f"barcode differs at grid site: {batch.column('barcode')[i].as_py()!r}",
            expected="the canonical barcode for each array row and column",
        )


def validate_features(
    obs: pd.DataFrame, var: pd.DataFrame, path: Path, *, context: ReaderErrorContext, probes: bool
) -> None:
    """Check decoded matrix identity before assigning feature or probe semantics.

    The HDF5 decoder has checked every text field for embedded NULs.
    Require nonempty identifiers here and unique probe IDs for raw probes.
    """
    if not probes and "probe_ids" in var:
        raise context.error(path, found="probe identifiers", expected="feature counts, not a probe matrix")
    for field in ("gene_ids", "feature_types"):
        if field not in var:
            raise context.error(path, found=f"missing {field}", expected="gene_ids and feature_types")
    for field, values in (
        ("feature names", var.index),
        ("gene_ids", pd.Index(var["gene_ids"])),
        ("feature_types", pd.Index(var["feature_types"])),
    ):
        if values.hasnans or (values == "").any():
            raise context.error(path, found=f"invalid {field}", expected="nonempty feature identifiers")
    if probes:
        _validate_probe_annotations(obs, var, path, context=context)


def validate_position_batch(batch: pa.RecordBatch, path: Path, *, context: ReaderErrorContext) -> None:
    """Validate nonnull source values and finite pixel coordinates."""
    if any(column.null_count for column in batch.columns):
        raise context.error(path, found="null positions", expected="nonnull position fields")

    tissue = batch.column("in_tissue").to_numpy()
    if np.any(tissue > 1):
        raise context.error(path, found="in_tissue outside {0, 1}", expected="binary tissue flags")

    for name in ("pxl_col_in_fullres", "pxl_row_in_fullres"):
        if not np.isfinite(batch.column(name).to_numpy()).all():
            raise context.error(path, found=f"nonfinite {name}", expected="finite pixel coordinates")


def validate_mappings(batch: pa.RecordBatch, path: Path, *, context: ReaderErrorContext) -> NDArray[np.bool_]:
    """Check nullability and cell membership, returning the validated nucleus membership mask."""
    for field in MAPPINGS_SCHEMA:
        if not field.nullable and batch.column(field.name).null_count:
            raise context.error(path, found=f"null {field.name}", expected="nonnull bin and membership fields")

    in_cell = batch.column("in_cell").to_numpy(zero_copy_only=False)
    in_nucleus = batch.column("in_nucleus").to_numpy(zero_copy_only=False)
    if np.any(batch.column("cell_id").is_valid().to_numpy(zero_copy_only=False) != in_cell):
        raise context.error(
            path, found="cell_id nullability contradicts in_cell", expected="cell_id present exactly for in_cell bins"
        )
    if np.any(in_nucleus & ~in_cell):
        raise context.error(path, found="nucleus bin outside a cell", expected="in_nucleus implies in_cell")
    return in_nucleus
