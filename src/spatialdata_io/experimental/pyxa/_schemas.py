"""Declare Arrow column types and identity rules for a Pyxa RNA export.

CSV fields are named and may appear in any order. The count matrix binds
``cell_id`` first for projection and collects the remaining feature names in
header order. Known annotation fields in a count file are errors. The cell,
Studio and transcript CSVs project their declared fields and allow additional
annotations. Duplicate headers are rejected before Arrow can rename them.

Read IDs, ROI, FOV and Studio clusters as literal strings, including leading
zeros. Population IDs are unique and exclude the transcript-only ``_-1``
suffix. Physical and native centroid coordinates are finite float64.
Transcripts have signed int64 ``Z_pixels`` and float64 XY pixel coordinates.
Counts enter as uint64 and cell volumes must be nonnegative.

The GeoParquet projection requires ``cell_id``, signed int64 ``ZIndex``, binary
``geometry`` and, for plane shapes only, boolean ``Border`` and string
``FOV`` and ``ROI``. The geometry reader checks the WKB and requires a
unique combination of cell ID and plane.

References
----------
https://huggingface.co/datasets/Stellaromics/demo
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from spatialdata_io.readers._utils.csv.header import csv_header
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

BOUNDARY_CONTEXT = SourceIdentity("pyxa", "segmentation geometries")
_INVALID_TEXT = pc.MatchSubstringOptions(r"^$|\x00")

CELL_ID = "cell_id"
UNASSIGNED_SUFFIX = "_-1"
PIXEL_COLUMNS = ("X_pixels", "Y_pixels", "Z_pixels")
MICRON_COLUMNS = ("X_um", "Y_um", "Z_um")
UMAP_COLUMNS = ("X_UMAP", "Y_UMAP", "Z_UMAP")
STRING_DTYPE = pd.ArrowDtype(pa.string())

METADATA_TYPES = pa.schema(
    [
        (CELL_ID, pa.string()),
        ("FOV", pa.string()),
        ("ROI", pa.string()),
        *((name, pa.float64()) for name in (*PIXEL_COLUMNS, *MICRON_COLUMNS, "Volume_um3")),
    ]
)
STUDIO_TYPES = pa.schema(
    [(CELL_ID, pa.string()), ("Cluster", pa.string()), *((name, pa.float64()) for name in UMAP_COLUMNS)]
)
TRANSCRIPT_TYPES = pa.schema(
    [
        *((name, pa.float64()) for name in MICRON_COLUMNS),
        ("Gene", pa.string()),
        (CELL_ID, pa.string()),
        ("FOV", pa.string()),
        ("ROI", pa.string()),
        ("X_pixels", pa.float64()),
        ("Y_pixels", pa.float64()),
        ("Z_pixels", pa.int64()),
    ]
)
PLANE_TYPES = pa.schema([(CELL_ID, pa.string()), ("ZIndex", pa.int64()), ("geometry", pa.binary())])
BOUNDARY_TYPES = pa.schema(
    [
        *PLANE_TYPES,
        ("Border", pa.bool_()),
        ("FOV", pa.string()),
        ("ROI", pa.string()),
    ]
)
# Freeze exclusions independently of future annotation schema changes.
_ANNOTATION_NAMES = {
    "FOV",
    "ROI",
    "X_pixels",
    "Y_pixels",
    "Z_pixels",
    "X_um",
    "Y_um",
    "Z_um",
    "Volume_um3",
    "Cluster",
    "X_UMAP",
    "Y_UMAP",
    "Z_UMAP",
    "Gene",
    "ZIndex",
    "geometry",
    "Border",
    "assigned",
    "region",
    "label_id",
}
ID_TYPES = pa.schema([(CELL_ID, pa.string())])
CALIBRATION_TYPES = pa.schema([METADATA_TYPES.field(name) for name in (CELL_ID, *PIXEL_COLUMNS, *MICRON_COLUMNS)])


@dataclass(frozen=True, slots=True)
class TabularSource:
    """A selected CSV with its parsed header and typed, ordered projection."""

    path: ArtifactFile
    header: tuple[str, ...]
    schema: pa.Schema


@dataclass(frozen=True, slots=True)
class BoundarySource:
    """One validated Parquet file and its RNA revision for diagnostics."""

    path: ArtifactFile
    context: SourceIdentity = BOUNDARY_CONTEXT


def bind_counts(path: ArtifactFile) -> TabularSource:
    """Bind the required literal cell ID followed by features in source order.

    The physical ID column may occur anywhere in the header. Preserve
    that header for CSV parsing, but project IDs first so every following
    field is an expression feature. Reject known annotation names.
    """
    header = csv_header(path)
    features = tuple(name for name in header if name != CELL_ID)
    if CELL_ID not in header or not features:
        message = f"Expected one cell_id column and at least one count feature. Found columns {header!r}."
        raise ReaderFormatError(message)

    invalid = [name for name in features if not name or "\x00" in name or name in _ANNOTATION_NAMES]
    if invalid:
        message = (
            f"Expected nonempty feature names exclusively in addition to cell_id. "
            f"Found invalid or annotation column names {invalid!r}."
        )
        raise ReaderFormatError(message)

    schema = pa.schema([(CELL_ID, pa.string()), *((name, pa.uint64()) for name in features)])
    return TabularSource(path, header, schema)


def bind_projected(path: ArtifactFile, schema: pa.Schema) -> TabularSource:
    """Require the named profile fields and ignore unsupported annotations."""
    header = csv_header(path)
    missing = [name for name in schema.names if name not in header]
    if missing:
        message = f"Expected columns {schema.names!r}. Found missing columns {missing!r}."
        raise ReaderFormatError(message)
    return TabularSource(path, header, schema)


def boundary_columns(schema: pa.Schema, *, include_annotations: bool) -> tuple[str, ...]:
    """Require unique Parquet names and exact types for the native boundary columns."""
    if len(set(schema.names)) != len(schema.names):
        message = "Expected unique Parquet fields. Found repeated column names."
        raise ReaderFormatError(message)
    fields = BOUNDARY_TYPES if include_annotations else PLANE_TYPES
    for field in fields:
        index = schema.get_field_index(field.name)
        if index < 0 or schema.field(index).type != field.type:
            found = f"missing {field.name!r}" if index < 0 else str(schema.field(index))
            message = f"Expected {field.name!r} with type {field.type}. Found {found}."
            raise ReaderFormatError(message)
    return tuple(fields.names)


def _validate_field(
    values: pa.Array | pa.ChunkedArray,
    name: str,
) -> None:
    """Reject missing Arrow values and validate scalar domains without coercion."""
    if pa.types.is_string(values.type):
        matches = pc.call_function("match_substring_regex", [values], options=_INVALID_TEXT)
        invalid = pc.call_function("any", [matches]).as_py() is True
        expected = "nonempty text without NUL characters"
    elif pa.types.is_floating(values.type):
        valid = pc.call_function("is_finite", [values])
        invalid = pc.call_function("all", [valid]).as_py() is False
        expected = "finite numbers"
    else:
        invalid = False
        expected = "values of the declared type"
    if values.null_count or invalid:
        message = f"Expected {expected}. Found invalid values in {name!r}."
        raise ReaderFormatError(message)


def validate_boundary_batch(batch: pa.RecordBatch) -> None:
    """Validate a batch of selected boundary columns before decoding its WKB."""
    for field, column in zip(batch.schema, batch.columns, strict=True):
        _validate_field(column, field.name)


def cell_index(values: pa.Array | pa.ChunkedArray) -> pd.Index:
    """Validate a cell population and retain an index of exact source identifiers."""
    _validate_field(values, CELL_ID)
    index = pd.Index(values, dtype=STRING_DTYPE)
    if index.str.endswith(UNASSIGNED_SUFFIX).any():
        message = "Expected cell population IDs. Found unassigned cell IDs."
        raise ReaderFormatError(message)
    if not index.is_unique:
        message = "Expected one row for each exact cell ID. Found duplicate cell IDs."
        raise ReaderFormatError(message)
    return index


def cell_annotations(table: pa.Table) -> pd.DataFrame:
    """Validate and index the owned primary metadata or Studio annotations."""
    for name in table.column_names[1:]:
        _validate_field(table[name], name)
    if (
        "Volume_um3" in table.column_names
        and table.num_rows
        and pc.call_function("min", [table["Volume_um3"]]).as_py() < 0
    ):
        message = "Expected nonnegative cell volumes. Found negative Volume_um3."
        raise ReaderFormatError(message)
    index = cell_index(table[CELL_ID])
    frame = table.drop_columns([CELL_ID]).to_pandas(types_mapper=pd.ArrowDtype)
    frame.index = index
    return frame


def validate_transcript_rows(frame: pd.DataFrame) -> None:
    """Reject invalid fields in one decoded transcript partition."""
    for name in TRANSCRIPT_TYPES.names:
        _validate_field(pa.array(frame[name]), name)
