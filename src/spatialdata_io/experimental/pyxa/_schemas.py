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
https://geoparquet.org/releases/v1.1.0/
"""

from __future__ import annotations

import re
import reprlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from shapely import GeometryType

from spatialdata_io.readers._utils.csv.header import csv_header
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.metadata.json import parse_json_object

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_INVALID_TEXT = pc.MatchSubstringOptions(r"^$|\x00")

CELL_ID = "cell_id"
UNASSIGNED_SUFFIX = "_-1"
PIXEL_COLUMNS = ("X_pixels", "Y_pixels", "Z_pixels")
MICRON_COLUMNS = ("X_um", "Y_um", "Z_um")
UMAP_COLUMNS = ("X_UMAP", "Y_UMAP", "Z_UMAP")
STRING_DTYPE = pd.ArrowDtype(pa.string())

ID_TYPES = pa.schema([(CELL_ID, pa.string())])
_LOCATION = pa.schema([("FOV", pa.string()), ("ROI", pa.string())])
_CENTROID = pa.schema([(name, pa.float64()) for name in (*PIXEL_COLUMNS, *MICRON_COLUMNS)])
CALIBRATION_TYPES = pa.schema([*ID_TYPES, *_CENTROID])
METADATA_TYPES = pa.schema([*ID_TYPES, *_LOCATION, *_CENTROID, ("Volume_um3", pa.float64())])
STUDIO_TYPES = pa.schema([*ID_TYPES, ("Cluster", pa.string()), *((name, pa.float64()) for name in UMAP_COLUMNS)])
TRANSCRIPT_TYPES = pa.schema(
    [
        *((name, pa.float64()) for name in MICRON_COLUMNS),
        ("Gene", pa.string()),
        *ID_TYPES,
        *_LOCATION,
        ("X_pixels", pa.float64()),
        ("Y_pixels", pa.float64()),
        ("Z_pixels", pa.int64()),
    ]
)
PLANE_TYPES = pa.schema([*ID_TYPES, ("ZIndex", pa.int64()), ("geometry", pa.binary())])
BOUNDARY_TYPES = pa.schema([*PLANE_TYPES, ("Border", pa.bool_()), *_LOCATION])
# Source annotations and derived columns cannot also identify expression features.
_ANNOTATION_NAMES = {
    *METADATA_TYPES.names,
    *STUDIO_TYPES.names,
    *TRANSCRIPT_TYPES.names,
    *BOUNDARY_TYPES.names,
    "assigned",
    "region",
    "label_id",
}
_POLYGONS = {"Polygon": GeometryType.POLYGON, "MultiPolygon": GeometryType.MULTIPOLYGON}
_MAX_GEO_METADATA_BYTES = 1 << 20
_GEOPARQUET_VERSION = re.compile(r"1\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)")


@dataclass(frozen=True, slots=True)
class TabularSource:
    """A selected CSV with its parsed header and typed, ordered projection."""

    path: ArtifactFile
    header: tuple[str, ...]
    schema: pa.Schema


def bind_counts(path: ArtifactFile) -> TabularSource:
    """Bind the required literal cell ID followed by features in source order.

    The physical ID column may occur anywhere in the header. Preserve
    that header for CSV parsing, but project IDs first so every following
    field is an expression feature. Reject known annotation names.
    """
    header = csv_header(path)
    features = tuple(name for name in header if name != CELL_ID)
    if CELL_ID not in header or not features:
        message = f"Expected one cell_id column and at least one count feature. Found columns {reprlib.repr(header)}."
        raise ReaderFormatError(message)

    invalid = [name for name in features if not name.strip() or "\x00" in name or name in _ANNOTATION_NAMES]
    if invalid:
        message = (
            f"Expected nonempty feature names exclusively in addition to cell_id. "
            f"Found invalid or annotation column names {reprlib.repr(invalid)}."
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


def geometry_types(schema: pa.Schema) -> tuple[GeometryType, ...]:
    """Require planar WKB with explicit null CRS and return the permitted polygon types.

    Omitting the CRS implies geographic coordinates in GeoParquet. An empty
    geometry_types list leaves the types unknown until WKB decoding.
    """
    data = (schema.metadata or {}).get(b"geo", b"")
    if not data or len(data) > _MAX_GEO_METADATA_BYTES:
        message = "Expected GeoParquet metadata up to 1 MiB. Found missing or oversized geo metadata."
        raise ReaderFormatError(message)
    metadata = parse_json_object(data)
    version = metadata.get("version")
    columns = metadata.get("columns")
    column = columns.get("geometry") if isinstance(columns, dict) else None
    if not (
        isinstance(version, str)
        and _GEOPARQUET_VERSION.fullmatch(version)
        and metadata.get("primary_column") == "geometry"
        and isinstance(column, dict)
        and column.get("encoding") == "WKB"
        and column.get("crs", "missing") is None
    ):
        message = (
            "Expected GeoParquet 1.x with primary WKB geometry and null CRS. "
            f"Found unsupported GeoParquet metadata {reprlib.repr(metadata)}."
        )
        raise ReaderFormatError(message)
    if (edges := column.get("edges", "planar")) != "planar":
        message = f"Expected planar edges. Found edges {reprlib.repr(edges)}."
        raise ReaderFormatError(message)
    declared = column.get("geometry_types")
    if (
        not isinstance(declared, list)
        or not all(isinstance(t, str) and t in _POLYGONS for t in declared)
        or len(set(declared)) != len(declared)
    ):
        message = f"Expected unique planar polygon geometry_types or []. Found {reprlib.repr(declared)}."
        raise ReaderFormatError(message)
    return tuple(_POLYGONS[name] for name in declared or _POLYGONS)


def _validate_field(values: pa.Array | pa.ChunkedArray, name: str) -> None:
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
