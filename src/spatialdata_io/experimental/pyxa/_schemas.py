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

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from spatialdata_io.readers._utils.csv.header import csv_header
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

COUNTS_CONTEXT = ReaderErrorContext("pyxa", "count matrix")
METADATA_CONTEXT = ReaderErrorContext("pyxa", "cell metadata")
STUDIO_CONTEXT = ReaderErrorContext("pyxa", "Studio annotations")
TRANSCRIPTS_CONTEXT = ReaderErrorContext("pyxa", "transcripts")
BOUNDARY_CONTEXT = ReaderErrorContext("pyxa", "segmentation geometries")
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
    context: ReaderErrorContext


@dataclass(frozen=True, slots=True)
class BoundarySource:
    """One validated Parquet file and its RNA revision for diagnostics."""

    path: ArtifactFile
    context: ReaderErrorContext = BOUNDARY_CONTEXT


def bind_counts(path: ArtifactFile, *, version: str | None = None) -> TabularSource:
    """Bind the required literal cell ID followed by features in source order.

    The physical ID column may occur anywhere in the header. Preserve
    that header for CSV parsing, but project IDs first so every following
    field is an expression feature. Reject known annotation names.
    """
    context = replace(COUNTS_CONTEXT, detected_version=version)
    header = csv_header(path, context=context)
    features = tuple(name for name in header if name != CELL_ID)
    if CELL_ID not in header or not features:
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"columns {header!r}",
            expected="one cell_id column and at least one count feature",
        )

    invalid = [name for name in features if not name or "\x00" in name or name in _ANNOTATION_NAMES]
    if invalid:
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"invalid or annotation column names {invalid!r}",
            expected="nonempty feature names exclusively in addition to cell_id",
        )

    schema = pa.schema([(CELL_ID, pa.string()), *((name, pa.uint64()) for name in features)])
    return TabularSource(path, header, schema, context)


def _bind_projected(path: ArtifactFile, schema: pa.Schema, context: ReaderErrorContext) -> TabularSource:
    """Require the named profile fields and ignore unsupported annotations."""
    header = csv_header(path, context=context)
    missing = [name for name in schema.names if name not in header]
    if missing:
        raise ReaderFormatError(
            context=context, path=path, found=f"missing columns {missing!r}", expected=f"columns {schema.names!r}"
        )
    return TabularSource(path, header, schema, context)


def bind_metadata(
    path: ArtifactFile, *, schema: pa.Schema = METADATA_TYPES, version: str | None = None
) -> TabularSource:
    """Select cell IDs alone, paired centroid coordinates or full cell annotations."""
    return _bind_projected(path, schema, replace(METADATA_CONTEXT, detected_version=version))


def bind_studio(path: ArtifactFile, *, version: str | None = None) -> TabularSource:
    """Bind the Studio cluster and complete three-dimensional UMAP."""
    return _bind_projected(path, STUDIO_TYPES, replace(STUDIO_CONTEXT, detected_version=version))


def bind_transcripts(path: ArtifactFile, *, version: str | None = None) -> TabularSource:
    """Bind source positions, feature names and assignment annotations."""
    return _bind_projected(path, TRANSCRIPT_TYPES, replace(TRANSCRIPTS_CONTEXT, detected_version=version))


def boundary_columns(schema: pa.Schema, source: BoundarySource, *, include_annotations: bool) -> tuple[str, ...]:
    """Require unique Parquet names and exact types for the native boundary columns."""
    if len(set(schema.names)) != len(schema.names):
        raise ReaderFormatError(
            context=source.context, path=source.path, found="repeated column names", expected="unique Parquet fields"
        )
    fields = BOUNDARY_TYPES if include_annotations else PLANE_TYPES
    for field in fields:
        index = schema.get_field_index(field.name)
        if index < 0 or schema.field(index).type != field.type:
            found = f"missing {field.name!r}" if index < 0 else str(schema.field(index))
            raise ReaderFormatError(
                context=source.context, path=source.path, found=found, expected=f"{field.name!r} with type {field.type}"
            )
    return tuple(fields.names)


def _validate_field(
    values: pa.Array | pa.ChunkedArray, name: str, path: ArtifactFile, context: ReaderErrorContext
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
        raise ReaderFormatError(context=context, path=path, found=f"invalid values in {name!r}", expected=expected)


def validate_boundary_batch(batch: pa.RecordBatch, source: BoundarySource) -> None:
    """Validate a batch of selected boundary columns before decoding its WKB."""
    for field, column in zip(batch.schema, batch.columns, strict=True):
        _validate_field(column, field.name, source.path, source.context)


def cell_index(values: pa.Array | pa.ChunkedArray, path: ArtifactFile, context: ReaderErrorContext) -> pd.Index:
    """Validate a cell population and retain an index of exact source identifiers."""
    _validate_field(values, CELL_ID, path, context)
    index = pd.Index(values, dtype=STRING_DTYPE)
    if index.str.endswith(UNASSIGNED_SUFFIX).any():
        raise ReaderFormatError(context=context, path=path, found="unassigned cell IDs", expected="cell population IDs")
    if not index.is_unique:
        raise ReaderFormatError(
            context=context, path=path, found="duplicate cell IDs", expected="one row for each exact cell ID"
        )
    return index


def cell_annotations(table: pa.Table, path: ArtifactFile, context: ReaderErrorContext) -> pd.DataFrame:
    """Validate and index the owned primary metadata or Studio annotations."""
    for name in table.column_names[1:]:
        _validate_field(table[name], name, path, context)
    if (
        "Volume_um3" in table.column_names
        and table.num_rows
        and pc.call_function("min", [table["Volume_um3"]]).as_py() < 0
    ):
        raise ReaderFormatError(
            context=context, path=path, found="negative Volume_um3", expected="nonnegative cell volumes"
        )
    index = cell_index(table[CELL_ID], path, context)
    frame = table.drop_columns([CELL_ID]).to_pandas(types_mapper=pd.ArrowDtype)
    frame.index = index
    return frame


def validate_transcript_rows(frame: pd.DataFrame, path: ArtifactFile, context: ReaderErrorContext) -> None:
    """Reject invalid fields in one decoded transcript partition."""
    for name in TRANSCRIPT_TYPES.names:
        _validate_field(pa.array(frame[name]), name, path, context)
