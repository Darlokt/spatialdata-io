"""Column contracts of the MERSCOPE count, metadata, boundary and transcript artifacts.

Instrument output and VPT output share these schemas. Arrow parses numeric
fields directly to their declared widths; identities and unknown annotations
remain exact text. Semantic validation follows typed ingestion.

``cell_by_gene.csv``
    The first column holds the cell ID regardless of its header, which may
    be empty. Each subsequent column is a feature. Counts are nonnegative
    uint64 integers under Arrow's typed CSV grammar. Features named
    ``Blank-<nonnegative integer>`` are negative controls.

``cell_metadata.csv``
    Named columns in any order: ``EntityID``, ``center_x`` and ``center_y``
    (micrometres) are required. Known physical fields (``volume``, bounds,
    shape descriptors) become float64. ``fov`` and ``transcript_count`` are
    nullable integers. VPT can write ``12.0`` alongside missing values.
    Decimal integers with a zero fraction convert directly to uint64.
    Empty fields denote missing values, for example when a merged cell
    has no FOV. Other fields stay text.

``cell_boundaries.parquet``, ``{cellpose,cellpose2,watershed}_micron_space.parquet``
    Each row gives ``EntityID`` (integer or text), ``ZIndex`` (nullable
    stack index) and ``Geometry`` (WKB Polygon or MultiPolygon in µm).
    A cell can have several rows at the same plane. Optional ``Type``
    identifies cell boundaries.
    Plane shapes also preserve the optional nullable ``ZLevel`` in micrometres.

``detected_transcripts.csv``
    ``gene``, ``global_x`` and ``global_y`` (micrometres) are required;
    ``global_z`` (a float z-stack position such as ``0.0``, not a physical
    depth), ``cell_id`` (``-1`` for unassigned), ``fov``, ``barcode_id`` and
    ``transcript_id`` are kept when present. Local pixel ``x``/``y`` and the
    unnamed row index are not read.

Cell identities are read and kept as exact text in every product, so integer
IDs above 2**53 survive.

References
----------
https://vizgen.github.io/vizgen-postprocessing/output_data_formats/entity_metadata_format.html,
https://vizgen.github.io/vizgen-postprocessing/output_data_formats/geometry_file_format.html and
https://vizgen.github.io/vizgen-postprocessing/output_data_formats/detected_transcripts_format.html.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Literal

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

type Artifact = Literal["count matrix", "cell metadata", "cell boundaries", "transcripts"]

COUNTS: Artifact = "count matrix"
METADATA: Artifact = "cell metadata"
BOUNDARIES: Artifact = "cell boundaries"
TRANSCRIPTS: Artifact = "transcripts"

STRING_DTYPE = pd.ArrowDtype(pa.string())
GEOMETRY_REPRESENTATION_DTYPE = pd.CategoricalDtype(["union_footprint", "source_components"])
_BLANK_NAME = re.compile(r"Blank-(?:0|[1-9][0-9]*)")
_METADATA_FLOATS = frozenset(
    {
        "center_x",
        "center_y",
        "volume",
        "min_x",
        "max_x",
        "min_y",
        "max_y",
        "anisotropy",
        "perimeter_area_ratio",
        "solidity",
    }
)
_TRANSCRIPT_OPTIONAL = ("global_z", "cell_id", "fov", "barcode_id", "transcript_id")
# Integer metadata that VPT can print as decimals; preserve all digits until checked conversion.
_METADATA_INTEGERS = frozenset({"fov", "transcript_count"})
OUTPUT_ANNOTATIONS = ("region", "slide", "dataset_id", "cells_region")


def schema_error(path: ArtifactFile, artifact: Artifact, *, found: str, expected: str) -> ReaderFormatError:
    """Describe one MERSCOPE artifact contract violation."""
    return ReaderFormatError(
        context=ReaderErrorContext("merscope", artifact), path=path, found=found, expected=expected
    )


def _validate_columns(
    columns: Sequence[str], path: ArtifactFile, artifact: Artifact, *, first_empty: bool = False
) -> None:
    """Reject empty or NUL-containing names; allow an unnamed index column.

    CSV headers come from ``csv_header``, which already rejects repeated names.
    """
    if not columns or any(
        "\x00" in name or (not name and not (first_empty and i == 0)) for i, name in enumerate(columns)
    ):
        raise schema_error(path, artifact, found="empty or NUL-containing names", expected="nonempty named fields")


def count_columns(columns: Sequence[str], path: ArtifactFile) -> tuple[str, ...]:
    """Return the ordered features that follow the positional cell-identity column."""
    _validate_columns(columns, path, COUNTS, first_empty=True)
    if not columns[1:]:
        raise schema_error(path, COUNTS, found="no count features", expected="a cell index followed by count features")
    return tuple(columns[1:])


def blank_columns(features: Sequence[str]) -> tuple[bool, ...]:
    """Identify only canonical nonnegative ``Blank-N`` control names."""
    return tuple(_BLANK_NAME.fullmatch(feature) is not None for feature in features)


def validate_cell_ids(
    identifiers: pd.Series, path: ArtifactFile, artifact: Artifact, *, allow_unassigned: bool = False
) -> None:
    """Require nonempty Arrow-string identities, allowing ``-1`` only for assignments."""
    # Parquet identities may be null; CSV text never is.
    if identifiers.isna().any() or identifiers.eq("").any() or identifiers.str.contains("\x00", regex=False).any():
        raise schema_error(
            path, artifact, found="missing or malformed cell IDs", expected="nonempty exact cell identities"
        )
    if not allow_unassigned and identifiers.eq("-1").any():
        raise schema_error(
            path, artifact, found="unassigned cell ID in a cell population", expected="cell identities excluding -1"
        )


def count_types(columns: Sequence[str], path: ArtifactFile) -> pa.Schema:
    """Declare exact textual cell identities and source-ordered unsigned counts."""
    features = count_columns(columns, path)
    return pa.schema([(columns[0], pa.string()), *((name, pa.uint64()) for name in features)])


def metadata_types(columns: Sequence[str], path: ArtifactFile) -> dict[str, pa.DataType]:
    """Parse physical fields as float64 and preserve nullable integer spellings for validation."""
    return {name: pa.float64() if name in _METADATA_FLOATS else pa.string() for name in metadata_columns(columns, path)}


def require_finite(series: pd.Series, path: ArtifactFile, artifact: Artifact, name: str) -> None:
    """Validate required finite physical values after typed ingestion."""
    column = pa.array(series)
    if column.null_count or pc.call_function("all", [pc.call_function("is_finite", [column])]).as_py() is False:
        raise schema_error(path, artifact, found=f"missing or nonfinite {name!r}", expected=f"finite {name!r} values")


def metadata_columns(columns: Sequence[str], path: ArtifactFile) -> tuple[str, ...]:
    """Require named identities and centroids and keep every additional annotation."""
    _validate_columns(columns, path, METADATA)
    if not {"EntityID", "center_x", "center_y"}.issubset(columns):
        raise schema_error(
            path, METADATA, found=f"columns {list(columns)!r}", expected="EntityID, center_x and center_y metadata"
        )
    return tuple(columns)


def normalize_metadata(frame: pd.DataFrame, path: ArtifactFile) -> pd.DataFrame:
    """Index owned typed annotations by exact identity and validate physical values."""
    identifiers = frame.pop("EntityID")
    validate_cell_ids(identifiers, path, METADATA)
    if not identifiers.is_unique:
        raise schema_error(path, METADATA, found="duplicate metadata identities", expected="one metadata row per cell")
    frame.index = pd.Index(identifiers.array, name=None)

    for column in frame.columns:
        if column in _METADATA_FLOATS:
            require_finite(frame[column], path, METADATA, column)
        elif column in _METADATA_INTEGERS:
            frame[column] = _metadata_integers(frame[column], path, column)

    if "volume" in frame and frame["volume"].lt(0).any():
        raise schema_error(path, METADATA, found="negative volume", expected="nonnegative cell volumes")
    if "anisotropy" in frame and frame["anisotropy"].lt(1).any():
        raise schema_error(path, METADATA, found="anisotropy below one", expected="anisotropy of at least one")
    return frame


def _metadata_integers(series: pd.Series, path: ArtifactFile, name: str) -> pd.Series:
    """Accept VPT decimal zeros without rounding integer fields through float64."""
    numbers = series.mask(series.eq("")).str.strip(" \t")
    if not numbers.str.fullmatch(r"[0-9]+(?:[.]0+)?").all():
        raise schema_error(
            path,
            METADATA,
            found=f"invalid {name!r}",
            expected="empty or nonnegative decimal integers with optional zero fraction",
        )

    digits = numbers.str.replace(r"[.]0+$", "", regex=True)
    try:
        values = pc.cast(pa.array(digits), pa.uint64(), safe=True)
    except pa.ArrowInvalid as error:
        raise schema_error(
            path,
            METADATA,
            found=f"invalid {name!r} ({error})",
            expected=f"empty or nonnegative integral {name!r} values",
        ) from error
    return pd.Series(values, index=series.index, dtype=pd.ArrowDtype(pa.uint64()))


def validate_output_annotations(frame: pd.DataFrame, expected: Mapping[str, str], *, path: ArtifactFile) -> None:
    """Reject conflicting source annotations before reader-owned names are attached."""
    for column in OUTPUT_ANNOTATIONS:
        if column not in frame:
            continue
        value = expected.get(column)
        if value is None:
            override = {"slide": "slide_id", "region": "region_id", "dataset_id": "slide_id and region_id"}
            raise schema_error(
                path,
                METADATA,
                found=f"source reserved annotation {column!r} without a returned target",
                expected="no cells_region annotation on an unlinked table"
                if column == "cells_region"
                else f"provide {override[column]} to validate {column!r}",
            )
        values = frame[column]
        if values.isna().any() or not values.eq(value).all():
            raise schema_error(
                path,
                METADATA,
                found=f"conflicting source {column!r} values",
                expected=f"only the reader-owned value {value!r} for {column!r}",
            )


def boundary_columns(schema: pa.Schema, path: ArtifactFile, *, include_z_level: bool) -> tuple[str, ...]:
    """Validate boundary footer fields and choose the projected physical columns.

    Always require cell identity, stack index and WKB geometry. Optional
    ``Type`` identifies cell boundaries. Only plane shapes consume the
    physical height ``ZLevel``, which is independent of the stack index.
    """
    names = schema.names
    _validate_columns(names, path, BOUNDARIES)
    # Unlike csv_header, a Parquet schema may repeat a field name.
    if len(set(names)) != len(names):
        raise schema_error(path, BOUNDARIES, found=f"repeated fields in {list(names)!r}", expected="unique field names")

    columns = ("EntityID", "ZIndex", "Geometry")
    if not set(columns).issubset(names):
        raise schema_error(
            path, BOUNDARIES, found=f"columns {list(names)!r}", expected="EntityID, ZIndex and Geometry fields"
        )

    projection = (*columns, "Type") if "Type" in names else columns
    if include_z_level and "ZLevel" in names:
        projection = (*projection, "ZLevel")
    types = {name: _boundary_value_type(schema.field(name).type) for name in projection}
    text = (pa.string(), pa.large_string(), pa.string_view())
    if not (pa.types.is_integer(types["EntityID"]) or types["EntityID"] in text):
        raise schema_error(
            path, BOUNDARIES, found=f"EntityID dtype {types['EntityID']}", expected="exact integer or text identities"
        )

    plane = types["ZIndex"]
    # Building a VPT GeoDataFrame from mixed integer and missing plane values
    # can produce a float64 column. Its populated values are checked below.
    if not (pa.types.is_integer(plane) or pa.types.is_null(plane) or pa.types.is_floating(plane)):
        raise schema_error(
            path, BOUNDARIES, found=f"ZIndex dtype {plane}", expected="nullable integer or floating-point plane indexes"
        )

    geometry = types["Geometry"]
    if not (
        pa.types.is_binary(geometry)
        or pa.types.is_large_binary(geometry)
        or pa.types.is_fixed_size_binary(geometry)
        or pa.types.is_binary_view(geometry)
    ):
        raise schema_error(path, BOUNDARIES, found=f"Geometry dtype {geometry}", expected="binary WKB geometry")
    if "Type" in types and types["Type"] not in text:
        raise schema_error(path, BOUNDARIES, found=f"Type dtype {types['Type']}", expected="text entity types")
    if "ZLevel" in types:
        level = types["ZLevel"]
        if not (pa.types.is_floating(level) or pa.types.is_integer(level) or pa.types.is_null(level)):
            raise schema_error(
                path, BOUNDARIES, found=f"ZLevel dtype {level}", expected="nullable numeric heights in micrometres"
            )
    return projection


def _boundary_value_type(kind: pa.DataType) -> pa.DataType:
    """Validate a dictionary-encoded column by its stored value type."""
    return kind.value_type if isinstance(kind, pa.DictionaryType) else kind


def normalize_boundary_ids(table: pa.Table | pa.RecordBatch, path: ArtifactFile) -> pd.Index:
    """Validate projected values after footer checks, keeping repeated rows for the footprint union."""
    identifiers = pd.Series(table.column("EntityID"), dtype=STRING_DTYPE)
    validate_cell_ids(identifiers, path, BOUNDARIES)
    if "Type" in table.column_names:
        types = pd.Series(table.column("Type"), dtype=STRING_DTYPE)
        if types.isna().any() or not types.isin(("Cell", "cell")).all():
            raise schema_error(path, BOUNDARIES, found="unsupported entity types", expected="only Cell/cell boundaries")
    if identifiers.empty:
        raise schema_error(
            path, BOUNDARIES, found="no cell boundaries", expected="a nonempty cell footprint population"
        )
    return pd.Index(identifiers, name="EntityID")


def normalize_boundary_planes(planes: pa.Array, path: ArtifactFile) -> pa.Array:
    """Keep nullable source stack indices as checked uint64 values."""
    try:
        return pc.cast(planes, pa.uint64(), safe=True)
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError) as error:
        raise schema_error(
            path, BOUNDARIES, found=f"invalid ZIndex ({error})", expected="nonnegative uint64 plane indexes or nulls"
        ) from error


def normalize_boundary_levels(levels: pa.Array, path: ArtifactFile) -> pa.Array:
    """Keep finite source heights in micrometres and retain missing heights."""
    try:
        heights = pc.cast(levels, pa.float64(), safe=True)
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError) as error:
        raise schema_error(
            path,
            BOUNDARIES,
            found=f"invalid ZLevel ({error})",
            expected="finite float64 heights in micrometres or nulls",
        ) from error
    if pc.call_function("all", [pc.call_function("is_finite", [heights])]).as_py() is False:
        raise schema_error(
            path, BOUNDARIES, found="nonfinite ZLevel", expected="finite float64 heights in micrometres or nulls"
        )
    return heights


def validate_transcript_columns(columns: Sequence[str], path: ArtifactFile) -> tuple[str, ...]:
    """Return the projected coordinate, feature and supported annotation fields."""
    _validate_columns(columns, path, TRANSCRIPTS, first_empty=True)
    if not {"gene", "global_x", "global_y"}.issubset(columns):
        raise schema_error(
            path,
            TRANSCRIPTS,
            found=f"columns {list(columns)!r}",
            expected="gene, global_x and global_y transcript fields",
        )
    return ("gene", "global_x", "global_y", *(column for column in _TRANSCRIPT_OPTIONAL if column in columns))


def transcript_types(columns: Sequence[str], path: ArtifactFile) -> dict[str, pa.DataType]:
    """Declare the projected transcript fields without decoding textual identities."""
    types: dict[str, pa.DataType] = {}
    for name in validate_transcript_columns(columns, path):
        if name in {"global_x", "global_y", "global_z"}:
            types[name] = pa.float64()
        elif name in {"fov", "barcode_id"}:
            types[name] = pa.uint64()
        else:
            types[name] = pa.string()
    return types


def validate_transcript_fields(frame: pd.DataFrame, path: ArtifactFile) -> None:
    """Validate the projected fields of one partition before model conversion."""
    for column in ("global_x", "global_y", "global_z"):
        if column in frame:
            require_finite(frame[column], path, TRANSCRIPTS, column)
    if "transcript_id" in frame and frame["transcript_id"].eq("").any():
        raise schema_error(
            path, TRANSCRIPTS, found="empty transcript_id", expected="nonempty codebook transcript identifiers"
        )
    if "cell_id" in frame:
        validate_cell_ids(frame["cell_id"], path, TRANSCRIPTS, allow_unassigned=True)
