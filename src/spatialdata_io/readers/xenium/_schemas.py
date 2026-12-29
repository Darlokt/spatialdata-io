"""Declare Arrow types and validate Xenium fields and identifiers.

Discovery binds the cell, boundary and transcript schemas to the bundle
family. File readers check names and storage types before reading rows.
They validate values eagerly for cells and boundaries and per partition
for transcripts.

Notes
-----
XOA 1.0-1.2 uses positive uint64 cell IDs and signed int64 transcript
assignments with ``-1`` for unassigned events. CSV assignments must be
decimal because Arrow can wrap hexadecimal input to the sentinel.
Decode binary feature names and later text IDs strictly as UTF-8.

Native summaries require named float64 columns. Secondary analysis uses
exact clustering headers and consecutive projection components. Unknown
metrics retain their original text.

References
----------
- `10x Genomics, Understanding Xenium outputs
  <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-understanding-outputs>`_
- `10x Genomics, Xenium Zarr arrays and label conventions
  <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/advanced/xoa-output-zarr>`_
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from spatialdata_io.readers._utils.errors import ReaderFormatError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray
    from zarr.core.common import JSON

    from spatialdata_io.readers.xenium._version import Family

STRING = pa.string()
_TEXT_STORAGE = (STRING, pa.large_string(), pa.binary(), pa.large_binary())
STRING_DTYPE = pd.ArrowDtype(STRING)
FLOAT64 = pa.float64()
FLOAT32 = pa.float32()
UINT64 = pa.uint64()
METRIC_TYPES = pa.schema(
    [
        ("adjusted_genomic_control_probe_rate", FLOAT64),
        ("adjusted_negative_control_codeword_rate", FLOAT64),
        ("adjusted_negative_control_probe_rate", FLOAT64),
        ("cells_per_100um2", FLOAT64),
        ("decoded_transcripts_per_100um2", FLOAT64),
        ("estimated_number_of_false_positive_transcripts_per_cell", FLOAT64),
        ("estimated_number_of_false_positive_transcripts_per_cell_including_genomic_counts", FLOAT64),
        ("fraction_custom_transcripts_decoded_q20", FLOAT64),
        ("fraction_empty_cells", FLOAT64),
        ("fraction_non_empty_cells", FLOAT64),
        ("fraction_of_ambiguous_cell_mask_pixels", FLOAT64),
        ("fraction_of_ambiguous_nucleus_mask_pixels", FLOAT64),
        ("fraction_of_cell_polygons_removed", FLOAT64),
        ("fraction_of_cells_without_nucleus", FLOAT64),
        ("fraction_of_nuclei_without_cell", FLOAT64),
        ("fraction_of_nucleus_polygons_removed", FLOAT64),
        ("fraction_predesigned_transcripts_decoded_q20", FLOAT64),
        ("fraction_transcripts_assigned", FLOAT64),
        ("fraction_transcripts_decoded_q20", FLOAT64),
        ("genomic_control_probe_counts_per_control_per_cell", FLOAT64),
        ("median_custom_genes_per_cell", FLOAT64),
        ("median_custom_transcripts_per_cell", FLOAT64),
        ("median_genes_per_cell", FLOAT64),
        ("median_predesigned_genes_per_cell", FLOAT64),
        ("median_predesigned_transcripts_per_cell", FLOAT64),
        ("median_transcripts_per_cell", FLOAT64),
        ("negative_control_codeword_rate", FLOAT64),
        ("negative_control_probe_counts_per_control_per_cell", FLOAT64),
        ("negative_control_probe_rate", FLOAT64),
        ("nuclear_transcripts_per_100um2", FLOAT64),
        ("num_cells_detected", UINT64),
        ("number_of_cell_multi_polygons", UINT64),
        ("number_of_cell_non_simple_polygons", UINT64),
        ("number_of_nucleus_multi_polygons", UINT64),
        ("number_of_nucleus_non_simple_polygons", UINT64),
        ("region_area", FLOAT64),
        ("segmented_cell_boundary_count", UINT64),
        ("segmented_cell_boundary_frac", FLOAT64),
        ("segmented_cell_imported_count", UINT64),
        ("segmented_cell_imported_frac", FLOAT64),
        ("segmented_cell_interior_count", UINT64),
        ("segmented_cell_interior_frac", FLOAT64),
        ("segmented_cell_nuc_expansion_count", UINT64),
        ("segmented_cell_nuc_expansion_frac", FLOAT64),
        ("segmented_cell_stain_frac", FLOAT64),
        ("thickness_transcripts_high_quality", FLOAT64),
        ("total_cell_area", FLOAT64),
        ("total_high_quality_decoded_transcripts", UINT64),
    ]
)
SELECTION_TYPES = {"Selection": STRING, "X": FLOAT64, "Y": FLOAT64, "Class": STRING, "Color": STRING}

CELL_ID = "cell_id"
CELL_FLOATS = ("x_centroid", "y_centroid", "cell_area", "nucleus_area")
CELL_REQUIRED_COUNTS = ("transcript_counts", "control_probe_counts", "control_codeword_counts", "total_counts")
CELL_OPTIONAL_COUNTS = (
    "unassigned_codeword_counts",
    "deprecated_codeword_counts",
    "genomic_control_counts",
    "nucleus_count",
)
CIRCLE_COLUMNS = (CELL_ID, "x_centroid", "y_centroid", "cell_area")
CELL_REQUIRED = (CELL_ID, *CELL_FLOATS, *CELL_REQUIRED_COUNTS)
# Documented cells-table columns the reader relies on by name; XOA 2.0+ adds the
# segmentation method.
CELL_COLUMNS = (*CELL_REQUIRED, *CELL_OPTIONAL_COUNTS, "segmentation_method", "z_level")
# Observation columns the reader adds; a cells table must not already have them.
READER_OBS = ("label_id", "nucleus_centroid_x", "nucleus_centroid_y", "region")

VERTICES = ("vertex_x", "vertex_y")
LABEL_ID = "label_id"
BOUNDARY_REQUIRED = (CELL_ID, *VERTICES)

BARCODE = "Barcode"
CLUSTER = "Cluster"
type AnalysisKind = Literal["clustering", "pca", "umap", "diffexp"]
_ANALYSIS_PROJECTION_PREFIXES = {"pca": "PC", "umap": "UMAP"}
_DECIMAL_ID = r"-1|[0-9]+"
_MIN_PROJECTION_COLUMNS = 2

# Documented transcript columns; later builds add the optional ones. Unknown
# columns are not projected, so a new format adds its columns here explicitly.
TRANSCRIPT_REQUIRED: dict[str, pa.DataType] = {
    "transcript_id": pa.uint64(),
    CELL_ID: STRING,
    "overlaps_nucleus": pa.uint8(),
    "feature_name": STRING,
    "x_location": FLOAT32,
    "y_location": FLOAT32,
    "z_location": FLOAT32,
    "qv": FLOAT32,
}
TRANSCRIPT_OPTIONAL: dict[str, pa.DataType] = {
    "fov_name": STRING,
    "nucleus_distance": FLOAT32,
    "codeword_index": pa.uint32(),
    "codeword_category": STRING,
    "is_gene": pa.bool_(),
}


def validate_header(names: Sequence[str], required: Sequence[str]) -> None:
    """Reject empty, duplicate or missing required column names."""
    if any(not name for name in names) or len(set(names)) != len(names):
        message = f"Expected unique nonempty column names. Found columns {list(names)!r}."
        raise ReaderFormatError(message)
    missing = [name for name in required if name not in names]
    if missing:
        message = f"Expected columns {list(required)!r}. Found missing columns {missing!r}."
        raise ReaderFormatError(message)


def summary_columns(  # noqa: PLR0913, RUF100 - Native metadata and the external error boundary.
    shape: tuple[int, ...], dtype: np.dtype[np.generic], columns: JSON, n_cells: int
) -> tuple[str, ...]:
    """Require named float64 native summary storage before reading or converting values."""
    if not isinstance(columns, list) or shape != (n_cells, len(columns)):
        message = f"Expected one named column per value. Found cell_summary of shape {shape} with columns {columns!r}."
        raise ReaderFormatError(message)
    names = tuple(name for name in columns if isinstance(name, str))
    if len(names) != len(columns):
        message = f"Expected string column names. Found cell_summary columns {columns!r}."
        raise ReaderFormatError(message)
    validate_header(names, ("nucleus_centroid_x", "nucleus_centroid_y"))
    if dtype.kind != "f" or dtype.itemsize != np.dtype(np.float64).itemsize:
        message = f"Expected float64 cell_summary storage. Found cell_summary dtype {dtype}."
        raise ReaderFormatError(message)
    return names


_REPORT_TEXT = ("Feature ID", "Feature Name")
_STATISTICS = ("Mean Counts", "Log2 fold change", "Adjusted p value")


def _report_schema(names: Sequence[str]) -> pa.Schema:
    """Bind the physical header by name and require complete cluster statistic groups."""
    validate_header(names, _REPORT_TEXT)
    clusters = {match[1] for name in names if (match := re.fullmatch(r"Cluster ([1-9][0-9]*) .+", name))}
    expected = {*_REPORT_TEXT, *(f"Cluster {n} {field}" for n in clusters for field in _STATISTICS)}
    if not clusters or set(names) != expected:
        message = (
            f"Expected Feature ID, Feature Name and complete cluster mean, log2 fold change and adjusted p value "
            f"groups. Found header {list(names)!r}."
        )
        raise ReaderFormatError(message)
    return pa.schema([(name, STRING if name in _REPORT_TEXT else FLOAT64) for name in names])


def validate_report(table: pa.Table, feature_ids: pd.Index) -> None:
    """Check original report IDs and numeric domains independently of expression filtering."""
    require_no_nulls(table)
    for name in _REPORT_TEXT:
        if table[name].index("").as_py() >= 0:
            message = f"Expected nonempty feature text. Found empty {name}."
            raise ReaderFormatError(message)
    ids = id_index(table["Feature ID"])
    if not feature_ids.is_unique or not ids.is_unique:
        message = "Expected unique IDs in matrix and report. Found duplicate feature IDs."
        raise ReaderFormatError(message)
    validate_membership(ids, feature_ids, "Feature ID")
    for name in table.column_names:
        if name in _REPORT_TEXT:
            continue
        values = table[name].to_numpy()
        require_finite(values, name)
        if name.endswith("Mean Counts") and (values < 0).any():
            message = f"Expected nonnegative means. Found negative {name}."
            raise ReaderFormatError(message)
        if name.endswith("Adjusted p value") and ((values < 0) | (values > 1)).any():
            message = f"Expected probabilities in [0, 1]. Found out-of-range {name}."
            raise ReaderFormatError(message)


def analysis_schema(names: Sequence[str], kind: AnalysisKind) -> pa.Schema:
    """Bind clustering, projection or report fields in their physical order."""
    if kind == "diffexp":
        return _report_schema(names)
    names = list(names)
    if kind == "clustering":
        if names != [BARCODE, CLUSTER]:
            message = f"Expected Barcode,Cluster. Found header {names!r}."
            raise ReaderFormatError(message)
        return pa.schema([(BARCODE, STRING), (CLUSTER, UINT64)])
    prefix = _ANALYSIS_PROJECTION_PREFIXES[kind]
    expected = [BARCODE, *(f"{prefix}-{index}" for index in range(1, len(names)))]
    if len(names) < _MIN_PROJECTION_COLUMNS or names != expected:
        message = f"Expected Barcode,{prefix}-1,.... Found header {names!r}."
        raise ReaderFormatError(message)
    return pa.schema([(BARCODE, STRING), *((name, FLOAT64) for name in expected[1:])])


def _id_type(family: Family) -> pa.DataType:
    """Return the identifier type: integers before XOA 1.3, text afterwards."""
    return UINT64 if family == "integer_ids" else STRING


def cell_types(family: Family) -> pa.Schema:
    """Return the declared types of the documented cells-table columns."""
    return pa.schema(
        [
            (CELL_ID, _id_type(family)),
            *((name, FLOAT64) for name in CELL_FLOATS),
            *((name, UINT64) for name in (*CELL_REQUIRED_COUNTS, *CELL_OPTIONAL_COUNTS)),
            ("segmentation_method", STRING),
            ("z_level", FLOAT64),
        ]
    )


def boundary_types(family: Family) -> pa.Schema:
    """Return the declared types of the boundary vertex columns."""
    return pa.schema(
        [(CELL_ID, _id_type(family)), (VERTICES[0], FLOAT32), (VERTICES[1], FLOAT32), (LABEL_ID, pa.uint32())]
    )


def transcript_types(family: Family) -> pa.Schema:
    """Return the declared transcript types, retaining signed unassigned ``-1`` IDs."""
    assignment_type = pa.int64() if family == "integer_ids" else STRING
    return pa.schema((TRANSCRIPT_REQUIRED | {CELL_ID: assignment_type} | TRANSCRIPT_OPTIONAL).items())


def header_types(names: Sequence[str], declared: pa.Schema, *, keep_extra: bool) -> dict[str, pa.DataType]:
    """Project in schema order or retain the full header in file order with extra CSV fields as text."""
    if not keep_extra:
        return {field.name: field.type for field in declared if field.name in names}
    types = {field.name: field.type for field in declared}
    return {name: types.get(name, STRING) for name in names}


def cast_column(column: pa.ChunkedArray, kind: pa.DataType, name: str) -> pa.ChunkedArray:
    """Cast to the vendor type with Arrow's checked casts.

    Floating coordinates intentionally normalize to the declared float32 type;
    Arrow permits that rounding. Integer casts reject overflow and truncation.
    """
    if column.type == kind:
        return column
    try:
        return pc.cast(column, kind)
    except (pa.ArrowInvalid, pa.ArrowNotImplementedError) as error:
        message = f"Expected {name} as {kind}. Found {name} of type {column.type}."
        raise ReaderFormatError(message) from error


def validate_parquet_types(source: pa.Schema, declared: pa.Schema) -> None:
    """Check native physical types of projected fields without decoding values."""
    for field in declared:
        index = source.get_field_index(field.name)
        if index == -1:
            continue
        stored = source.field(index).type
        if not _compatible_parquet_type(stored, field):
            message = (
                f"Expected a source representation of {field.name} as {field.type}. "
                f"Found {field.name} of type {stored} in Parquet footer."
            )
            raise ReaderFormatError(message)


def _compatible_parquet_type(stored: pa.DataType, field: pa.Field) -> bool:
    """Check whether the stored Parquet type can be decoded as the declared field."""
    if stored == field.type:
        return True
    if pa.types.is_string(field.type):
        return stored in _TEXT_STORAGE
    if field.name == CELL_ID:
        return pa.types.is_integer(stored)
    if pa.types.is_boolean(field.type):
        return False
    # Numeric fields use Arrow's checked casts. A dictionary of native
    # numbers remains numeric, and null-only optional columns are valid.
    physical = stored.value_type if isinstance(stored, pa.DictionaryType) else stored
    return pa.types.is_integer(physical) or pa.types.is_floating(physical) or pa.types.is_null(physical)


def normalize_text(column: pa.ChunkedArray, name: str) -> pa.ChunkedArray:
    """Return non-null ``string`` values; binary text is decoded strictly as UTF-8."""
    kind = column.type
    if kind not in _TEXT_STORAGE:
        message = f"Expected {name} as UTF-8 text. Found {name} of type {kind}."
        raise ReaderFormatError(message)
    try:
        # Arrow validates UTF-8 when casting binary to text.
        values = column if kind == STRING else pc.cast(column, STRING)
    except pa.ArrowInvalid as error:
        message = f"Expected {name} as UTF-8 text. Found {name} that is not UTF-8."
        raise ReaderFormatError(message) from error
    if values.null_count:
        message = f"Expected complete {name} values. Found missing {name} values."
        raise ReaderFormatError(message)
    return values


def normalize_ids(column: pa.ChunkedArray, kind: pa.DataType) -> pa.ChunkedArray:
    """Return non-null identifiers of the declared type: positive ``uint64``, signed assignments or UTF-8 text."""
    if pa.types.is_string(kind):
        text = normalize_text(column, CELL_ID)
        if text.index("").as_py() >= 0:
            message = "Expected nonempty cell IDs. Found empty cell_id."
            raise ReaderFormatError(message)
        return text

    if not pa.types.is_integer(column.type) or column.null_count:
        message = f"Expected non-null integer identifiers. Found identifiers of type {column.type}."
        raise ReaderFormatError(message)
    values = cast_column(column, kind, CELL_ID)
    if pa.types.is_unsigned_integer(kind) and (values.to_numpy() == 0).any():
        message = "Expected positive cell IDs. Found zero cell IDs."
        raise ReaderFormatError(message)
    return values


def decimal_ids(column: pa.ChunkedArray, kind: pa.DataType) -> pa.ChunkedArray:
    """Cast text cell IDs of a CSV to the signed ``kind``; only decimal digits or ``-1`` are accepted.

    Arrow's typed CSV grammar reads hexadecimal and wraps it in a signed type,
    so ``0xffffffffffffffff`` would become ``-1``, the unassigned sentinel.
    Signed CSV identifiers are therefore read as text and checked here; the
    cast rejects values outside ``kind``.
    """
    if not arrow_series(column).str.fullmatch(_DECIMAL_ID).all():
        message = "Expected decimal cell IDs or -1. Found cell_id values other than decimal digits or -1."
        raise ReaderFormatError(message)
    try:
        return pc.cast(column, kind)
    except pa.ArrowInvalid as error:
        message = f"Expected cell_id as {kind}. Found cell_id values outside {kind}."
        raise ReaderFormatError(message) from error


def arrow_series(column: pa.Array | pa.ChunkedArray) -> pd.Series:
    """Preserve the Arrow dtype when exposing values as a pandas series."""
    return pd.Series(pd.arrays.ArrowExtensionArray(column))


def id_index(column: pa.Array | pa.ChunkedArray) -> pd.Index:
    """Keep normalized identifiers in an Arrow-backed index for exact lookups."""
    return pd.Index(arrow_series(column))


def integer_ids(text: pd.Index) -> pd.Index:
    """Parse canonical decimal identifiers (XOA 1.0-1.2 barcodes) to positive uint64 exactly."""
    try:
        values = id_index(pc.cast(pa.array(text), UINT64))
    except pa.ArrowInvalid as error:
        message = "Expected decimal integer cell IDs. Found non-integer cell IDs."
        raise ReaderFormatError(message) from error
    if not values.astype("str").equals(text.astype("str")):
        message = "Expected canonical decimal cell IDs. Found non-canonical integer cell IDs."
        raise ReaderFormatError(message)
    if (values == 0).any():
        message = "Expected positive cell IDs. Found zero cell IDs."
        raise ReaderFormatError(message)
    return values


def validate_membership(values: pd.Index, vocabulary: pd.Index, name: str) -> None:
    """Check the source's distinct identifiers against the complete vocabulary."""
    unknown = vocabulary.get_indexer(values) < 0
    if unknown.any():
        examples = values[unknown][:5].tolist()
        message = f"Expected {name} values from the count matrix. Found unknown {name} values {examples!r}."
        raise ReaderFormatError(message)


def require_finite(values: NDArray[np.floating], name: str, *, allow_nan: bool = False) -> None:
    """Reject infinite values, and NaN unless the column documents it."""
    invalid = np.isinf(values) if allow_nan else ~np.isfinite(values)
    if invalid.any():
        message = f"Expected finite {name} values. Found nonfinite {name} values."
        raise ReaderFormatError(message)


def _validate_cell_measurements(table: pa.Table, required: Sequence[str]) -> None:
    """Check selected centroids and areas, allowing missing nucleus areas."""
    for name in CELL_FLOATS:
        if name not in required:
            continue
        values = table[name].to_numpy()
        require_finite(values, name, allow_nan=name == "nucleus_area")
        if name in ("cell_area", "nucleus_area") and (values < 0).any():
            message = f"Expected nonnegative {name}. Found negative {name} values."
            raise ReaderFormatError(message)


def normalize_cell_table(
    table: pa.Table,
    declared: pa.Schema,
    *,
    required: Sequence[str],
) -> tuple[pa.Table, pd.Index]:
    """Normalize cell fields in source order, treating null nucleus areas as NaN.

    Return the normalized table and a unique index of cell IDs. Apply
    domain checks to the required projection so circle-only reads need
    no unrelated annotations.
    """
    for field in declared:
        index = table.schema.get_field_index(field.name)
        if index == -1 or field.name == CELL_ID:
            continue
        if field.name == "segmentation_method":
            column = normalize_text(table[field.name], field.name)
        else:
            column = cast_column(table[field.name], field.type, field.name)
        if field.name == "z_level":
            require_finite(column.drop_null().to_numpy(), field.name)
        if field.name == "nucleus_area":
            # Writers store missing nucleus areas as null or NaN. Normalize both to NaN.
            column = column.fill_null(float("nan"))
        table = table.set_column(index, field.name, column)

    cell_column = normalize_ids(table[CELL_ID], declared.field(CELL_ID).type)
    table = table.set_column(table.schema.get_field_index(CELL_ID), CELL_ID, cell_column)
    if any(table[name].null_count for name in required if name != CELL_ID):
        message = "Expected complete cell records. Found missing required values."
        raise ReaderFormatError(message)

    _validate_cell_measurements(table, required)

    ids = id_index(cell_column)
    if not ids.is_unique:
        message = "Expected one row per cell. Found repeated cell IDs."
        raise ReaderFormatError(message)
    return table, ids


def require_no_nulls(table: pa.Table) -> None:
    """Reject nulls; Xenium writes none in the projected columns."""
    missing = [name for name in table.column_names if table.column(name).null_count]
    if missing:
        message = f"Expected complete source records. Found missing values in {missing!r}."
        raise ReaderFormatError(message)


# Level-zero column counts and storage types. XOA widened codewords within
# archive major 5. The tile metadata declares the width used by this archive.
EXPLORER_ARRAYS: dict[str, tuple[int, tuple[str, ...]]] = {
    "location": (3, ("<f4",)),
    "quality_score": (1, ("<f4",)),
    "gene_identity": (1, ("<u2",)),
    "codeword_identity": (2, ("<u2", "<u4")),
    "id": (2, ("<u4",)),
    "uuid": (2, ("<u4",)),
}
