"""CosMx Arrow types, semantic validation and printed placement precision.

Arrow parses numeric fields directly to their declared widths. Placement
coordinates retain their source spelling to derive printed rounding
intervals; other annotations remain typed throughout ingestion. Named fields
accept any order and additional columns, with unique nonempty names without NUL.

Schemas (``<prefix>_<suffix>.csv`` or ``.csv.gz``)::

    exprMat_file         fov, cell_ID and one count column per feature
                         (genes, negative probes, system controls) in source order
    metadata_file        fov, cell_ID, CenterX_local_px, CenterY_local_px,
                         CenterX_global_px, CenterY_global_px, any annotations
    fov_positions_file   fov, x_px, y_px                       (2021 release)
                         FOV, x_global_px, y_global_px, ...    (AtoMx with pixels)
                         FOV, X_mm, Y_mm, ...                  (millimetres only)
    tx_file              fov, cell_ID, x_local_px, y_local_px, x_global_px,
                         y_global_px, target, optional z, CellComp and cell

Values:

- ``fov`` is an integer of at least 1. ``cell_ID`` is an integer of at least 0
  in counts and transcripts, where 0 marks per-FOV background or an unassigned
  transcript, and at least 1 in metadata. Both use uint64 without a floating
  or signed intermediate. Counts are uint64 as well.
- Arrow's typed numeric grammar applies: spaces and tabs are trimmed, integers
  accept hexadecimal and reject ``2.0``, ``2e0``, ``+1`` and separators.
  Floats round directly to float64; required coordinates must be finite.
- Placement coordinates are plain decimal text. Half a unit in their last
  printed decimal place is their rounding bound; it must be finite and positive.
- Metadata annotations named ``Area``, ``Area.um2``, ``AspectRatio``,
  ``Width``, ``Height``, ``Mean.*`` and ``Max.*`` are nullable float64, with
  empty fields and ``NA`` missing; every other annotation stays exact text.
- ``z`` is the vendor's integer slice number in arbitrary units and can be
  negative. Arrow reads its hexadecimal spellings above
  ``0x7fffffffffffffff`` as wrapped negative values, which cannot be detected.

References
----------
Comparison of the 2021 and AtoMx export columns.
https://nanostring-biostats.github.io/CosMx-Analysis-Scratch-Space/posts/flat-file-exports/flat-files-compare.html
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.names import sanitize_column_names

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt


FOV = "fov"
CELL_ID = "cell_ID"
CELL = "cell"
REGION_KEY = "region"
FRAME_KEY = "spatial_pixel_frame"
CENTERS = ("CenterX_local_px", "CenterY_local_px", "CenterX_global_px", "CenterY_global_px")
_KEYS = (FOV, CELL_ID)
_ADDED_COLUMNS = (REGION_KEY, FRAME_KEY)
_TRANSCRIPT_REQUIRED = pa.schema(
    [
        ("x_global_px", pa.float64()),
        ("y_global_px", pa.float64()),
        ("target", pa.string()),
        (FOV, pa.uint64()),
        (CELL_ID, pa.uint64()),
        ("x_local_px", pa.float64()),
        ("y_local_px", pa.float64()),
    ]
)
_TRANSCRIPT_OPTIONAL = pa.schema([("z", pa.int64()), ("CellComp", pa.string()), (CELL, pa.string())])

_MORPHOLOGY = {"Area", "Area.um2", "AspectRatio", "Width", "Height"}
_SLIDE = "slide_ID"
_SEGMENTATION = "cellSegmentationSetId"
_TEXT_ANNOTATIONS = {
    CELL,
    "cell_id",
    _SLIDE,
    _SEGMENTATION,
    "cellSegmentationSetName",
    "Run_Tissue_name",
    "Panel",
    *CENTERS,
}
_FOV_POSITION_PIXELS = (("x_px", "y_px"), ("x_global_px", "y_global_px"))
_FOV_POSITION_STAGE = (("X_mm", "Y_mm"), ("x_global_mm", "y_global_mm"))
_DECIMAL = r"[+-]?(?:\d+(?:\.(?P<fraction>\d*))?|\.(?P<leading>\d+))(?:[eE](?P<exponent>[+-]?\d+))?"
_MIN_HALF_POWER, _MAX_HALF_POWER = -323, 308
# Round each representable decimal half-unit once; halving a rounded power of
# ten can misround by one float64 step, including at subnormal widths.
_HALF_UNITS = np.array([float(f"5e{power - 1}") for power in range(_MIN_HALF_POWER, _MAX_HALF_POWER + 1)])


def validate_label_ids(cell_ids: pd.Index, dtype: np.dtype[np.generic]) -> None:
    """Require positive cell IDs to fit their FOV's inspected integer label dtype."""
    maximum = int(cell_ids.max()) if len(cell_ids) else 0
    limit = np.iinfo(dtype.str).max
    if maximum > limit:
        message = (
            f"Expected cell_ID values representable by the target labels (at most {limit}). "
            f"Found cell_ID {maximum} outside the {dtype} label range."
        )
        raise ReaderFormatError(message)


def _validate_columns(columns: Sequence[str]) -> None:
    """Reject empty or NUL-containing names; ``csv_header`` already rejects repeated names."""
    invalid = [i for i, name in enumerate(columns, start=1) if not name or "\x00" in name]
    if not columns or invalid:
        message = (
            f"Expected nonempty field names without NUL. Found {len(columns)} fields, invalid positions {invalid[:5]}."
        )
        raise ReaderFormatError(message)


def _require(columns: Sequence[str], required: Sequence[str]) -> None:
    """Require named fields, accepting any order and additional fields."""
    _validate_columns(columns)
    missing = [name for name in required if name not in columns]
    if missing:
        message = f"Expected columns {list(required)!r}. Found missing columns {missing!r}."
        raise ReaderFormatError(message)


def _measurement(name: str) -> bool:
    """Recognize the same quantitative annotations in metadata and matrix headers."""
    statistic, _, channel = name.partition(".")
    return name in _MORPHOLOGY or (statistic in {"Mean", "Max"} and bool(channel))


def count_features(columns: Sequence[str]) -> tuple[str, ...]:
    """Reject known annotation fields and preserve all remaining non-ID columns as targets."""
    _require(columns, _KEYS)
    features = tuple(name for name in columns if name not in _KEYS)
    for name in features:
        if name in _TEXT_ANNOTATIONS or _measurement(name):
            message = f"Expected only fov, cell_ID and target columns. Found annotation {name!r}."
            raise ReaderFormatError(message)
    if not features:
        message = "Expected at least one target column. Found no count features."
        raise ReaderFormatError(message)
    return features


def count_types(features: Sequence[str]) -> pa.Schema:
    """Declare exact unsigned keys and every count feature in source order."""
    return pa.schema([(name, pa.uint64()) for name in (*_KEYS, *features)])


def metadata_types(columns: Sequence[str], *, table: bool = True, points: bool = False) -> pa.Schema:
    """Keep printed centres and text annotations literal while typing IDs and measurements."""
    required = (*_KEYS, *CENTERS)
    _require(columns, required)
    if not table:
        common = {*required, _SLIDE, _SEGMENTATION}
        if points:
            common.add(CELL)
        columns = [name for name in columns if name in common]

    for name in _ADDED_COLUMNS:
        if name in columns:
            message = f"Expected no column the reader adds to obs. Found a source {name!r} column."
            raise ReaderFormatError(message)

    fields: list[pa.Field] = []
    for name in columns:
        if name in _KEYS:
            dtype = pa.uint64()
        elif _measurement(name):
            dtype = pa.float64()
        else:
            # Placement uses the precision of the printed coordinates.
            dtype = pa.string()
        fields.append(pa.field(name, dtype))
    return pa.schema(fields)


def cell_keys(fovs: pd.Index, identifiers: pd.Index) -> pd.MultiIndex:
    """Validate the exact compound key of one count or metadata population."""
    keys = pd.MultiIndex.from_arrays([fovs, identifiers])
    if keys.has_duplicates:
        message = "Expected one row per cell. Found duplicate (fov, cell_ID) keys."
        raise ReaderFormatError(message)
    return keys


def _validate_acquisition(obs: pd.DataFrame) -> None:
    """Check declared slide IDs across all cells and segmentation IDs within each field."""
    if _SLIDE in obs and len(obs.loc[obs[_SLIDE].ne(""), _SLIDE].unique()) > 1:
        message = "Expected one slide per acquisition. Found conflicting slide_ID values."
        raise ReaderFormatError(message)
    if _SEGMENTATION in obs:
        declared = obs.loc[obs[_SEGMENTATION].ne(""), [FOV, _SEGMENTATION]]
        if declared.groupby(FOV, sort=False)[_SEGMENTATION].nunique().gt(1).any():
            message = "Expected one segmentation per FOV. Found conflicting cellSegmentationSetId values."
            raise ReaderFormatError(message)


def normalize_cell_metadata(records: pa.Table) -> tuple[pd.DataFrame, pd.MultiIndex]:
    """Validate cell identities and return typed observation annotations and their exact keys.

    Input rows must describe one acquisition and at most one segmentation
    per FOV. Keep the original row order and literal vendor IDs. A repeated
    ``cell_id`` annotation may be discarded only when it exactly matches
    ``cell`` across the complete population.
    """
    for name in _KEYS:
        require_positive(records[name], name)

    numeric = [field.name for field in records.schema if pa.types.is_floating(field.type)]
    text = [field.name for field in records.schema if pa.types.is_string(field.type) and field.name not in CENTERS]
    for name in numeric:
        require_finite(records[name], name, nullable=True)
        if (
            name in _MORPHOLOGY
            and (minimum := pc.call_function("min", [records[name]]).as_py()) is not None
            and minimum < 0
        ):
            message = f"Expected nonnegative {name}. Found {name} minimum {minimum}."
            raise ReaderFormatError(message)
    for name in text:
        require_text(records[name], name)

    obs = records.select([*_KEYS, *numeric, *text]).to_pandas(types_mapper=pd.ArrowDtype)
    keys = cell_keys(pd.Index(obs[FOV].array), pd.Index(obs[CELL_ID].array))

    _validate_acquisition(obs)
    reserved = [*_KEYS, *_ADDED_COLUMNS]
    if CELL in obs:
        if obs[CELL].eq("").any() or not obs[CELL].is_unique:
            message = "Expected unique nonempty 'cell' values. Found missing or repeated vendor cell IDs."
            raise ReaderFormatError(message)
        # AtoMx can repeat the exact vendor ID. Independent spellings remain annotations.
        if "cell_id" in obs and obs["cell_id"].equals(obs[CELL]):
            obs = obs.drop(columns="cell_id")
        reserved.append(CELL)
    obs.columns = sanitize_column_names(
        list(obs.columns), source="cosmx: the cell metadata CSV header", reserved=reserved
    )
    return obs, keys


def fov_position_types(columns: Sequence[str]) -> pa.Schema | None:
    """Return the pixel coordinate schema or ``None`` for a stage-only header.

    A complete stage pair may accompany pixel coordinates but supplies no
    pixel calibration. Reject incomplete or competing pairs even if another
    pair would suffice for registration.
    """
    _validate_columns(columns)
    identifiers = [name for name in (FOV, "FOV") if name in columns]
    if len(identifiers) != 1:
        message = f"Expected exactly one 'fov' or 'FOV' field. Found columns {list(columns[:10])!r}."
        raise ReaderFormatError(message)

    names = set(columns)

    def coordinate_pair(pairs: tuple[tuple[str, str], ...], unit: str) -> tuple[str, str] | None:
        matches = [pair for pair in pairs if not names.isdisjoint(pair)]
        if len(matches) > 1:
            message = f"Expected one x/y {unit} pair. Found competing pairs {matches!r}."
            raise ReaderFormatError(message)
        if matches and not names.issuperset(matches[0]):
            message = f"Expected both x and y fields. Found incomplete position pair {matches[0]!r}."
            raise ReaderFormatError(message)
        return matches[0] if matches else None

    pixels = coordinate_pair(_FOV_POSITION_PIXELS, "pixel")
    stage = coordinate_pair(_FOV_POSITION_STAGE, "millimetre")
    if not pixels and not stage:
        message = (
            f"Expected a complete pixel or millimetre x/y position pair. "
            f"Found columns {list(columns[:10])!r} without recognized coordinates."
        )
        raise ReaderFormatError(message)
    return pa.schema([(identifiers[0], pa.uint64()), *((name, pa.string()) for name in pixels)]) if pixels else None


def transcript_types(columns: Sequence[str]) -> pa.Schema:
    """Project typed event fields in normalized output order for both encodings."""
    _require(columns, _TRANSCRIPT_REQUIRED.names)
    return pa.schema([*_TRANSCRIPT_REQUIRED, *(field for field in _TRANSCRIPT_OPTIONAL if field.name in columns)])


def require_text(column: pa.Array | pa.ChunkedArray, name: str) -> None:
    """Reject NUL before a downstream string store can truncate the value."""
    matches = pc.call_function("match_substring", [column], options=pc.MatchSubstringOptions("\x00"))
    if pc.call_function("any", [matches]).as_py():
        message = f"Expected text without embedded NUL. Found NUL in {name!r}."
        raise ReaderFormatError(message)


def validate_events(frame: pd.DataFrame) -> None:
    """Validate identities and finite local and global coordinates in one projected block."""
    require_positive(pa.array(frame[FOV]), FOV)
    for field in _TRANSCRIPT_REQUIRED:
        if pa.types.is_floating(field.type):
            require_finite(pa.array(frame[field.name]), field.name)
    if CELL in frame:
        require_text(pa.array(frame[CELL]), CELL)


def require_positive(column: pa.Array | pa.ChunkedArray, name: str) -> None:
    """Reject missing or zero IDs after unsigned typed ingestion."""
    if column.null_count or pc.call_function("min", [column]).as_py() == 0:
        message = f"Expected positive uint64 {name!r} values. Found missing or zero {name!r}."
        raise ReaderFormatError(message)


def require_finite(column: pa.Array | pa.ChunkedArray, name: str, *, nullable: bool = False) -> None:
    """Validate finite physical values, permitting only declared optional nulls."""
    if (column.null_count and not nullable) or pc.call_function(
        "all", [pc.call_function("is_finite", [column])]
    ).as_py() is False:
        message = f"Expected finite {name!r} values. Found missing or nonfinite {name!r}."
        raise ReaderFormatError(message)


def placement_values(
    column: pa.Array | pa.ChunkedArray, name: str
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return correctly rounded placement coordinates and their original printed half-units."""
    halves = half_units(column, name)
    values = pc.cast(column, pa.float64(), safe=True)
    require_finite(values, name)
    return values.to_numpy(), halves


def half_units(column: pa.Array | pa.ChunkedArray, name: str) -> npt.NDArray[np.float64]:
    """Return half a unit in the last printed decimal place of every source value.

    Each bound is rounded once to float64, independently of how many digits a
    given export happens to print.
    """
    parts = pc.call_function("extract_regex", [column], options=pc.ExtractRegexOptions(f"^{_DECIMAL}$"))
    if parts.null_count:
        message = f"Expected plain decimal coordinates. Found non-decimal {name!r} values."
        raise ReaderFormatError(message)

    fraction, leading, exponent_text = parts.flatten()
    fraction = (
        pc.call_function(
            "add", [pc.call_function("utf8_length", [fraction]), pc.call_function("utf8_length", [leading])]
        )
        .to_numpy()
        .astype(np.int64, copy=False)
    )
    # Optional groups are empty strings; Arrow's integer parser rejects '+'.
    exponent_text = pc.call_function(
        "if_else",
        [
            pc.call_function("equal", [exponent_text, ""]),
            "0",
            pc.call_function("utf8_ltrim", [exponent_text], options=pc.TrimOptions("+")),
        ],
    )
    expected = "finite positive float64 printed rounding half-widths"
    try:
        exponent = pc.cast(exponent_text, pa.int64(), safe=True).to_numpy()
    except pa.ArrowInvalid as error:
        message = f"Expected {expected}. Found unrepresentable {name!r} rounding exponent."
        raise ReaderFormatError(message) from error

    # Compare before subtracting: a very negative exponent must not wrap to a
    # positive power. Powers -323 through 308 have finite positive half-units.
    if (exponent < fraction + _MIN_HALF_POWER).any():
        message = f"Expected {expected}. Found {name!r} rounding half-widths that underflow to zero."
        raise ReaderFormatError(message)
    power = exponent - fraction
    if (power > _MAX_HALF_POWER).any():
        message = f"Expected {expected}. Found nonfinite {name!r} rounding half-widths."
        raise ReaderFormatError(message)
    return _HALF_UNITS[power - _MIN_HALF_POWER]
