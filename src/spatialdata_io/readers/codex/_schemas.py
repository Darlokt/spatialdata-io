"""Validate the CODEX cell-table schema: named fields, cycle channels, IDs, regions and numbers.

A processor-style regional cell table (CSV or FCS) has one row per segmented
cell and these named fields, in any order::

    cell_id        integral cell identifier, unique within the region
    region         one region per table: a positive integer or a name
    x, y           cell position in native region pixels
    cycNNN_chNNN   one integrated intensity per cycle and channel (>= 1 field)
    ...            any further field (tile_num, z, size, tsne_x, ...) is metadata

Only complete ``cyc<digits>_ch<digits>`` names denote expression; a name such as
``cyc001_ch002_note`` is metadata. Compensated intensities may be negative.
Akoya CSV exports may qualify every header as ``short_name:long_label``; the
short names identify fields and the expression long labels become markers.

In a named Processor layout the table's region must agree with the artifact.
For example, a numeric region of 1 and the CSV text ``001`` both identify
``reg001`` there. In a flat CSV the region keeps its source spelling.

Cell IDs are uint64 (zero allowed) in both containers, so CSV and FCS tables
concatenate. CSV coordinates and expression are float64, and regions and
unknown annotations remain literal text. CSV numeric fields follow Arrow's
typed CSV grammar; expression and coordinates must be finite. FCS IDs are cast
exactly from their stored values; other FCS parameters retain their native
numeric widths.

References
----------
https://help.codex.bio/codex/processor/technical-notes/expected-output
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

STRING_DTYPE = pd.ArrowDtype(pa.string())
_CSV_CELL_FIELDS = {"cell_id": pa.uint64(), "region": pa.string(), "x": pa.float64(), "y": pa.float64()}
REQUIRED_COLUMNS = frozenset(_CSV_CELL_FIELDS)
CELL_TABLE_CONTEXT = ReaderErrorContext("codex", "cell table")
_CYCLE_COLUMN = re.compile(r"cyc([0-9]+)_ch([0-9]+)")
_CELL_ID_EXPECTED = "unique uint64 cell identifiers"
_REGION_EXPECTED = "a positive numeric region or portable nonblank CSV region text"


def schema_error(path: ArtifactFile, *, found: str, expected: str) -> ReaderFormatError:
    """Describe a cell-table schema violation."""
    return ReaderFormatError(context=CELL_TABLE_CONTEXT, path=path, found=found, expected=expected)


def cell_columns(columns: list[str], path: ArtifactFile, *, native: bool = False) -> tuple[list[str], list[str]]:
    """Validate source names and separate cycle features from metadata in source order."""
    if (
        not columns
        or any(not isinstance(column, str) or not column or "\x00" in column for column in columns)
        or len(set(columns)) != len(columns)
    ):
        raise schema_error(
            path, found="empty or duplicate column names", expected="nonempty unique source column names"
        )

    if not REQUIRED_COLUMNS.issubset(columns):
        raise schema_error(
            path, found=f"columns {columns!r}", expected=f"required columns {sorted(REQUIRED_COLUMNS)!r}"
        )

    features = []
    for field in columns:
        if match := _CYCLE_COLUMN.fullmatch(field):
            if native and any(not token.strip("0") for token in match.groups()):
                raise schema_error(path, found=field, expected="positive Processor cycle and channel numbers")
            features.append(field)
    if not features:
        raise schema_error(path, found="no cycle channels", expected="at least one cycNNN_chNNN expression column")
    feature_set = set(features)
    return features, [column for column in columns if column not in feature_set]


def csv_column_names(columns: list[str], path: ArtifactFile) -> tuple[list[str], list[str] | None]:
    """Normalize complete Akoya short-name:long-label headers in source order.

    Plain normalized tables retain additional metadata names literally. A
    qualified export must qualify every field; duplicate short names remain
    errors at the ordinary cell-column boundary. Split only the first colon.
    """
    if not columns or not all(":" in column for column in columns):
        for column in columns:
            name, sep, _ = column.partition(":")
            if sep and (name in REQUIRED_COLUMNS or _CYCLE_COLUMN.fullmatch(name)):
                raise schema_error(path, found="mixed qualification", expected="plain or fully qualified fields")
        return columns, None

    names: list[str] = []
    labels: list[str] = []
    for column in columns:
        name, _, label = column.partition(":")
        if not label or "\x00" in label:
            raise schema_error(path, found="empty or NUL-containing long label", expected="nonempty Akoya long labels")
        names.append(name)
        labels.append(label)
    return names, labels


def fcs_cell_ids(values: pd.Series, path: ArtifactFile) -> pd.Series:
    """Cast native FCS cell IDs exactly to uint64; stored floats must be integral and nonnegative."""
    try:
        identifiers = pc.cast(pa.array(values), pa.uint64(), safe=True)
    except pa.ArrowInvalid as error:
        raise schema_error(
            path, found=f"cell_id values that are not uint64 integers ({error})", expected=_CELL_ID_EXPECTED
        ) from error
    if identifiers.null_count:
        raise schema_error(path, found="missing cell_id", expected=_CELL_ID_EXPECTED)
    return pd.Series(identifiers, index=values.index, dtype=pd.ArrowDtype(pa.uint64()))


def region_name(regions: pd.Series, path: ArtifactFile, *, expected_region: str | None = None) -> str:
    """Validate one source region and preserve literal text identifiers.

    In a numbered layout, compare numeric region identifiers without their
    optional prefix or leading zeros. Preserve those distinctions in a flat
    export with no external region constraint.
    """
    if regions.isna().any() or regions.ne(regions.iloc[0]).any():
        raise schema_error(path, found="missing or multiple regions", expected="one non-null region per cell table")

    region = regions.iloc[0]
    if isinstance(region, (int, float, np.integer, np.floating)):
        if isinstance(region, bool) or not np.isfinite(region) or region <= 0 or region != int(region):
            raise schema_error(path, found=f"region {region!r}", expected=_REGION_EXPECTED)
        name = str(int(region))
    elif isinstance(region, str) and re.fullmatch(r"[\w. +()-]+", region) and region.strip(" ."):
        name = region
    else:
        raise schema_error(path, found=f"region {region!r}", expected=_REGION_EXPECTED)

    if expected_region is None or name == expected_region:
        return name
    source_number = re.fullmatch(r"(?:reg)?([0-9]+)", name, re.IGNORECASE)
    expected_number = re.fullmatch(r"reg([0-9]+)", expected_region)
    if (
        source_number is not None
        and expected_number is not None
        and source_number[1].lstrip("0") == expected_number[1].lstrip("0")
    ):
        return name
    raise schema_error(path, found=f"region {name!r}", expected=f"the selected artifact region {expected_region!r}")


def csv_types(columns: list[str], features: list[str]) -> pa.Schema:
    """Declare fixed CSV types after source names and cycle roles were validated."""
    cycle_fields = set(features)
    return pa.schema(
        [(name, pa.float64() if name in cycle_fields else _CSV_CELL_FIELDS.get(name, pa.string())) for name in columns]
    )


def validate_csv_annotations(annotations: pa.Table, path: ArtifactFile) -> None:
    """Reject NUL in source text; typed CSV ingestion validates numeric fields and widths."""
    options = pc.MatchSubstringOptions("\x00")
    for field in annotations.schema:
        if not pa.types.is_string(field.type):
            continue
        matches = pc.call_function("match_substring", [annotations[field.name]], options=options)
        if pc.call_function("any", [matches]).as_py():
            raise schema_error(
                path, found=f"NUL character in {field.name!r}", expected="text fields without NUL characters"
            )


def validate_fcs_metadata(frame: pd.DataFrame, path: ArtifactFile) -> None:
    """Require real numeric types without converting native FCS annotations."""
    for dtype in frame.dtypes:
        if dtype.kind not in "iuf":
            raise schema_error(path, found=f"FCS parameter dtype {dtype}", expected="real numeric event parameters")


def expression_dtype(frame: pd.DataFrame, features: list[str], path: ArtifactFile) -> np.dtype:
    """Choose a real kernel dtype for native FCS buffers or validated XY annotations."""
    dtypes: list[np.dtype] = []
    for column in features:
        dtype = frame[column].dtype
        if isinstance(dtype, pd.ArrowDtype):
            dtype = np.dtype(dtype.pyarrow_dtype.to_pandas_dtype())

        if not isinstance(dtype, np.dtype) or dtype.kind not in "iuf":
            raise schema_error(
                path, found="nonnumeric cycle values or x/y coordinates", expected="finite real numeric values"
            )
        dtypes.append(dtype)

    if len(set(dtypes)) != 1:
        raise schema_error(path, found=f"mixed numeric widths {dtypes}", expected="one native event dtype")
    return dtypes[0]


def validate_observations(observations: pd.DataFrame, path: ArtifactFile) -> npt.NDArray[np.number]:
    """Validate normalized uint64 cell identity and finite region-pixel coordinates."""
    if not observations["cell_id"].is_unique:
        raise schema_error(path, found="duplicate cell_id values", expected=_CELL_ID_EXPECTED)

    coordinates = observations[["x", "y"]].to_numpy(dtype=expression_dtype(observations, ["x", "y"], path))
    if not np.isfinite(coordinates).all():
        raise schema_error(path, found="invalid x/y coordinates", expected="finite real region pixel coordinates")

    return coordinates


def fcs_columns(
    meta: Mapping[str, str], channels: pd.DataFrame, shape: tuple[int, int], path: ArtifactFile
) -> list[str]:
    """Check original FCS declarations before using the decoder's normalized channel index."""
    rows, width = shape
    if meta.get("mode", "").upper() != "L" or not re.fullmatch("0+", meta.get("nextdata", "")):
        raise schema_error(path, found="invalid MODE or NEXTDATA", expected="one list-mode FCS dataset")
    if not rows:
        raise schema_error(path, found="no cells", expected="a nonempty cell population")
    if meta.get("tot", "").lstrip("0") != str(rows) or meta.get("par", "").lstrip("0") != str(width):
        raise schema_error(
            path, found=f"decoded shape {shape}", expected=f"$TOT={meta.get('tot')} and $PAR={meta.get('par')}"
        )

    ordinals = range(1, width + 1)
    names = {f"p{i}n" for i in ordinals}
    labels = {f"p{i}s" for i in ordinals}
    # readfcs drops orphan PnS entries from channels and inserts empty missing labels.
    declared = {k for k in meta if re.fullmatch(r"p[0-9]+[ns]", k)}
    if not names <= declared <= names | labels or channels.index.tolist() != list(ordinals):
        raise schema_error(
            path,
            found=f"parameter declarations {sorted(declared)}",
            expected=f"PnN and optional PnS ordinals 1 through {width}",
        )

    columns = [meta[f"p{i}n"] for i in ordinals]
    if "PnN" not in channels or columns != channels["PnN"].tolist():
        raise schema_error(path, found="inconsistent FCS parameters", expected="one ordered PnN per event channel")
    return columns
