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
numeric widths. Check the six-byte FCS identifier before decoding events.
The decoder exposes only the three version bytes after the signature.

References
----------
- `Akoya, Processor cell fields
  <https://help.codex.bio/codex/processor/technical-notes/fcs-format>`_
- `ISAC, FCS 3.1, section 3.1.1
  <https://www.citometriagic.it/wp-content/uploads/2025/02/FCS_3_1.pdf#page=6>`_
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity
from spatialdata_io.readers._utils.table.annotations import reject_nul

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt


STRING_DTYPE = pd.ArrowDtype(pa.string())
_CSV_CELL_FIELDS = {"cell_id": pa.uint64(), "region": pa.string(), "x": pa.float64(), "y": pa.float64()}
REQUIRED_COLUMNS = tuple(_CSV_CELL_FIELDS)
CELL_TABLE = SourceIdentity("codex", "cell table")
_CYCLE_COLUMN = re.compile(r"cyc([0-9]+)_ch([0-9]+)")
_CELL_ID_EXPECTED = "unique uint64 cell identifiers"
_REGION_EXPECTED = "a positive numeric region or portable nonblank CSV region text"


def cell_columns(columns: list[str], *, native: bool = False) -> tuple[list[str], list[str]]:
    """Validate source names and separate cycle features from metadata in source order."""
    if (
        not columns
        or any(not isinstance(column, str) or not column or "\x00" in column for column in columns)
        or len(set(columns)) != len(columns)
    ):
        message = "Expected nonempty unique source column names. Found empty or duplicate column names."
        raise ReaderFormatError(message)

    if not _CSV_CELL_FIELDS.keys() <= set(columns):
        message = f"Expected required columns {sorted(REQUIRED_COLUMNS)!r}. Found columns {columns!r}."
        raise ReaderFormatError(message)

    features: dict[tuple[str, str], str] = {}
    metadata = []
    for field in columns:
        match = _CYCLE_COLUMN.fullmatch(field)
        if match is None:
            metadata.append(field)
            continue
        # Compare numeric slots without narrowing arbitrarily long decimal identifiers.
        slot = match[1].lstrip("0"), match[2].lstrip("0")
        if native and not all(slot):
            message = f"Expected positive Processor cycle and channel numbers. Found {field}."
            raise ReaderFormatError(message)
        if slot in features:
            message = f"Expected unique cycle/channel pairs. Found {features[slot]} and {field}."
            raise ReaderFormatError(message)
        features[slot] = field
    if not features:
        message = "Expected at least one cycNNN_chNNN expression column. Found no cycle channels."
        raise ReaderFormatError(message)
    return list(features.values()), metadata


def csv_column_names(columns: list[str]) -> tuple[list[str], list[str] | None]:
    """Normalize complete Akoya short-name:long-label headers in source order.

    Plain normalized tables retain additional metadata names literally. A
    qualified export must qualify every field; duplicate short names remain
    errors at the ordinary cell-column boundary. Split only the first colon.
    """
    if not columns or not all(":" in column for column in columns):
        for column in columns:
            name, sep, _ = column.partition(":")
            if sep and (name in REQUIRED_COLUMNS or _CYCLE_COLUMN.fullmatch(name)):
                message = "Expected plain or fully qualified fields. Found mixed qualification."
                raise ReaderFormatError(message)
        return columns, None

    names: list[str] = []
    labels: list[str] = []
    for column in columns:
        name, _, label = column.partition(":")
        if not label or "\x00" in label:
            message = "Expected nonempty Akoya long labels. Found empty or NUL-containing long label."
            raise ReaderFormatError(message)
        names.append(name)
        labels.append(label)
    return names, labels


def fcs_cell_ids(values: pd.Series) -> pd.Series:
    """Cast native FCS cell IDs exactly to uint64; stored floats must be integral and nonnegative."""
    try:
        identifiers = pc.cast(pa.array(values), pa.uint64(), safe=True)
    except pa.ArrowInvalid as error:
        message = f"Expected {_CELL_ID_EXPECTED}. Found cell_id values that are not uint64 integers ({error})."
        raise ReaderFormatError(message) from error
    if identifiers.null_count:
        message = f"Expected {_CELL_ID_EXPECTED}. Found missing cell_id."
        raise ReaderFormatError(message)
    return pd.Series(identifiers, index=values.index, dtype=pd.ArrowDtype(pa.uint64()))


def portable_region(name: str) -> bool:
    """Apply the same text grammar to scan stems, selectors and literal cell regions."""
    return bool(name.strip(" .") and re.fullmatch(r"[\w.+ ()-]+", name))


def region_name(regions: pd.Series, *, expected_region: str | None = None) -> str:
    """Validate one source region and preserve literal text identifiers.

    In a numbered layout, compare numeric region identifiers without their
    optional prefix or leading zeros. Preserve those distinctions in a flat
    export with no external region constraint.
    """
    if regions.isna().any() or regions.ne(regions.iloc[0]).any():
        message = "Expected one non-null region per cell table. Found missing or multiple regions."
        raise ReaderFormatError(message)

    region = regions.iloc[0]
    if isinstance(region, (int, float, np.integer, np.floating)):
        if isinstance(region, bool) or not np.isfinite(region) or region <= 0 or region != int(region):
            message = f"Expected {_REGION_EXPECTED}. Found region {region!r}."
            raise ReaderFormatError(message)
        name = str(int(region))
    elif isinstance(region, str) and portable_region(region):
        name = region
    else:
        message = f"Expected {_REGION_EXPECTED}. Found region {region!r}."
        raise ReaderFormatError(message)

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
    message = f"Expected the selected artifact region {expected_region!r}. Found region {name!r}."
    raise ReaderFormatError(message)


def csv_types(columns: list[str], features: list[str]) -> pa.Schema:
    """Declare fixed CSV types after source names and cycle roles were validated."""
    cycle_fields = set(features)
    return pa.schema(
        [(name, pa.float64() if name in cycle_fields else _CSV_CELL_FIELDS.get(name, pa.string())) for name in columns]
    )


def validate_csv_annotations(annotations: pa.Table) -> None:
    """Reject NUL in source text; typed CSV ingestion validates numeric fields and widths."""
    for field in annotations.schema:
        if pa.types.is_string(field.type):
            reject_nul(annotations[field.name], field.name)


def validate_fcs_metadata(frame: pd.DataFrame) -> None:
    """Require real numeric types without converting native FCS annotations."""
    for dtype in frame.dtypes:
        if dtype.kind not in "iuf":
            message = f"Expected real numeric event parameters. Found FCS parameter dtype {dtype}."
            raise ReaderFormatError(message)


def expression_dtype(frame: pd.DataFrame, features: list[str]) -> np.dtype:
    """Choose a real kernel dtype for native FCS buffers or validated XY annotations."""
    dtypes: list[np.dtype] = []
    for column in features:
        dtype = frame[column].dtype
        if isinstance(dtype, pd.ArrowDtype):
            dtype = np.dtype(dtype.pyarrow_dtype.to_pandas_dtype())

        if not isinstance(dtype, np.dtype) or dtype.kind not in "iuf":
            message = "Expected finite real numeric values. Found nonnumeric cycle values or x/y coordinates."
            raise ReaderFormatError(message)
        dtypes.append(dtype)

    if len(set(dtypes)) != 1:
        message = f"Expected one native event dtype. Found mixed numeric widths {dtypes}."
        raise ReaderFormatError(message)
    return dtypes[0]


def validate_observations(observations: pd.DataFrame) -> npt.NDArray[np.number]:
    """Validate normalized uint64 cell identity and finite region-pixel coordinates."""
    if not observations["cell_id"].is_unique:
        message = f"Expected {_CELL_ID_EXPECTED}. Found duplicate cell_id values."
        raise ReaderFormatError(message)

    coordinates = observations[["x", "y"]].to_numpy(dtype=expression_dtype(observations, ["x", "y"]))
    if not np.isfinite(coordinates).all():
        message = "Expected finite real region pixel coordinates. Found invalid x/y coordinates."
        raise ReaderFormatError(message)

    return coordinates


def validate_fcs_identifier(identifier: bytes) -> None:
    """Require the full FCS signature and version without restricting producer releases."""
    if not re.fullmatch(rb"FCS[0-9]\.[0-9]", identifier):
        message = f"Expected an FCS version identifier such as FCS3.1. Found {identifier!r}."
        raise ReaderFormatError(message)


def fcs_columns(meta: Mapping[str, str], channels: pd.DataFrame, shape: tuple[int, int]) -> list[str]:
    """Check original FCS declarations before using the decoder's normalized channel index."""
    rows, width = shape
    if meta.get("mode", "").upper() != "L" or not re.fullmatch("0+", meta.get("nextdata", "")):
        message = "Expected one list-mode FCS dataset. Found invalid MODE or NEXTDATA."
        raise ReaderFormatError(message)
    if not rows:
        message = "Expected a nonempty cell population. Found no cells."
        raise ReaderFormatError(message)
    if meta.get("tot", "").lstrip("0") != str(rows) or meta.get("par", "").lstrip("0") != str(width):
        message = f"Expected $TOT={meta.get('tot')} and $PAR={meta.get('par')}. Found decoded shape {shape}."
        raise ReaderFormatError(message)

    ordinals = range(1, width + 1)
    names = {f"p{i}n" for i in ordinals}
    labels = {f"p{i}s" for i in ordinals}
    # readfcs drops orphan PnS entries from channels and inserts empty missing labels.
    declared = {k for k in meta if re.fullmatch(r"p[0-9]+[ns]", k)}
    if not names <= declared <= names | labels or channels.index.tolist() != list(ordinals):
        message = (
            f"Expected PnN and optional PnS ordinals 1 through {width}. "
            f"Found parameter declarations {sorted(declared)}."
        )
        raise ReaderFormatError(message)

    columns = [meta[f"p{i}n"] for i in ordinals]
    if "PnN" not in channels or columns != channels["PnN"].tolist():
        message = "Expected one ordered PnN per event channel. Found inconsistent FCS parameters."
        raise ReaderFormatError(message)
    return columns
