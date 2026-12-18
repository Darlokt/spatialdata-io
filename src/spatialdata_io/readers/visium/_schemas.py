"""Validate the complete Visium position grid and the two count axes.

Every capture spot has one row, in or out of the tissue (in Space Ranger 1.x
headerless, in 2.0 and later with this header)::

    barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres
    ACGCCTGACACGCGCT-1,0,0,0,1234.5,2345.6

    barcode               spot barcode: nonempty, unique, without NUL
    in_tissue             1 under tissue, 0 otherwise
    array_row, array_col  spot row and column on the capture array (>= 0)
    pxl_row_in_fullres    spot centre y in full-resolution image pixels
    pxl_col_in_fullres    spot centre x in full-resolution image pixels

A header names its fields, so they may come in any order and further columns
are ignored. Empty or duplicate names are rejected before a CSV parser could
rename them. A headerless file has exactly these six fields in this order.
Arrow reads barcodes literally, tissue state as uint8, grid positions as
uint64 and image-pixel positions directly as float64. Tissue state is binary.
Pixel positions must be finite and can extend beyond the image when the
CytAssist field covers more of the capture area than the microscope image.
Numeric token grammar and rounding follow Arrow's declared types, without a
second text decoder. Validate unique grid sites before any subset is taken.

The shared count decoders supply the original axes. Feature names can
repeat, while count barcodes must be unique. Check the original strings
before disambiguating symbols or repairing extra annotation names. The
nonempty identifier rule applies only to the scientific fields. Ordinary
text annotations may contain empty strings. The HDF5 decoder rejects embedded
NULs in every text vector. Check them here for MEX and position CSV fields.

References
----------
- `10x Genomics, Space Ranger spatial outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
- `10x Genomics, Space Ranger feature-barcode matrices
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/space-ranger-feature-barcode-matrices>`_
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from spatialdata_io.readers._utils.counts.h5 import FEATURE_ID_COLUMNS
from spatialdata_io.readers._utils.errors import ReaderFormatError

if TYPE_CHECKING:
    from collections.abc import Sequence


type PositionFormat = Literal["headered", "headerless"]

POSITION_SOURCE_SCHEMA = pa.schema(
    [
        ("barcode", pa.string()),
        ("in_tissue", pa.uint8()),
        ("array_row", pa.uint64()),
        ("array_col", pa.uint64()),
        ("pxl_row_in_fullres", pa.float64()),
        ("pxl_col_in_fullres", pa.float64()),
    ]
)
POSITION_COLUMNS = tuple(POSITION_SOURCE_SCHEMA.names)
XY_COLUMNS = ("pxl_col_in_fullres", "pxl_row_in_fullres")
OBS_POSITION_COLUMNS = ("in_tissue", "array_row", "array_col")
REGION_KEY = "region"
INSTANCE_KEY = "spot_id"


def classify_position_row(columns: Sequence[str]) -> PositionFormat:
    """Classify the first logical record without mistaking a literal barcode for a header.

    At width six, a recognized name only in the first field can be the
    barcode of a headerless row. A header may reorder or extend the six
    required fields, but every column must have a unique, nonempty name.
    """
    positional_width = len(columns) == len(POSITION_COLUMNS)
    # A literal barcode in the first positional field may also be a column name.
    header_candidates = columns[1:] if positional_width else columns
    if any(column in POSITION_COLUMNS for column in header_candidates):
        if any(not column for column in columns) or len(set(columns)) != len(columns):
            message = "Expected nonempty unique column names. Found empty or duplicate column names."
            raise ReaderFormatError(message)
        if not set(POSITION_COLUMNS).issubset(columns):
            message = f"Expected required columns {POSITION_COLUMNS!r}. Found columns {tuple(columns)!r}."
            raise ReaderFormatError(message)
        return "headered"

    if not positional_width:
        message = f"Expected exactly six positional fields. Found {len(columns)} fields."
        raise ReaderFormatError(message)

    return "headerless"


def _invalid_identifiers(values: pd.Index, *, check_nul: bool) -> bool:
    """Require a nonempty axis of literal identifiers, independently of uniqueness."""
    if values.empty or values.hasnans or (values == "").any():
        return True
    return check_nul and bool(values.str.contains("\0", regex=False).any())


def normalize_positions(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize owned projected source fields and preserve barcode and row order.

    Source fields have their declared Arrow types and no nulls. Barcodes must
    be nonempty and unique, pixel coordinates finite, and in_tissue binary.
    No source rows are filtered.
    """
    if frame.empty:
        message = "Expected at least one spot row. Found zero rows."
        raise ReaderFormatError(message)

    frame = frame.set_index("barcode")
    barcodes = frame.index
    if _invalid_identifiers(barcodes, check_nul=True):
        message = "Expected nonempty barcode strings without NUL. Found empty or NUL-containing barcodes."
        raise ReaderFormatError(message)
    if not barcodes.is_unique:
        duplicates = tuple(barcodes[barcodes.duplicated()].unique()[:5])
        message = f"Expected unique barcode strings. Found duplicate barcodes {duplicates!r}."
        raise ReaderFormatError(message)

    if not frame["in_tissue"].isin([0, 1]).all():
        message = "Expected binary in_tissue values. Found in_tissue values outside {0, 1}."
        raise ReaderFormatError(message)

    repeated = frame.duplicated(["array_row", "array_col"], keep=False)
    if repeated.any():
        message = (
            f"Expected one barcode per (array_row, array_col). "
            f"Found duplicate array sites for barcodes {barcodes[repeated][:6].tolist()!r}."
        )
        raise ReaderFormatError(message)

    for column in XY_COLUMNS:
        values = pa.array(frame[column])
        if not pc.call_function("all", [pc.call_function("is_finite", [values])]).as_py():
            message = f"Expected finite numeric values. Found nonfinite values in {column!r}."
            raise ReaderFormatError(message)
    return frame


def validate_features(var: pd.DataFrame, *, check_nul: bool) -> None:
    """Check names and declared identifiers before any repair. Multiple probes may target one gene."""

    def check(field: str, values: pd.Index) -> None:
        """Report the original field name before reading the next identifier column."""
        if _invalid_identifiers(values, check_nul=check_nul):
            message = f"Expected nonempty {field} without NUL. Found empty or NUL-containing {field}."
            raise ReaderFormatError(message)

    check("feature names", var.index)
    for field in FEATURE_ID_COLUMNS:
        if field in var:
            check(field, pd.Index(var[field]))


def validate_barcodes(barcodes: pd.Index, *, check_nul: bool) -> None:
    """Require one distinct barcode per count row, even on an all-zero matrix."""
    if _invalid_identifiers(barcodes, check_nul=check_nul):
        message = "Expected nonempty barcodes without NUL. Found empty or NUL-containing barcodes."
        raise ReaderFormatError(message)
    if not barcodes.is_unique:
        duplicates = tuple(barcodes[barcodes.duplicated()].unique()[:5])
        message = f"Expected unique count-matrix barcodes. Found duplicate observation barcodes {duplicates!r}."
        raise ReaderFormatError(message)
