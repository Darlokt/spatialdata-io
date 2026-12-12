"""Typed Visium spot positions and their barcode, tissue and coordinate invariants.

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
Feature names can repeat, while count barcodes must be unique. Check the
original strings before disambiguating any symbols.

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

from spatialdata_io.readers._utils.errors import ReaderFormatError

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from spatialdata_io.readers._utils.errors import ReaderErrorContext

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
SPOT_ID_DTYPE = pd.ArrowDtype(pa.string())


def classify_position_row(columns: Sequence[str], *, path: Path, context: ReaderErrorContext) -> PositionFormat:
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
            raise ReaderFormatError(
                context=context,
                path=path,
                found="empty or duplicate column names",
                expected="nonempty unique column names",
            )
        if not set(POSITION_COLUMNS).issubset(columns):
            raise ReaderFormatError(
                context=context,
                path=path,
                found=f"columns {tuple(columns)!r}",
                expected=f"required columns {POSITION_COLUMNS!r}",
            )
        return "headered"

    if not positional_width:
        raise ReaderFormatError(
            context=context, path=path, found=f"{len(columns)} fields", expected="exactly six positional fields"
        )

    return "headerless"


def normalize_positions(frame: pd.DataFrame, *, path: Path, context: ReaderErrorContext) -> pd.DataFrame:
    """Normalize owned projected source fields and preserve barcode and row order.

    Source fields have their declared Arrow types and no nulls. Barcodes must
    be nonempty and unique, pixel coordinates finite, and in_tissue binary.
    No source rows are filtered.
    """
    if frame.empty:
        raise ReaderFormatError(context=context, path=path, found="zero rows", expected="at least one spot row")

    barcodes = frame["barcode"]
    if (barcodes.str.len() == 0).any() or barcodes.str.contains("\x00", regex=False).any():
        raise ReaderFormatError(
            context=context,
            path=path,
            found="empty or NUL-containing barcodes",
            expected="nonempty barcode strings without NUL",
        )
    if not barcodes.is_unique:
        duplicates = tuple(barcodes[barcodes.duplicated()].drop_duplicates().head(5).tolist())
        raise ReaderFormatError(
            context=context, path=path, found=f"duplicate barcodes {duplicates!r}", expected="unique barcode strings"
        )

    if not frame["in_tissue"].isin([0, 1]).all():
        raise ReaderFormatError(
            context=context, path=path, found="in_tissue values outside {0, 1}", expected="binary in_tissue values"
        )

    repeated = frame.duplicated(["array_row", "array_col"], keep=False)
    if repeated.any():
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"duplicate array sites for barcodes {barcodes[repeated].head(6).tolist()!r}",
            expected="one barcode per (array_row, array_col)",
        )

    for column in XY_COLUMNS:
        values = pa.array(frame[column])
        if not pc.call_function("all", [pc.call_function("is_finite", [values])]).as_py():
            raise ReaderFormatError(
                context=context, path=path, found=f"nonfinite values in {column!r}", expected="finite numeric values"
            )
    return frame.set_index("barcode")


def validate_axis(values: pd.Index, field: str, *, path: Path, context: ReaderErrorContext) -> None:
    """Reject missing or unstorable spot and feature identifiers before building AnnData."""
    if values.empty or values.hasnans or (values == "").any() or values.str.contains("\x00", regex=False).any():
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"empty or NUL-containing {field}",
            expected=f"nonempty {field} without NUL",
        )
