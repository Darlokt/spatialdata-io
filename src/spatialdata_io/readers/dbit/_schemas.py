"""Validate the prepared axis map and the decoded H5AD namespaces.

The study's B-then-A prefix and paired coordinate map establish the axis
convention. The two-field TSV and support for smaller grids are reader
conventions. The same sequence may occur on both axes.

References
----------
- https://github.com/MingyuYang-Yale/DBiT-seq/blob/4487131b0ecfb1e490bf16829d7376ea5fbe1c9e/Pre-processing/reformat.pl#L82-L116
- https://github.com/MingyuYang-Yale/DBiT-seq/blob/4487131b0ecfb1e490bf16829d7376ea5fbe1c9e/Datasets/barcode.xls
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd
import pyarrow as pa
from spatialdata.models import TableModel

from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.readers._utils.errors import ReaderFormatError

if TYPE_CHECKING:
    from collections.abc import Mapping

    import anndata as ad


BARCODE_TYPES = pa.schema([("position", pa.string()), ("sequence", pa.string())])
_MAX_SIDE = 50
MAX_ROWS = 2 * _MAX_SIDE
OBS_COLUMNS = ("array_A", "array_B", "spot_id", "region")
UNS_KEYS = (POSITIONS_KEY, TableModel.ATTRS_KEY)
ORDINAL_DTYPE = pd.ArrowDtype(pa.uint16())
_SEQUENCE = re.compile(r"[ACGTacgt]{8}")
_PREFIX = re.compile(rf"({_SEQUENCE.pattern})({_SEQUENCE.pattern})")


@dataclass(frozen=True, slots=True)
class Barcodes:
    """Uppercase sequence to one-based ordinal on each axis."""

    b: Mapping[str, int]
    a: Mapping[str, int]


def _unquote(value: str) -> str:
    """Remove only a matched pair of outer quotes. Neither field can contain quotes."""
    return value[1:-1] if value.startswith('"') and value.endswith('"') else value


def decode_barcodes(rows: pa.Table) -> Barcodes:
    """Decode two independent, complete axis vocabularies from at most 100 records.

    A sequence can occur once on each axis. Reject duplicates within an
    axis after folding case and require both axes to cover the same range
    from one, even for an acquisition with only a few occupied squares.
    """
    side, extra = divmod(rows.num_rows, 2)
    if not side or extra:
        message = f"Expected two equal nonempty axes. Found {rows.num_rows} position records."
        raise ReaderFormatError(message)

    # With exactly 2N records, consuming each admissible label once proves
    # both axes are complete, regardless of row order or spot occupancy.
    remaining = {f"{axis}{n}": n for axis in "AB" for n in range(1, side + 1)}
    a: dict[str, int] = {}
    b: dict[str, int] = {}
    for position, bases in zip(rows["position"].to_pylist(), rows["sequence"].to_pylist(), strict=True):
        label, sequence = _unquote(position), _unquote(bases)
        ordinal = remaining.pop(label, None)
        if ordinal is None:
            message = (
                f"Expected each axis position A1-A{side} and B1-B{side} once. "
                f"Found invalid or repeated position {position[:32]!r}."
            )
            raise ReaderFormatError(message)
        if not _SEQUENCE.fullmatch(sequence):
            message = f"Expected eight ASCII DNA bases at {label}. Found sequence {bases[:32]!r}."
            raise ReaderFormatError(message)
        axis = a if label[0] == "A" else b
        key = sequence.upper()
        if key in axis:
            message = f"Expected unique sequences within each axis. Found duplicate {sequence} at {label}."
            raise ReaderFormatError(message)
        axis[key] = ordinal
    return Barcodes(b, a)


def spot_ordinals(names: pd.Index, barcodes: Barcodes) -> tuple[list[int], list[int]]:
    """Match the first 16 bases in source order without modifying full IDs.

    Return one-based X and Y ordinals from the B and A halves of each
    prefix. Two IDs that differ only by suffix or case would claim the
    same square, so the prefix itself must be unique.
    """
    capacity = len(barcodes.a) ** 2
    if len(names) > capacity:
        message = f"Expected at most {capacity} spots on this grid. Found {len(names)} observations."
        raise ReaderFormatError(message)
    seen: set[tuple[str, str]] = set()
    x: list[int] = []
    y: list[int] = []
    for name in names:
        prefix = _PREFIX.match(name)
        if prefix is None:
            message = f"Expected a 16-base B-then-A DNA prefix. Found observation {name[:64]!r}."
            raise ReaderFormatError(message)
        b, a = prefix[1].upper(), prefix[2].upper()
        if (b, a) in seen:
            message = f"Expected a unique spot per observation. Found repeated prefix in {name[:64]!r}."
            raise ReaderFormatError(message)
        seen.add((b, a))

        for label, bases, lookup, values in (("B", b, barcodes.b, x), ("A", a, barcodes.a, y)):
            if bases not in lookup:
                message = (
                    f"Expected a sequence on axis {label} of the barcode map. "
                    f"Found unknown {label} barcode {bases!r} in {name[:64]!r}."
                )
                raise ReaderFormatError(message)
            values.append(lookup[bases])
    return x, y


def validate_table(table: ad.AnnData) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Check the H5AD axes and reserve annotation destinations before mutations."""
    if table.X is None or not table.n_vars or not table.n_obs:
        message = f"Expected nonempty expression X. Found shape {table.shape}, X present={table.X is not None}."
        raise ReaderFormatError(message)
    if not isinstance(table.obs, pd.DataFrame) or not isinstance(table.var, pd.DataFrame):
        message = "DBiT requires eager H5AD annotation frames."
        raise TypeError(message)

    for label, frame in (("obs", table.obs), ("var", table.var)):
        if not frame.index.is_unique or not all(isinstance(value, str) and value for value in frame.index):
            message = f"Expected unique nonempty string identifiers. Found invalid {label} identifiers."
            raise ReaderFormatError(message)
        if not frame.columns.is_unique:
            message = f"Expected unique annotation names. Found duplicate {label} columns."
            raise ReaderFormatError(message)

    destinations = {"spatial_grid"}
    if "spatial" in table.obsm:
        destinations.add("spatial_source")
    occupied = (
        [f"obs[{key}]" for key in OBS_COLUMNS if key in table.obs]
        + [f"uns[{key}]" for key in UNS_KEYS if key in table.uns]
        + [f"obsm[{key}]" for key in table.obsm if key.lower() in destinations]
    )
    if occupied:
        message = f"Expected free DBiT destinations, rename source fields first. Found occupied {occupied}."
        raise ReaderFormatError(message)
    return table.obs, table.var


def validate_index_name(frame: pd.DataFrame, label: str) -> None:
    """Reject ambiguous index names after adding generated columns."""
    if frame.index.name in frame.columns:
        message = (
            f"Expected distinct names, rename the source index. "
            f"Found {label} index name {frame.index.name!r} also names a column."
        )
        raise ReaderFormatError(message)
