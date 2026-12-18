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
from spatialdata_io.readers._utils.errors import ReaderFormatError, add_source_note, reading
from spatialdata_io.readers.dbit._layout import BARCODE_CONTEXT, TABLE_CONTEXT

if TYPE_CHECKING:
    from collections.abc import Mapping

    import anndata as ad

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

BARCODE_TYPES = pa.schema([("position", pa.string()), ("sequence", pa.string())])
MAX_ROWS = 100
OBS_COLUMNS = ("array_A", "array_B", "spot_id", "region")
UNS_KEYS = (POSITIONS_KEY, TableModel.ATTRS_KEY)
ORDINAL_DTYPE = pd.ArrowDtype(pa.uint16())
_AXIS = re.compile(r"[AB](?:[1-9]|[1-4][0-9]|50)")
_SEQUENCE = re.compile(r"[ACGTacgt]{8}")
_PREFIX = re.compile(r"[ACGTacgt]{16}")


@dataclass(frozen=True, slots=True)
class Barcodes:
    """Uppercase sequence to one-based ordinal on each axis."""

    b: Mapping[str, int]
    a: Mapping[str, int]


def decode_barcodes(rows: pa.Table, path: ArtifactFile) -> Barcodes:
    """Decode two independent, complete axis vocabularies from at most 100 records.

    A sequence can occur once on each axis. Reject duplicates within an
    axis after folding case and require both axes to cover the same range
    from one, even for an acquisition with only a few occupied squares.
    """
    a: dict[str, int] = {}
    b: dict[str, int] = {}
    with reading(BARCODE_CONTEXT, path):
        for label, sequence in zip(rows["position"].to_pylist(), rows["sequence"].to_pylist(), strict=True):
            if not _AXIS.fullmatch(label) or not _SEQUENCE.fullmatch(sequence):
                message = (
                    f"Expected A1-A50 or B1-B50 and eight ASCII DNA bases. "
                    f"Found position {label[:32]!r}, sequence {sequence[:32]!r}."
                )
                raise ReaderFormatError(message)

            axis = a if label[0] == "A" else b
            ordinal = int(label[1:])
            key = sequence.upper()
            if ordinal in axis.values() or key in axis:
                message = (
                    f"Expected unique positions and sequences within each axis. Found duplicate at {label} {sequence}."
                )
                raise ReaderFormatError(message)
            axis[key] = ordinal

        expected = set(range(1, len(a) + 1))
        if not a or set(a.values()) != expected or set(b.values()) != expected:
            message = (
                f"Expected equal nonempty, contiguous axes starting at 1. "
                f"Found A={sorted(a.values())}, B={sorted(b.values())}."
            )
            raise ReaderFormatError(message)
    return Barcodes(b, a)


def spot_ordinals(
    names: pd.Index, barcodes: Barcodes, path: ArtifactFile, map_path: ArtifactFile
) -> tuple[list[int], list[int]]:
    """Match the first 16 bases in source order without modifying full IDs.

    Return one-based X and Y ordinals from the B and A halves of each
    prefix. Two IDs that differ only by suffix or case would claim the
    same square, so the prefix itself must be unique.
    """
    seen: set[str] = set()
    x: list[int] = []
    y: list[int] = []
    with reading(TABLE_CONTEXT, path):
        for name in names:
            prefix = name[:16]
            key = prefix.upper()
            if not _PREFIX.fullmatch(prefix) or key in seen:
                message = (
                    f"Expected a unique 16-base B-then-A DNA prefix per observation. "
                    f"Found invalid or repeated prefix in {name[:64]!r}."
                )
                raise ReaderFormatError(message)
            seen.add(key)

            for label, bases, lookup, values in (("B", key[:8], barcodes.b, x), ("A", key[8:], barcodes.a, y)):
                if bases not in lookup:
                    message = (
                        f"Expected a sequence on axis {label} in {map_path}. "
                        f"Found unknown {label} barcode {bases!r} in {name[:64]!r}."
                    )
                    raise ReaderFormatError(message)
                values.append(lookup[bases])
    return x, y


def validate_table(table: ad.AnnData, path: ArtifactFile, side: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Check decoded axes and protect all destinations before mutating the table.

    The full map limits the number of observations even if only part of
    the grid is occupied. Return the table's own annotation frames after
    checking identifiers and reserving space for imported coordinates.
    """
    with reading(TABLE_CONTEXT, path):
        if table.X is None or not table.n_vars or not 0 < table.n_obs <= side**2:
            message = (
                f"Expected nonempty expression X with at most {side**2} spots. "
                f"Found shape {table.shape}, X present={table.X is not None}."
            )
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


def validate_index_name(frame: pd.DataFrame, label: str, path: ArtifactFile) -> None:
    """Reject ambiguous index names after adding generated columns."""
    if frame.index.name in frame.columns:
        message = (
            f"Expected distinct names, rename the source index. "
            f"Found {label} index name {frame.index.name!r} also names a column."
        )
        failure = ReaderFormatError(message)
        add_source_note(failure, TABLE_CONTEXT, path)
        raise failure
