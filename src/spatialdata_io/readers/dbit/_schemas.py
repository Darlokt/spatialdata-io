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
    """Decode two independent, complete axis vocabularies from at most 100 records."""
    a: dict[str, int] = {}
    b: dict[str, int] = {}
    for label, sequence in zip(rows["position"].to_pylist(), rows["sequence"].to_pylist(), strict=True):
        if not _AXIS.fullmatch(label) or not _SEQUENCE.fullmatch(sequence):
            raise ReaderFormatError(
                context=BARCODE_CONTEXT,
                path=path,
                found=f"position {label[:32]!r}, sequence {sequence[:32]!r}",
                expected="A1-A50 or B1-B50 and eight ASCII DNA bases",
            )
        axis = a if label[0] == "A" else b
        ordinal = int(label[1:])
        key = sequence.upper()
        if ordinal in axis.values() or key in axis:
            raise ReaderFormatError(
                context=BARCODE_CONTEXT,
                path=path,
                found=f"duplicate at {label} {sequence}",
                expected="unique positions and sequences within each axis",
            )
        axis[key] = ordinal

    expected = set(range(1, len(a) + 1))
    if not a or set(a.values()) != expected or set(b.values()) != expected:
        raise ReaderFormatError(
            context=BARCODE_CONTEXT,
            path=path,
            found=f"A={sorted(a.values())}, B={sorted(b.values())}",
            expected="equal nonempty, contiguous axes starting at 1",
        )
    return Barcodes(b, a)


def spot_ordinals(
    names: pd.Index, barcodes: Barcodes, path: ArtifactFile, map_path: ArtifactFile
) -> tuple[list[int], list[int]]:
    """Match the first 16 bases in source order without modifying full IDs."""
    seen: set[str] = set()
    x: list[int] = []
    y: list[int] = []
    for name in names:
        prefix = name[:16]
        key = prefix.upper()
        if not _PREFIX.fullmatch(prefix) or key in seen:
            raise ReaderFormatError(
                context=TABLE_CONTEXT,
                path=path,
                found=f"invalid or repeated prefix in {name[:64]!r}",
                expected="a unique 16-base B-then-A DNA prefix per observation",
            )
        seen.add(key)
        for label, bases, lookup, values in (("B", key[:8], barcodes.b, x), ("A", key[8:], barcodes.a, y)):
            if bases not in lookup:
                raise ReaderFormatError(
                    context=TABLE_CONTEXT,
                    path=path,
                    found=f"unknown {label} barcode {bases!r} in {name[:64]!r}",
                    expected=f"a sequence on axis {label} in {map_path}",
                )
            values.append(lookup[bases])
    return x, y


def validate_table(table: ad.AnnData, path: ArtifactFile, side: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Check decoded axes and protect all destinations before mutating the table."""
    if table.X is None or not table.n_vars or not 0 < table.n_obs <= side**2:
        raise ReaderFormatError(
            context=TABLE_CONTEXT,
            path=path,
            found=f"shape {table.shape}, X present={table.X is not None}",
            expected=f"nonempty expression X with at most {side**2} spots",
        )
    if not isinstance(table.obs, pd.DataFrame) or not isinstance(table.var, pd.DataFrame):
        message = "DBiT requires eager H5AD annotation frames."
        raise TypeError(message)
    for label, frame in (("obs", table.obs), ("var", table.var)):
        if not frame.index.is_unique or not all(isinstance(value, str) and value for value in frame.index):
            raise ReaderFormatError(
                context=TABLE_CONTEXT,
                path=path,
                found=f"invalid {label} identifiers",
                expected="unique nonempty string identifiers",
            )
        if not frame.columns.is_unique:
            raise ReaderFormatError(
                context=TABLE_CONTEXT, path=path, found=f"duplicate {label} columns", expected="unique annotation names"
            )
    destinations = {"spatial_grid"}
    if "spatial" in table.obsm:
        destinations.add("spatial_source")
    occupied = (
        [f"obs[{key}]" for key in OBS_COLUMNS if key in table.obs]
        + [f"uns[{key}]" for key in UNS_KEYS if key in table.uns]
        + [f"obsm[{key}]" for key in table.obsm if key.lower() in destinations]
    )
    if occupied:
        raise ReaderFormatError(
            context=TABLE_CONTEXT,
            path=path,
            found=f"occupied {occupied}",
            expected="free DBiT destinations, rename source fields first",
        )
    return table.obs, table.var


def validate_annotations(
    frame: pd.DataFrame,
    label: str,
    original: list[str],
    palette_keys: tuple[list[str], list[str]],
    path: ArtifactFile,
) -> None:
    """Reject ambiguous index names and changes to categorical palette ownership.

    Both sanitizers retain order. Follow each original column and uns entry
    by position so that simultaneous, unambiguous repairs remain possible.
    """
    if frame.index.name in frame.columns:
        raise ReaderFormatError(
            context=TABLE_CONTEXT,
            path=path,
            found=f"{label} index name {frame.index.name!r} also names a column",
            expected="distinct names, rename the source index",
        )
    old_keys, new_keys = palette_keys
    before = {key: i for i, key in enumerate(old_keys)}
    after = {key: i for i, key in enumerate(new_keys)}
    conflicts: list[str] = []
    for i, (name, dtype) in enumerate(frame.dtypes.items()):
        if not isinstance(dtype, pd.CategoricalDtype):
            continue
        source = original[i] if i < len(original) else None
        old = before.get(f"{source}_colors") if source is not None else None
        new = after.get(f"{name}_colors")
        if old != new:
            changes = [(old_keys[j], new_keys[j]) for j in (old, new) if j is not None]
            conflicts.append(f"{source!r} -> {name!r} changes palette ownership {changes!r}")
    if conflicts:
        raise ReaderFormatError(
            context=TABLE_CONTEXT,
            path=path,
            found=f"{label} " + ", ".join(conflicts),
            expected="stable categorical palettes, rename source columns and palettes together",
        )
