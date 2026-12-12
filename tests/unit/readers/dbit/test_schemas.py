"""Check prepared axis, observation and annotation domains independently."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.dbit._schemas import Barcodes, decode_barcodes, spot_ordinals, validate_table

_MAP = ArtifactFile(Path("map.txt"))
_TABLE = ArtifactFile(Path("sample.h5ad"))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        *[("position", v) for v in ("A0", "A01", "A51", "A+1", "a1", "A\uff12", "B2", "B1", "")],
        *[("sequence", v) for v in ("", "NA", "AACCGGTN", "AACCGGTTT", "\uff21ACCGGTT")],
    ],
)
def test_axis_fields(field: str, value: str) -> None:
    rows = {"position": ["A1", "B1"], "sequence": ["AACCGGTT", "AACCGGTT"]}
    rows[field][0] = value
    with pytest.raises(ReaderFormatError, match=r"map.txt"):
        decode_barcodes(pa.table(rows), _MAP)


@pytest.mark.parametrize(
    ("labels", "bases"),
    [
        (["A1"], ["AAAAAAAA"]),
        (["A1", "A2", "B1"], ["AAAAAAAA", "CCCCCCCC", "AAAAAAAA"]),
        (["A1", "A2", "B1", "B2"], ["AAAAAAAA", "aaaaaaaa", "AAAAAAAA", "CCCCCCCC"]),
        (["A2", "B2"], ["AAAAAAAA", "CCCCCCCC"]),
    ],
)
def test_equal_complete_axes(labels: list[str], bases: list[str]) -> None:
    with pytest.raises(ReaderFormatError, match=r"axes|axis"):
        decode_barcodes(pa.table({"position": labels, "sequence": bases}), _MAP)


@pytest.mark.parametrize(
    ("ids", "message"),
    [
        (["TTTTTTTTAAAAAAAA-1", "ttttttttaaaaaaaa-2"], "repeated"),
        (["TTTTTTTTAAAAAAAA-1", "T"], "16-base"),
        (["AAAAAAAATTTTTTTT"], "map.txt.*unknown B"),
        (["TTTTTTTTTTTTTTTT"], "map.txt.*unknown A"),
    ],
)
def test_barcode_identity(ids: list[str], message: str) -> None:
    with pytest.raises(ReaderFormatError, match=message):
        spot_ordinals(pd.Index(ids), Barcodes({"TTTTTTTT": 1}, {"AAAAAAAA": 1}), _TABLE, _MAP)


@pytest.mark.parametrize("names", [["x", "x"], ["x", ""], ["x", None], ["x", 2]])
def test_decoded_identifiers(names: list[str | int | None]) -> None:
    table = ad.AnnData(np.eye(2))
    table.var.index = pd.Index(names)
    with pytest.raises(ReaderFormatError, match=r"var identifiers"):
        validate_table(table, _TABLE, 2)


@pytest.mark.parametrize(
    "slot",
    [
        "array_A",
        "array_B",
        "spot_id",
        "region",
        "spatialdata_attrs",
        "spatialdata_io_positions",
        "Spatial_Grid",
        "SPATIAL_SOURCE",
    ],
)
def test_protected_destinations(slot: str) -> None:
    table = ad.AnnData(np.eye(2))
    if slot.startswith("spatialdata"):
        table.uns[slot] = {}
    elif slot.isupper() or slot == "Spatial_Grid":
        table.obsm["spatial"] = np.eye(2)
        table.obsm[slot] = np.eye(2)
    else:
        table.obs[slot] = 1
    with pytest.raises(ReaderFormatError, match=slot):
        validate_table(table, _TABLE, 2)


def test_duplicate_columns() -> None:
    table = ad.AnnData(np.eye(2))
    table.obs["x"] = 1
    table.obs["y"] = 2
    table.obs.columns = ["x", "x"]
    with pytest.raises(ReaderFormatError, match=r"duplicate obs"):
        validate_table(table, _TABLE, 2)


@pytest.mark.parametrize("shape", [(0, 1), (1, 0), (2, 2)])
def test_invalid_dimensions(shape: tuple[int, int]) -> None:
    with pytest.raises(ReaderFormatError, match=r"expression X"):
        validate_table(ad.AnnData(np.empty(shape)), _TABLE, 1)


def test_absent_expression() -> None:
    with pytest.raises(ReaderFormatError, match=r"X present=False"):
        validate_table(ad.AnnData(shape=(1, 1)), _TABLE, 1)
