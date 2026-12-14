"""Check Atera transcript export against independently written tile arrays."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import zarr

from spatialdata_io import write_atera_proseg
from spatialdata_io._cli import cli
from tests.integration.readers.atera._fixtures import (
    write_manifest,
    write_transcripts,
)

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner

    from tests.integration._docstrings import RunDocstring

pytestmark = pytest.mark.atera


def test_docstring_write_atera_proseg(tmp_path: Path, run_docstring: RunDocstring) -> None:
    roi = tmp_path / "ROI"
    roi.mkdir()
    write_manifest(roi)
    write_transcripts(roi / "transcripts.zarr.zip")
    run_docstring(write_atera_proseg)


def test_transcripts(tmp_path: Path) -> None:
    write_manifest(tmp_path)
    write_transcripts(tmp_path / "transcripts.zarr.zip")
    output = tmp_path / "transcripts.parquet"
    assert write_atera_proseg(tmp_path, output) == output
    with pq.ParquetFile(output) as source:
        assert source.num_row_groups == 2
        table = source.read()
    assert table.schema == pa.schema(
        [
            ("transcript_id", pa.uint64()),
            ("cell_id", pa.string()),
            ("overlaps_nucleus", pa.uint8()),
            ("feature_name", pa.string()),
            ("x_location", pa.float32()),
            ("y_location", pa.float32()),
            ("z_location", pa.float32()),
            ("qv", pa.float32()),
            ("fov_name", pa.string()),
        ]
    )
    assert table.to_pydict() == {
        "transcript_id": list(range(7)),
        "cell_id": [
            "8589934600",
            "4294967301",
            "UNASSIGNED",
            "17179869183",
            "9007199254740993",
            "-9223372036854775799",
            "8589934600",
        ],
        "overlaps_nucleus": [1, 0, 0, 0, 0, 1, 0],
        "feature_name": ["G1", "G1", "G2", "NegativeControl", "G2", "G2", "NegativeControl"],
        "x_location": [0.125, 0.25, 0.5, 0.75, -2.0, -1.5, -1.0],
        "y_location": [1.25, 1.5, 1.75, 2.0, 0.5, 0.75, 1.0],
        "z_location": [0, 0.75, 1.5, 2.25, -0.75, 0, 0.75],
        "qv": [19.5, 20, 20.5, 40, 18, 20, 33.25],
        "fov_name": ["0,0"] * 4 + ["-1,0"] * 3,
    }
    with pytest.raises(FileExistsError):
        write_atera_proseg(tmp_path, output)


def test_failed_second_tile(tmp_path: Path) -> None:
    def corrupt(root: zarr.Group) -> None:
        values = root["grid/-1,0/overlaps_nucleus"]
        assert isinstance(values, zarr.Array)
        values[0] = 2

    write_manifest(tmp_path)
    write_transcripts(tmp_path / "transcripts.zarr.zip", configure=corrupt)
    before = set(tmp_path.iterdir())
    with pytest.raises(ValueError, match="overlaps_nucleus"):
        write_atera_proseg(tmp_path, tmp_path / "transcripts.parquet")
    assert set(tmp_path.iterdir()) == before


@pytest.mark.parametrize("complete", [True, False])
def test_one_id_convention_across_tiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, complete: bool) -> None:
    def add_ids(root: zarr.Group) -> None:
        for key, ids in (("0,0", [2**63 + 5, 9, 7, 0]), ("-1,0", [1, 6, 2**64 - 1])):
            if not complete and key == "-1,0":
                continue
            tile = root[f"grid/{key}"]
            assert isinstance(tile, zarr.Group)
            tile.create_array("id", data=np.array(ids, dtype=np.uint64)[:, None])

    write_manifest(tmp_path)
    write_transcripts(tmp_path / "transcripts.zarr.zip", configure=add_ids)
    monkeypatch.setattr("spatialdata_io.readers.atera._transcripts._MAX_PARTITION_ROWS", 2)
    result = write_atera_proseg(tmp_path, tmp_path / "out.parquet")
    with pq.ParquetFile(result) as file:
        assert file.num_row_groups == 4
        expected = [2**63 + 5, 9, 7, 0, 1, 6, 2**64 - 1] if complete else list(range(7))
        assert file.read()["transcript_id"].to_pylist() == expected


@pytest.mark.cli
def test_export_from_roi(tmp_path: Path, runner: CliRunner) -> None:
    write_manifest(tmp_path)
    write_transcripts(tmp_path / "transcripts.zarr.zip")
    result = runner.invoke(cli, ["write-atera-proseg", "-i", str(tmp_path), "-o", str(tmp_path / "tx.parquet")])
    assert result.exit_code == 0, result.exception
    assert pq.read_table(tmp_path / "tx.parquet").num_rows == 7
