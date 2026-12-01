"""End-to-end Pyxa conversion through the public CLI."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from spatialdata import read_zarr

from spatialdata_io._cli import cli
from tests.integration.experimental.pyxa._fixtures import write_export

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner


@pytest.mark.cli
class TestPyxaCommands:
    def test_converts_reader_and_labels(self, tmp_path: Path, runner: CliRunner) -> None:
        source = write_export(tmp_path / "source")
        output = tmp_path / "combined.zarr"
        result = runner.invoke(
            cli,
            [
                "pyxa",
                "-i",
                str(source),
                "-o",
                str(output),
                "--image-level",
                "1",
                "--label-level",
                "0",
                "--boundaries",
                "planes",
            ],
            env={"XDG_CACHE_HOME": str(tmp_path / "cache")},
        )
        assert result.exit_code == 0, (result.output, result.exception)
        data = read_zarr(output)
        assert set(data.labels) == {"cell_labels", "cell_label_ambiguity"}
        assert set(data.shapes) == {"cell_boundaries_z"}
        assert set(data.images) == {"mosaic_image"}
        assert data.tables["table"].obs["label_id"].tolist() == [1, 3, 2]

    @pytest.mark.parametrize("option", ["--image-level", "--label-level"])
    def test_requires_nonnegative_levels(self, tmp_path: Path, runner: CliRunner, option: str) -> None:
        source = write_export(tmp_path / "source")
        failed = runner.invoke(cli, ["pyxa", "-i", str(source), "-o", str(tmp_path / "bad.zarr"), option, "-1"])
        assert failed.exit_code == 2
