"""End-to-end Pyxa conversion through the public CLI."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from spatialdata import read_zarr
from xarray import DataTree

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
                "--scale-factors",
                "2",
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
        image = data.images["mosaic_image"]
        assert isinstance(image, DataTree)
        assert dict(image.children["scale0"].sizes) == {"c": 1, "z": 3, "y": 3, "x": 4}
        assert dict(image.children["scale1"].sizes) == {"c": 1, "z": 1, "y": 1, "x": 2}
        labels = data.labels["cell_labels"]
        assert isinstance(labels, DataTree)
        assert dict(labels.children["scale0"].sizes) == {"z": 5, "y": 5, "x": 7}
        assert dict(labels.children["scale1"].sizes) == {"z": 2, "y": 2, "x": 3}

    @pytest.mark.parametrize("option", ["--image-level", "--label-level"])
    def test_requires_nonnegative_levels(self, tmp_path: Path, runner: CliRunner, option: str) -> None:
        source = write_export(tmp_path / "source")
        failed = runner.invoke(cli, ["pyxa", "-i", str(source), "-o", str(tmp_path / "bad.zarr"), option, "-1"])
        assert failed.exit_code == 2
