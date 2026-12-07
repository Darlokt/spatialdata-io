"""Public options for importing a Pyxa region."""

from __future__ import annotations

from inspect import signature
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from spatialdata_io._cli import cli
from spatialdata_io._raster_defaults import DEFAULT_SCALE_FACTORS
from spatialdata_io.experimental import pyxa

if TYPE_CHECKING:
    from click.testing import CliRunner
    from pytest_mock import MockerFixture


@pytest.mark.pyxa
class TestPyxaCommand:
    def test_selected_level_and_flags_are_forwarded(
        self, tmp_path: Path, mocker: MockerFixture, runner: CliRunner
    ) -> None:
        reader = mocker.patch("spatialdata_io.experimental.pyxa.pyxa")
        result = runner.invoke(
            cli,
            [
                "pyxa",
                "-i",
                str(tmp_path),
                "-o",
                str(tmp_path / "out"),
                "--include-studio",
                "--include-transcripts",
                "--boundaries",
                "both",
                "--image-level",
                "2",
                "--label-level",
                "0",
                "--scale-factors",
                "2",
                "--scale-factors",
                "3",
                "--chunks",
                "1",
                "--chunks",
                "2",
                "--chunks",
                "64",
                "--chunks",
                "128",
                "--mosaic-path",
                "image.zip",
                "--invalid-geometries",
                "drop",
            ],
        )
        assert result.exit_code == 0, result.output
        reader.assert_called_once_with(
            tmp_path,
            include_transcripts=True,
            include_studio=True,
            boundaries="both",
            image_level=2,
            label_level=0,
            scale_factors=(2, 3),
            chunks=(1, 2, 64, 128),
            mosaic_path=Path("image.zip"),
            invalid_geometries="drop",
            path_policy="strict",
        )
        reader.return_value.write.assert_called_once_with(
            tmp_path / "out", raster_compressor=None, shapes_geometry_encoding=None
        )

    def test_image_selection_defaults_match_native_reader(self) -> None:
        options = {p.name: p for p in cli.commands["pyxa"].params}
        parameters = signature(pyxa).parameters
        assert set(options) - {"input_path", "output_path", "raster_compressor", "shapes_geometry_encoding"} == set(
            parameters
        ) - {"path"}
        assert options["scale_factors"].default == (DEFAULT_SCALE_FACTORS,)
        assert parameters["scale_factors"].default == DEFAULT_SCALE_FACTORS
        for name in set(parameters) - {"path", "scale_factors"}:
            assert options[name].default == parameters[name].default

    def test_label_help_explains_the_native_level_and_overlap_rule(self, runner: CliRunner) -> None:
        result = runner.invoke(cli, ["pyxa", "--help"])
        assert result.exit_code == 0, result.output
        help_text = " ".join(result.output.split())
        assert "Write 3D cell labels on this native mosaic level, finest first." in help_text
        assert "The highest label ID wins overlaps." in help_text
