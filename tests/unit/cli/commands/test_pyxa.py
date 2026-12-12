"""Public options for importing a Pyxa region."""

from __future__ import annotations

from inspect import signature
from pathlib import Path
from typing import TYPE_CHECKING, get_args

import click

from spatialdata_io._cli import cli
from spatialdata_io.experimental import pyxa
from spatialdata_io.experimental.pyxa._layout import Element

if TYPE_CHECKING:
    from click.testing import CliRunner
    from pytest_mock import MockerFixture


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
                "--analysis",
                "--elements",
                "cell_labels",
                "--elements",
                "mosaic_image",
                "--elements",
                "cells",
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
                "--mosaic-source",
                "image.zip",
                "--invalid-geometries",
                "drop",
            ],
        )
        assert result.exit_code == 0, result.output
        reader.assert_called_once_with(
            tmp_path,
            elements=("cell_labels", "mosaic_image", "cells"),
            analysis=True,
            image_level=2,
            label_level=0,
            scale_factors=(2, 3),
            chunks=(1, 2, 64, 128),
            mosaic_source=Path("image.zip"),
            invalid_geometries="drop",
            path_policy="strict",
        )
        reader.return_value.write.assert_called_once_with(
            tmp_path / "out", raster_compressor=None, shapes_geometry_encoding=None
        )

    def test_python_defaults_and_choices(self, runner: CliRunner, tmp_path: Path, mocker: MockerFixture) -> None:
        reader = mocker.patch("spatialdata_io.experimental.pyxa.pyxa")
        result = runner.invoke(cli, ["pyxa", "-i", str(tmp_path), "-o", str(tmp_path / "store")])
        assert result.exit_code == 0, result.output
        reader.assert_called_once_with(
            tmp_path, **{name: param.default for name, param in signature(pyxa).parameters.items() if name != "path"}
        )
        option = next(param for param in cli.commands["pyxa"].params if param.name == "elements")
        assert isinstance(option.type, click.Choice)
        assert tuple(option.type.choices) == get_args(Element)
        help_text = runner.invoke(cli, ["pyxa", "--help"]).output
        assert "cell_centroids" in help_text
        assert "finest" in help_text
