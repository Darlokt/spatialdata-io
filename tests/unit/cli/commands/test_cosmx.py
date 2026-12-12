"""Typed CosMx command options and exact reader forwarding."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, get_args

import click
import pytest

from spatialdata_io._cli.commands.cosmx import cosmx_command
from spatialdata_io.readers.cosmx import cosmx
from spatialdata_io.readers.cosmx._layout import Element

if TYPE_CHECKING:
    from pathlib import Path
    from unittest.mock import MagicMock

    from click.testing import CliRunner
    from pytest_mock import MockerFixture


class TestCosmxCommand:
    """Keep prefix, transcript and raster options aligned with the reader."""

    def test_default_options(
        self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture, reader_result: MagicMock
    ) -> None:
        reader = mocker.patch("spatialdata_io.readers.cosmx.cosmx", return_value=reader_result)
        output = tmp_path / "output.zarr"
        result = runner.invoke(cosmx_command, ["--input", str(tmp_path), "--output", str(output)])
        assert result.exit_code == 0, result.output
        defaults = {name: p.default for name, p in inspect.signature(cosmx).parameters.items() if name != "path"}
        reader.assert_called_once_with(tmp_path, **defaults)
        reader_result.write.assert_called_once_with(output, raster_compressor=None)

    def test_explicit_options(
        self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture, reader_result: MagicMock
    ) -> None:
        reader = mocker.patch("spatialdata_io.readers.cosmx.cosmx", return_value=reader_result)
        arguments = [
            "--raster-compressor",
            "zstd",
            "4",
            "--file-prefix",
            "Lung5 Rep2",
            "--elements",
            "cell_labels",
            "--elements",
            "table",
            "--elements",
            "cell_labels",
            "--pixel-size-um",
            "0.18",
            "--path-policy",
            "relaxed",
            "--scale-factors",
            "2",
            "--chunks",
            "3",
            "--chunks",
            "512",
            "--chunks",
            "512",
        ]
        result = runner.invoke(
            cosmx_command, ["--input", str(tmp_path), "--output", str(tmp_path / "out.zarr"), *arguments]
        )
        assert result.exit_code == 0, result.output
        reader_result.write.assert_called_once_with(tmp_path / "out.zarr", raster_compressor={"zstd": 4})
        reader.assert_called_once_with(
            tmp_path,
            file_prefix="Lung5 Rep2",
            elements=("cell_labels", "table", "cell_labels"),
            pixel_size_um=0.18,
            scale_factors=(2,),
            chunks=(3, 512, 512),
            path_policy="relaxed",
        )

    @pytest.mark.parametrize(
        "arguments",
        [
            ["--elements", "labels"],
            ["--dataset-id", "a"],
            ["--include-images"],
            ["--no-include-labels"],
            ["--include-transcripts"],
        ],
    )
    def test_invalid_or_removed_options_fail_before_reader(
        self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture, arguments: list[str]
    ) -> None:
        reader = mocker.patch("spatialdata_io.readers.cosmx.cosmx")
        result = runner.invoke(
            cosmx_command, ["--input", str(tmp_path), "--output", str(tmp_path / "out.zarr"), *arguments]
        )
        assert result.exit_code == 2, result.output
        reader.assert_not_called()

    def test_help(self, runner: CliRunner) -> None:
        result = runner.invoke(cosmx_command, ["--help"])
        assert result.exit_code == 0
        for option in ("--file-prefix", "--elements", "--pixel-size-um", "--scale-factors", "--chunks"):
            assert option in result.output

    def test_option_order_matches_the_reader_signature(self) -> None:
        reader = list(inspect.signature(cosmx).parameters)
        options = [parameter.name for parameter in cosmx_command.params]
        assert options == ["input_path", "output_path", *reader[1:-1], "raster_compressor", "path_policy"]
        elements = cosmx_command.params[2]
        assert elements.multiple
        assert elements.default == ()
        assert isinstance(elements.type, click.Choice)
        assert tuple(elements.type.choices) == get_args(Element)
