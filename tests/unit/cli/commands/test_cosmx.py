"""Typed CosMx command options and exact reader forwarding."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

import pytest

from spatialdata_io._cli.commands.cosmx import cosmx_command
from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.readers.cosmx import cosmx

if TYPE_CHECKING:
    from pathlib import Path
    from unittest.mock import MagicMock

    from click.testing import CliRunner
    from pytest_mock import MockerFixture


pytestmark = pytest.mark.cosmx


class TestCosmxCommand:
    """Keep prefix, transcript and raster options aligned with the reader."""

    def test_default_options(
        self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture, reader_result: MagicMock
    ) -> None:
        reader = mocker.patch("spatialdata_io.readers.cosmx.cosmx", return_value=reader_result)
        output = tmp_path / "output.zarr"
        result = runner.invoke(cosmx_command, ["--input", str(tmp_path), "--output", str(output)])
        assert result.exit_code == 0, result.output
        reader.assert_called_once_with(
            tmp_path,
            file_prefix=None,
            dataset_id=None,
            include_images=True,
            include_labels=True,
            include_transcripts=True,
            pixel_size_um=None,
            scale_factors=DEFAULT_SCALE_FACTORS,
            chunks=DEFAULT_CHUNKS,
            path_policy="strict",
        )
        reader_result.write.assert_called_once_with(output, raster_compressor=None)

    def test_explicit_options(
        self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture, reader_result: MagicMock
    ) -> None:
        reader = mocker.patch("spatialdata_io.readers.cosmx.cosmx", return_value=reader_result)
        arguments = [
            "--file-prefix",
            "Lung5 Rep2",
            "--dataset-id",
            "Lung5_Rep2",
            "--no-include-images",
            "--no-include-labels",
            "--no-include-transcripts",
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
        reader.assert_called_once_with(
            tmp_path,
            file_prefix="Lung5 Rep2",
            dataset_id="Lung5_Rep2",
            include_images=False,
            include_labels=False,
            include_transcripts=False,
            pixel_size_um=None,
            scale_factors=(2,),
            chunks=(3, 512, 512),
            path_policy="strict",
        )

    def test_scalar_chunks(
        self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture, reader_result: MagicMock
    ) -> None:
        reader = mocker.patch("spatialdata_io.readers.cosmx.cosmx", return_value=reader_result)
        result = runner.invoke(
            cosmx_command, ["--input", str(tmp_path), "--output", str(tmp_path / "out.zarr"), "--chunks", "64"]
        )
        assert result.exit_code == 0, result.output
        assert reader.call_args.kwargs["chunks"] == 64

    @pytest.mark.parametrize(
        "arguments",
        [
            ["--chunks", "1", "--chunks", "2"],
            ["--chunks", "0"],
            ["--scale-factors", "1"],
            ["--transcripts", "true"],
            ["--imread-kwargs", "{}"],
            ["--image-models-kwargs", "{}"],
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
        for option in ("--file-prefix", "--dataset-id", "--include-transcripts", "--scale-factors", "--chunks"):
            assert option in result.output

    def test_option_order_matches_the_reader_signature(self) -> None:
        reader = list(inspect.signature(cosmx).parameters)
        options = [parameter.name for parameter in cosmx_command.params]
        assert options == ["input_path", "output_path", *reader[1:-1], "raster_compressor", "path_policy"]

    def test_explicit_pixel_size(self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture) -> None:
        reader = mocker.patch("spatialdata_io.readers.cosmx.cosmx")
        result = runner.invoke(
            cosmx_command,
            [
                "--input",
                str(tmp_path),
                "--output",
                str(tmp_path / "out"),
                "--pixel-size-um",
                "0.18",
            ],
        )
        assert result.exit_code == 0, result.output
        assert reader.call_args.kwargs["pixel_size_um"] == 0.18
