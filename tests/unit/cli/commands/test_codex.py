"""Verify the explicit CODEX Click surface and reader forwarding."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import click
import pytest

from spatialdata_io._cli.commands.codex import codex_command
from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS

if TYPE_CHECKING:
    from unittest.mock import MagicMock

    from click.testing import CliRunner
    from pytest_mock import MockerFixture


class TestCodexCommand:
    """Keep option names, types, defaults, and raster options aligned."""

    def test_forwards_options_and_writes_output(
        self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture, reader_result: MagicMock
    ) -> None:
        reader = mocker.patch("spatialdata_io.readers.codex.codex", return_value=reader_result)
        output = tmp_path / "output.zarr"

        result = runner.invoke(
            codex_command,
            [
                "--input",
                str(tmp_path),
                "--output",
                str(output),
                "--cell-table-file",
                "cells.fcs",
                "--image-file",
                "stitched.tif",
                "--data-axes",
                "CYX",
                "--tiff-series",
                "1",
                "--scale-factors",
                "2",
                "--scale-factors",
                "4",
                "--chunks",
                "1",
                "--chunks",
                "16",
                "--chunks",
                "32",
            ],
        )

        assert result.exit_code == 0, result.output
        reader.assert_called_once_with(
            tmp_path,
            regions=None,
            read_tables=True,
            compensation=None,
            cell_table_file=Path("cells.fcs"),
            image_file=Path("stitched.tif"),
            pixel_size_um=None,
            experiment_file=None,
            image_to_table=None,
            data_axes="CYX",
            tiff_series=1,
            scale_factors=(2, 4),
            chunks=(1, 16, 32),
            labels=None,
            labels_to_image=None,
            path_policy="strict",
        )
        reader_result.write.assert_called_once_with(output, raster_compressor=None, shapes_geometry_encoding=None)

    def test_defaults_match_the_reader(self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture) -> None:
        reader = mocker.patch("spatialdata_io.readers.codex.codex")

        result = runner.invoke(codex_command, ["--input", str(tmp_path), "--output", str(tmp_path / "out")])

        assert result.exit_code == 0, result.output
        reader.assert_called_once_with(
            tmp_path,
            regions=None,
            read_tables=True,
            compensation=None,
            cell_table_file=None,
            image_file=None,
            pixel_size_um=None,
            experiment_file=None,
            image_to_table=None,
            data_axes=None,
            tiff_series=None,
            scale_factors=DEFAULT_SCALE_FACTORS,
            chunks=DEFAULT_CHUNKS,
            labels=None,
            labels_to_image=None,
            path_policy="strict",
        )

    def test_selects_regions_without_cell_tables(
        self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture
    ) -> None:
        reader = mocker.patch("spatialdata_io.readers.codex.codex")
        result = runner.invoke(
            codex_command,
            [
                "-i",
                str(tmp_path),
                "-o",
                str(tmp_path / "out"),
                "--regions",
                "reg002",
                "--regions",
                "reg001",
                "--no-read-tables",
            ],
        )
        assert result.exit_code == 0, result.output
        assert reader.call_args.kwargs["regions"] == ("reg002", "reg001")
        assert reader.call_args.kwargs["read_tables"] is False

    def test_scalar_chunks(self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture) -> None:
        reader = mocker.patch("spatialdata_io.readers.codex.codex")

        result = runner.invoke(
            codex_command, ["--input", str(tmp_path), "--output", str(tmp_path / "out"), "--chunks", "16"]
        )

        assert result.exit_code == 0, result.output
        assert reader.call_args.kwargs["chunks"] == 16

    def test_selects_table_compensation(self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture) -> None:
        reader = mocker.patch("spatialdata_io.readers.codex.codex")

        result = runner.invoke(
            codex_command, ["-i", str(tmp_path), "-o", str(tmp_path / "out"), "--compensation", "uncompensated"]
        )

        assert result.exit_code == 0, result.output
        assert reader.call_args.kwargs["compensation"] == "uncompensated"

    @pytest.mark.parametrize(
        "values",
        [
            ["--chunks", "1", "--chunks", "2"],
            ["--chunks", "0"],
            ["--scale-factors", "1"],
            ["--tiff-series", "-1"],
            ["--compensation", "raw"],
            ["--fcs", "false"],
            ["--imread-kwargs", "{}"],
        ],
    )
    def test_invalid_or_removed_options(
        self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture, values: list[str]
    ) -> None:
        reader = mocker.patch("spatialdata_io.readers.codex.codex")

        result = runner.invoke(codex_command, ["--input", str(tmp_path), "--output", str(tmp_path / "out"), *values])

        assert result.exit_code == 2
        reader.assert_not_called()

    def test_option_types_and_defaults(self) -> None:
        options = {parameter.name: parameter for parameter in codex_command.params}

        assert list(options) == [
            "input_path",
            "output_path",
            "regions",
            "read_tables",
            "compensation",
            "cell_table_file",
            "image_file",
            "pixel_size_um",
            "experiment_file",
            "image_to_table",
            "data_axes",
            "tiff_series",
            "scale_factors",
            "chunks",
            "labels",
            "labels_to_image",
            "raster_compressor",
            "shapes_geometry_encoding",
            "path_policy",
        ]
        for name in ("cell_table_file", "image_file"):
            option_type = options[name].type
            assert isinstance(option_type, click.Path)
            assert option_type.type is Path
            assert options[name].default is None
        assert options["data_axes"].default is None
        assert options["tiff_series"].default is None
        assert options["scale_factors"].default == (DEFAULT_SCALE_FACTORS,)
        assert options["chunks"].default == DEFAULT_CHUNKS

    def test_explicit_calibration_options(self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture) -> None:
        reader = mocker.patch("spatialdata_io.readers.codex.codex")
        result = runner.invoke(
            codex_command,
            [
                "--input",
                str(tmp_path),
                "--output",
                str(tmp_path / "out"),
                "--pixel-size-um",
                "0.5",
                "--experiment-file",
                "experiment.json",
                "--image-to-table",
                "[[2,0,10],[0,-2,20],[0,0,1]]",
            ],
        )
        assert result.exit_code == 0, result.output
        assert reader.call_args.kwargs["pixel_size_um"] == 0.5
        assert reader.call_args.kwargs["experiment_file"] == Path("experiment.json")
        matrix = reader.call_args.kwargs["image_to_table"].to_affine_matrix(("x", "y"), ("x", "y"))
        assert matrix.tolist() == [[2, 0, 10], [0, -2, 20], [0, 0, 1]]

    @pytest.mark.parametrize(
        "matrix",
        [
            "invalid",
            "{}",
            "[[1,0],[0,1]]",
            "[[1,0,0],[0,1,0],[0,0,true]]",
            "[[1,0,0],[0,1,0],[0,0,2]]",
            "[[1,0,0],[0,1,0],[1e-9,0,1]]",
            "[[1,0,NaN],[0,1,0],[0,0,1]]",
            "[[1,0,1e400],[0,1,0],[0,0,1]]",
            "[[1,0," + "1" + "0" * 400 + "],[0,1,0],[0,0,1]]",
        ],
    )
    def test_invalid_matrix_json(self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture, matrix: str) -> None:
        reader = mocker.patch("spatialdata_io.readers.codex.codex")
        result = runner.invoke(
            codex_command,
            [
                "--input",
                str(tmp_path),
                "--output",
                str(tmp_path / "out"),
                "--image-to-table",
                matrix,
            ],
        )
        assert result.exit_code == 2, result.output
        reader.assert_not_called()
