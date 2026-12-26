"""Translate Click choices into exact CODEX reader and writer arguments."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from spatialdata_io._cli.commands.codex import codex_command

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner
    from pytest_mock import MockerFixture


class TestCodexCommand:
    def test_help_describes_products(self, runner: CliRunner) -> None:
        assert "cell_circles" in runner.invoke(codex_command, ["--help"]).output

    def test_keyed_masks(self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture) -> None:
        reader = mocker.patch("spatialdata_io.readers.codex.codex")
        output = tmp_path / "out.zarr"
        result = runner.invoke(
            codex_command,
            [
                *("-i", str(tmp_path), "-o", str(output)),
                *("--elements", "cell_labels", "--elements", "fullres_image"),
                *("--regions", "B", "--regions", "Scan A"),
                *("--label-files", "Scan A", "relative mask.tif"),
                *("--label-files", "B", "other.tif"),
                *("--labels-to-image", "B", "2", "3", "5", "-1", "4", "7"),
                *("--scale-factors", "none", "--chunks", "64"),
                *("--path-policy", "relaxed"),
                *("--raster-compressor", "zstd", "4"),
            ],
        )
        assert result.exit_code == 0, result.output
        kwargs = reader.call_args.kwargs
        assert kwargs["elements"] == ("cell_labels", "fullres_image")
        assert kwargs["regions"] == ("B", "Scan A")
        assert kwargs["label_files"] == {"Scan A": "relative mask.tif", "B": "other.tif"}
        assert kwargs["scale_factors"] == ()
        assert kwargs["chunks"] == 64
        assert kwargs["path_policy"] == "relaxed"
        assert "raster_compressor" not in kwargs
        matrix = kwargs["labels_to_image"]["B"].matrix
        np.testing.assert_array_equal(matrix @ [11, 13, 1], [66, 48, 1])
        reader.return_value.write.assert_called_once_with(
            output, raster_compressor={"zstd": 4}, shapes_geometry_encoding=None
        )

    def test_registered_mask_target(self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture) -> None:
        reader = mocker.patch("spatialdata_io.readers.codex.codex")
        result = runner.invoke(
            codex_command,
            [
                *("-i", str(tmp_path), "-o", str(tmp_path / "out.zarr")),
                *("--elements", "table", "--elements", "cell_labels"),
                *("--cell-table-file", "cells.csv"),
                *("--fullres-image-file", "slide.tif"),
                *("--label-files", "flat", "mask.tif"),
                *("--experiment-file", "exp.json"),
                *("--table-pixel-size-um", "0.5"),
                *("--image-to-table", "1", "0", "-3", "0", "1", "4"),
                *("--table-target", "cell_labels"),
            ],
        )
        assert result.exit_code == 0, result.output
        kwargs = reader.call_args.kwargs
        assert kwargs["table_pixel_size_um"] == 0.5
        assert kwargs["cell_table_file"] == "cells.csv"
        assert kwargs["experiment_file"] == "exp.json"
        assert kwargs["fullres_image_file"] == "slide.tif"
        assert kwargs["table_target"] == "cell_labels"
        np.testing.assert_array_equal(kwargs["image_to_table"].matrix, [[1, 0, -3], [0, 1, 4], [0, 0, 1]])

    @pytest.mark.parametrize(
        "args",
        [
            ["--label-files", "A", "first", "--label-files", "A", "second"],
            ["--labels-to-image", "A", "1", "0", "0", "0", "1", "0"] * 2,
            ["--labels-to-image", "A", "1", "0"],
            ["--elements", "labels"],
            ["--image-to-table", "1", "0"],
            ["--pixel-size-um", "0.5"],
            ["--read-tables"],
            ["--image-file", "f.tif"],
            ["--labels", "mask.tif"],
        ],
    )
    def test_invalid_syntax(self, tmp_path: Path, runner: CliRunner, args: list[str]) -> None:
        result = runner.invoke(codex_command, ["-i", str(tmp_path), "-o", str(tmp_path / "out.zarr"), *args])
        assert result.exit_code == 2
        assert args[0] in result.output
