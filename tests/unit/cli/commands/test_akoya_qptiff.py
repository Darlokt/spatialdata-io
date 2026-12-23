"""Translate Click choices into exact PhenoCycler reader and writer arguments."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from spatialdata_io._cli.commands.akoya_qptiff import akoya_qptiff_command

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner
    from pytest_mock import MockerFixture


class TestAkoyaQptiffCommand:
    def test_help_describes_products(self, runner: CliRunner) -> None:
        assert "default fullres_image" in runner.invoke(akoya_qptiff_command, ["--help"]).output

    def test_typed_associations(self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture) -> None:
        reader = mocker.patch("spatialdata_io.readers.akoya_qptiff.akoya_qptiff")
        output = tmp_path / "out.zarr"
        result = runner.invoke(
            akoya_qptiff_command,
            [
                "-i",
                str(tmp_path),
                "-o",
                str(output),
                "--elements",
                "instance_labels",
                "--elements",
                "fullres_image",
                "--regions",
                "B",
                "--regions",
                "Scan A",
                "--label-files",
                "Scan A",
                "relative mask.tif",
                "--label-files",
                "B",
                "other.tif",
                "--labels-to-image",
                "B",
                "2",
                "3",
                "5",
                "-1",
                "4",
                "7",
                "--channel-names",
                "T cells",
                "--channel-names",
                "DNA",
                "--scale-factors",
                "none",
                "--chunks",
                "64",
                "--path-policy",
                "relaxed",
                "--raster-compressor",
                "zstd",
                "4",
            ],
        )
        assert result.exit_code == 0, result.output
        kwargs = reader.call_args.kwargs
        assert kwargs["elements"] == ("instance_labels", "fullres_image")
        assert kwargs["regions"] == ("B", "Scan A")
        assert kwargs["label_files"] == {"Scan A": "relative mask.tif", "B": "other.tif"}
        assert kwargs["channel_names"] == ("T cells", "DNA")
        assert kwargs["scale_factors"] == ()
        assert kwargs["chunks"] == 64
        assert kwargs["path_policy"] == "relaxed"
        assert "raster_compressor" not in kwargs
        matrix = kwargs["labels_to_image"]["B"].matrix
        np.testing.assert_array_equal(matrix @ [11, 13, 1], [66, 48, 1])
        reader.return_value.write.assert_called_once_with(output, raster_compressor={"zstd": 4})

    @pytest.mark.parametrize(
        "args",
        [
            ["--label-files", "A", "first", "--label-files", "A", "second"],
            ["--labels-to-image", "A", "1", "0", "0", "0", "1", "0"] * 2,
            ["--labels-to-image", "A", "1", "0"],
            ["--elements", "labels"],
        ],
    )
    def test_invalid_syntax(self, tmp_path: Path, runner: CliRunner, args: list[str]) -> None:
        result = runner.invoke(akoya_qptiff_command, ["-i", str(tmp_path), "-o", str(tmp_path / "out.zarr"), *args])
        assert result.exit_code == 2
        assert args[0] in result.output
