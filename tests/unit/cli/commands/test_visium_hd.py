"""Test Visium HD CLI conversion, defaults and explicit product selection."""

from __future__ import annotations

from typing import TYPE_CHECKING, get_args

from spatialdata_io._cli.commands.visium_hd import visium_hd_command
from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.readers.visium_hd._layout import Element

if TYPE_CHECKING:
    from pathlib import Path
    from unittest.mock import MagicMock

    from click.testing import CliRunner
    from pytest_mock import MockerFixture


class TestVisiumHdCommand:
    """Verify typed repeated and paired flag options."""

    def test_defaults(self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture, reader_result: MagicMock) -> None:
        reader = mocker.patch("spatialdata_io.readers.visium_hd.visium_hd", return_value=reader_result)
        output = tmp_path / "output.zarr"
        result = runner.invoke(visium_hd_command, ["--input", str(tmp_path), "--output", str(output)])
        assert result.exit_code == 0, result.output
        reader.assert_called_once_with(
            tmp_path,
            elements=None,
            bin_sizes="all",
            bin_geometry="labels",
            bin_counts="filtered",
            cell_counts="filtered",
            make_var_names_unique=True,
            invalid_geometries="keep",
            fullres_image_file=None,
            data_axes=None,
            tiff_series=None,
            scale_factors=DEFAULT_SCALE_FACTORS,
            chunks=DEFAULT_CHUNKS,
            path_policy="strict",
        )
        reader_result.write.assert_called_once_with(output, raster_compressor=None, shapes_geometry_encoding=None)

    def test_explicit_selection(self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture) -> None:
        reader = mocker.patch("spatialdata_io.readers.visium_hd.visium_hd")
        result = runner.invoke(
            visium_hd_command,
            [
                "-i",
                str(tmp_path),
                "-o",
                str(tmp_path / "out.zarr"),
                "--elements",
                "nucleus_table",
                "--elements",
                "bins",
                "--bin-sizes",
                "8",
                "--bin-sizes",
                "2",
                "--bin-counts",
                "raw",
                "--cell-counts",
                "raw",
                "--no-make-var-names-unique",
            ],
        )
        assert result.exit_code == 0, result.output
        options = reader.call_args.kwargs
        assert options["elements"] == ("nucleus_table", "bins")
        assert options["bin_sizes"] == (8, 2)
        assert options["cell_counts"] == options["bin_counts"] == "raw"
        assert options["make_var_names_unique"] is False
        option = next(param for param in visium_hd_command.params if param.name == "elements")
        assert set(getattr(option.type, "choices", ())) == set(get_args(Element))

    def test_all_is_exclusive(self, tmp_path: Path, runner: CliRunner) -> None:
        result = runner.invoke(
            visium_hd_command,
            ["-i", str(tmp_path), "-o", str(tmp_path / "out.zarr"), "--bin-sizes", "8", "--bin-sizes", "all"],
        )
        assert result.exit_code == 2
        assert "--bin-sizes" in result.output
