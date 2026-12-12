"""Typed MERSCOPE command options and exact reader forwarding."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from spatialdata_io._cli.commands.merscope import merscope_command

if TYPE_CHECKING:
    from click.testing import CliRunner
    from pytest_mock import MockerFixture


class TestMerscopeCommand:
    """Keep inclusion, layer, chunk and source selection aligned with the reader."""

    def test_explicit_options_keep_order_and_relative_vpt_path(
        self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture
    ) -> None:
        reader = mocker.patch("spatialdata_io.readers.merscope.merscope")
        output = tmp_path / "output.zarr"
        arguments = [
            "--input",
            str(tmp_path),
            "--output",
            str(output),
            "--vpt-directory",
            "analysis",
            "--mosaic-z-layers",
            "2",
            "--mosaic-z-layers",
            "0",
            "--boundary-z-layers",
            "3",
            "--boundary-z-layers",
            "1",
            "--stains",
            "DAPI",
            "--region-id",
            "region",
            "--slide-id",
            "slide",
            "--elements",
            "cell_boundary_slices",
            "--elements",
            "mosaics",
            "--elements",
            "mosaics",
            "--invalid-geometries",
            "drop",
            "--path-policy",
            "relaxed",
            "--shapes-geometry-encoding",
            "geoarrow",
            "--scale-factors",
            "2",
            "--scale-factors",
            "3",
            "--chunks",
            "1",
            "--chunks",
            "16",
            "--chunks",
            "32",
        ]
        result = runner.invoke(merscope_command, arguments)
        assert result.exit_code == 0, result.output
        reader.assert_called_once_with(
            tmp_path,
            vpt_directory=Path("analysis"),
            elements=("cell_boundary_slices", "mosaics", "mosaics"),
            mosaic_z_layers=(2, 0),
            boundary_z_layers=(3, 1),
            stains=("DAPI",),
            region_id="region",
            slide_id="slide",
            invalid_geometries="drop",
            scale_factors=(2, 3),
            chunks=(1, 16, 32),
            path_policy="relaxed",
        )
        reader.return_value.write.assert_called_once_with(
            output, raster_compressor=None, shapes_geometry_encoding="geoarrow"
        )

    @pytest.mark.parametrize(
        "arguments", [["--mosaic-z-layers", "-1"], ["--boundary-z-layers", "-1"], ["--elements", "unknown"]]
    )
    def test_invalid_options_fail_before_reader(
        self, tmp_path: Path, runner: CliRunner, mocker: MockerFixture, arguments: list[str]
    ) -> None:
        reader = mocker.patch("spatialdata_io.readers.merscope.merscope")
        result = runner.invoke(
            merscope_command, ["--input", str(tmp_path), "--output", str(tmp_path / "output.zarr"), *arguments]
        )
        assert result.exit_code == 2, result.output
        reader.assert_not_called()

    def test_help(self, runner: CliRunner) -> None:
        result = runner.invoke(merscope_command, ["--help"])
        assert result.exit_code == 0
        for option in (
            "--vpt-directory",
            "--mosaic-z-layers",
            "--elements",
            "--boundary-z-layers",
            "--scale-factors",
            "--chunks",
        ):
            assert option in result.output
