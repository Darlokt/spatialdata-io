"""Translate DBiT CLI syntax into typed reader and writer arguments."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from spatialdata_io._cli.commands.dbit import dbit_command

if TYPE_CHECKING:
    from click.testing import CliRunner
    from pytest_mock import MockerFixture


def test_typed_overrides(tmp_path: Path, runner: CliRunner, mocker: MockerFixture) -> None:
    reader = mocker.patch("spatialdata_io.readers.dbit.dbit")
    dest = tmp_path / "out.zarr"
    args = [
        "-i",
        str(tmp_path),
        "-o",
        str(dest),
        "--elements",
        "tissue_image",
        "--elements",
        "spots",
        "--dataset-id",
        "embryo",
        "--table-file",
        "counts.h5ad",
        "--barcode-positions-file",
        "map.txt",
        "--tissue-image-file",
        "images/crop.tif",
        "--image-alignment",
        "grid_extent",
        "--spot-inset",
        "0",
        "--data-axes",
        "CYX",
        "--tiff-series",
        "2",
        "--tiff-level",
        "1",
        "--scale-factors",
        "none",
        "--chunks",
        "1",
        "--chunks",
        "64",
        "--chunks",
        "32",
    ]
    result = runner.invoke(dbit_command, args)
    assert result.exit_code == 0, result.output
    reader.assert_called_once_with(
        tmp_path,
        elements=("tissue_image", "spots"),
        dataset_id="embryo",
        table_file=Path("counts.h5ad"),
        barcode_positions_file=Path("map.txt"),
        tissue_image_file=Path("images/crop.tif"),
        image_alignment="grid_extent",
        spot_inset=0.0,
        data_axes="CYX",
        tiff_series=2,
        tiff_level=1,
        scale_factors=(),
        chunks=(1, 64, 32),
        path_policy="strict",
    )
    reader.return_value.write.assert_called_once_with(dest, raster_compressor=None, shapes_geometry_encoding=None)
