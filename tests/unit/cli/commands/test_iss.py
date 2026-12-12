"""ISS command syntax, typed paths and writer options."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from spatialdata_io._cli.commands.iss import iss_command

if TYPE_CHECKING:
    from click.testing import CliRunner
    from pytest_mock import MockerFixture


def test_help_describes_products(runner: CliRunner) -> None:
    help_text = runner.invoke(iss_command, ["--help"]).output
    for name in ("raw.ome.tif", "label.ome.tif", "iss.h5ad", "--no-make-var-names-unique"):
        assert name in help_text


def test_lexical_paths_and_typed_arguments(tmp_path: Path, runner: CliRunner, mocker: MockerFixture) -> None:
    reader = mocker.patch("spatialdata_io.experimental.iss.iss")
    output = tmp_path / "out.zarr"
    result = runner.invoke(
        iss_command,
        [
            "-i",
            str(tmp_path),
            "-o",
            str(output),
            "--elements",
            "cell_labels",
            "--elements",
            "cell_labels",
            "--elements",
            "table",
            "--fullres-image-file",
            "image.tif",
            "--cell-labels-file",
            "mask.tif",
            "--table-file",
            "cells.h5ad",
            "--make-var-names-unique",
            "--no-make-var-names-unique",
            "--label-id-column",
            "Mask ID",
            "--data-axes",
            "CYX",
            "--scale-factors",
            "2",
            "--chunks",
            "1",
            "--chunks",
            "256",
            "--chunks",
            "128",
            "--raster-compressor",
            "zstd",
            "4",
            "--path-policy",
            "relaxed",
        ],
    )
    assert result.exit_code == 0, result.output
    reader.assert_called_once_with(
        tmp_path,
        elements=("cell_labels", "cell_labels", "table"),
        fullres_image_file=Path("image.tif"),
        cell_labels_file=Path("mask.tif"),
        table_file=Path("cells.h5ad"),
        make_var_names_unique=False,
        label_id_column="Mask ID",
        data_axes="CYX",
        scale_factors=(2,),
        chunks=(1, 256, 128),
        path_policy="relaxed",
    )
    reader.return_value.write.assert_called_once_with(output, raster_compressor={"zstd": 4})
