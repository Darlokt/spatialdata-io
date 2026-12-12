"""Test the Visium command boundary."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from spatialdata_io._cli.commands.visium import visium_command

if TYPE_CHECKING:
    from click.testing import CliRunner
    from pytest_mock import MockerFixture


class TestVisiumCommand:
    """Verify exact typed option forwarding without decoder internals."""

    def test_forwards_supported_options_and_writes_output(
        self,
        tmp_path: Path,
        runner: CliRunner,
        mocker: MockerFixture,
    ) -> None:
        reader = mocker.patch("spatialdata_io.readers.visium.visium")
        output = tmp_path / "output.zarr"

        result = runner.invoke(
            visium_command,
            [
                "--input",
                str(tmp_path),
                "--output",
                str(output),
                "--dataset-id",
                "sample",
                "--counts-source",
                "raw_feature_bc_matrix.h5",
                "--fullres-image-file",
                "image.tif",
                "--elements",
                "fullres_image",
                "--elements",
                "spots",
                "--no-make-var-names-unique",
                "--data-axes",
                "ZCYX",
                "--tiff-series",
                "2",
                "--scale-factors",
                "2",
                "--chunks",
                "1",
                "--chunks",
                "256",
                "--chunks",
                "256",
            ],
        )

        assert result.exit_code == 0, result.output
        reader.assert_called_once_with(
            tmp_path,
            dataset_id="sample",
            counts_source=Path("raw_feature_bc_matrix.h5"),
            fullres_image_file=Path("image.tif"),
            elements=("fullres_image", "spots"),
            make_var_names_unique=False,
            data_axes="ZCYX",
            tiff_series=2,
            scale_factors=(2,),
            chunks=(1, 256, 256),
            path_policy="strict",
        )
        reader.return_value.write.assert_called_once_with(output, raster_compressor=None, shapes_geometry_encoding=None)
