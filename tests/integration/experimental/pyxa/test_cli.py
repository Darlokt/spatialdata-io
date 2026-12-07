"""End-to-end Pyxa conversion through the public CLI."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from spatialdata import read_zarr
from spatialdata.transformations import BaseTransformation, get_transformation
from xarray import DataTree

from spatialdata_io._cli import cli
from tests.integration.experimental.pyxa._fixtures import write_export, write_mosaic

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner


@pytest.mark.cli
class TestPyxaCommands:
    @pytest.mark.parametrize("scale_option", ["2", "auto"])
    def test_converts_reader_and_labels(self, tmp_path: Path, runner: CliRunner, scale_option: str) -> None:
        source = write_export(tmp_path / "source")
        output = tmp_path / "combined.zarr"
        result = runner.invoke(
            cli,
            [
                "pyxa",
                "-i",
                str(source),
                "-o",
                str(output),
                "--image-level",
                "0" if scale_option == "auto" else "1",
                "--label-level",
                "0",
                "--scale-factors",
                scale_option,
                "--chunks",
                "1",
                "--chunks",
                "2",
                "--chunks",
                "2",
                "--chunks",
                "2",
                "--boundaries",
                "planes",
            ],
        )
        assert result.exit_code == 0, (result.output, result.exception)
        source.rename(tmp_path / "source-offline")
        data = read_zarr(output)
        assert set(data.labels) == {"cell_labels"}
        assert set(data.shapes) == {"cell_boundaries_z"}
        assert set(data.images) == {"mosaic_image"}
        assert data.tables["table"].obs["label_id"].tolist() == [1, 3, 2]
        image = data.images["mosaic_image"]
        assert isinstance(image, DataTree)
        labels = data.labels["cell_labels"]
        assert isinstance(labels, DataTree)
        if scale_option == "auto":
            assert list(image.children) == list(labels.children) == ["scale0", "scale1"]
            assert dict(image.children["scale1"].sizes) == {"c": 1, "z": 2, "y": 2, "x": 3}
            for name in image.children:
                pixels = image[name]["image"]
                mask = labels[name]["image"]
                assert pixels.shape[1:] == mask.shape
                assert pixels.data.chunks[1:] == mask.data.chunks
                assert mask.data.chunksize == (2, 2, 2)
        else:
            assert dict(image.children["scale0"].sizes) == {"c": 1, "z": 3, "y": 3, "x": 4}
            assert dict(image.children["scale1"].sizes) == {"c": 1, "z": 1, "y": 1, "x": 2}
            assert dict(labels.children["scale1"].sizes) == {"z": 2, "y": 2, "x": 3}
        base = labels.children["scale0"]["image"]
        expected = np.zeros((5, 5, 7), dtype=np.uint32)
        expected[0, :, :5] = 1
        expected[0, :2, 5:] = 1
        expected[2, :, :5] = 3
        expected[4, :4, 5:] = 2
        assert base.dims == ("z", "y", "x")
        np.testing.assert_array_equal(base.to_numpy(), expected, strict=True)

    def test_default_pyramids_match_on_the_same_volume_grid(self, tmp_path: Path, runner: CliRunner) -> None:
        source = write_export(tmp_path / "source", split=True)
        write_mosaic(source / "Region/mosaic/mosaic_3d.ome.zarr", finest_shape=(16, 8, 16))
        output = tmp_path / "combined.zarr"

        result = runner.invoke(
            cli, ["pyxa", "-i", str(source), "-o", str(output), "--image-level", "0", "--label-level", "0"]
        )

        assert result.exit_code == 0, (result.output, result.exception)
        source.rename(tmp_path / "source-offline")
        restored = read_zarr(output)
        image, labels = restored.images["mosaic_image"], restored.labels["cell_labels"]
        assert isinstance(image, DataTree)
        assert isinstance(labels, DataTree)
        assert list(image.children) == list(labels.children) == ["scale0", "scale1"]
        for key, depth in (("scale0", 16), ("scale1", 8)):
            pixels, mask = image[key]["image"], labels[key]["image"]
            assert pixels.shape[1:] == mask.shape == (depth, 8, 16)
            assert pixels.data.chunks[1:] == mask.data.chunks
            assert mask.data.chunksize == (8, 8, 16)
            image_transform = get_transformation(pixels, "global")
            label_transform = get_transformation(mask, "global")
            assert isinstance(image_transform, BaseTransformation)
            assert isinstance(label_transform, BaseTransformation)
            axes = ("z", "y", "x")
            np.testing.assert_array_equal(
                image_transform.to_affine_matrix(axes, axes), label_transform.to_affine_matrix(axes, axes)
            )

    @pytest.mark.parametrize("option", ["--image-level", "--label-level"])
    def test_requires_nonnegative_levels(self, tmp_path: Path, runner: CliRunner, option: str) -> None:
        source = write_export(tmp_path / "source")
        failed = runner.invoke(cli, ["pyxa", "-i", str(source), "-o", str(tmp_path / "bad.zarr"), option, "-1"])
        assert failed.exit_code == 2
