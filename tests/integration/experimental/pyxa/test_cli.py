"""End-to-end Pyxa conversion through the public CLI."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from spatialdata import read_zarr
from spatialdata.models import get_table_keys
from spatialdata.transformations import BaseTransformation, get_transformation
from xarray import DataArray, DataTree

from spatialdata_io._cli import cli
from spatialdata_io.experimental import pyxa
from spatialdata_io.readers._utils.errors import ReaderFormatError
from tests._assertions import json_object
from tests.integration.experimental.pyxa._fixtures import append_invalid_plane, write_export, write_mosaic

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner


class TestPyxaCommands:
    def test_explicit_native_levels_and_volume_chunks(self, tmp_path: Path, runner: CliRunner) -> None:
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
                "--elements",
                "mosaic_image",
                "--elements",
                "cell_labels",
                "--image-level",
                "1",
                "--label-level",
                "0",
                "--scale-factors",
                "2",
                "--chunks",
                "1",
                "--chunks",
                "2",
                "--chunks",
                "2",
                "--chunks",
                "2",
            ],
        )
        assert result.exit_code == 0, (result.exception, result.output)
        data = read_zarr(output)
        image = data.images["mosaic_image"]
        labels = data.labels["cell_labels"]
        assert isinstance(image, DataTree)
        assert isinstance(labels, DataTree)
        assert image["scale0"]["image"].shape == (1, 3, 3, 4)
        assert image["scale1"]["image"].shape == (1, 1, 1, 2)
        assert labels["scale0"]["image"].shape == (5, 5, 7)
        assert labels["scale0"]["image"].data.chunksize == (2, 2, 2)
        assert labels["scale1"]["image"].shape == (2, 2, 3)

    def test_default_pyramids_match_on_the_same_volume_grid(self, tmp_path: Path, runner: CliRunner) -> None:
        source = write_export(tmp_path / "source", split=True)
        write_mosaic(source / "Region/mosaic/mosaic_3d.ome.zarr", finest_shape=(16, 8, 16))
        output = tmp_path / "combined.zarr"

        result = runner.invoke(
            cli,
            ["pyxa", "-i", str(source), "-o", str(output), "--elements", "mosaic_image", "--elements", "cell_labels"],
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

    def test_staged_workshop_conversion(
        self, tmp_path: Path, runner: CliRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        source = write_export(tmp_path / "blobs")
        append_invalid_plane(source / "segmentation_geometries_v1.parquet")
        root = tmp_path / "region"
        root.mkdir()
        for file in source.iterdir():
            (root / file.name).symlink_to(file)
        python_store = tmp_path / "python.zarr"
        cli_store = tmp_path / "cli.zarr"
        with pytest.raises(ReaderFormatError, match="cell_007"):
            pyxa(root, elements=("cell_labels",), path_policy="relaxed")
        data = pyxa(
            root,
            elements=("cells", "mosaic_image", "cell_labels"),
            analysis=True,
            invalid_geometries="drop",
            image_level=0,
            label_level=0,
            path_policy="relaxed",
        )
        assert isinstance(data.tables["table"].X, sparse.csr_array)
        data.write(python_store)
        monkeypatch.chdir(tmp_path)
        name = "mosaic_3d.ome.zarr.zip"
        (tmp_path / name).write_bytes(b"wrong store")
        result = runner.invoke(
            cli,
            [
                "pyxa",
                "-i",
                "region",
                "-o",
                str(cli_store),
                "--elements",
                "cells",
                "--elements",
                "mosaic_image",
                "--elements",
                "cell_labels",
                "--analysis",
                "--invalid-geometries",
                "drop",
                "--image-level",
                "0",
                "--label-level",
                "0",
                "--mosaic-source",
                name,
                "--path-policy",
                "relaxed",
            ],
        )
        assert result.exit_code == 0, (result.exception, result.output)
        source.rename(tmp_path / "offline")
        for store in (python_store, cli_store):
            restored = read_zarr(store)
            assert {key for _, key, _ in restored.gen_elements()} == {
                "table",
                "cell_centroids",
                "mosaic_image",
                "cell_labels",
            }
            table = restored.tables["table"]
            assert get_table_keys(table) == ("cell_centroids", "region", "cell_id")
            assert table.obs_names.tolist() == ["cell_007", "cell_2", "cell_10"]
            assert table.obs["cell_id"].tolist() == table.obs_names.tolist()
            assert table.obs["label_id"].tolist() == [1, 3, 2]
            assert isinstance(table.obs, pd.DataFrame)
            assert table.obs["Cluster"].dropna().tolist() == ["7", "007"]
            assert pd.isna(table.obs.loc["cell_2", "Cluster"])
            assert isinstance(table.X, sparse.csr_array | sparse.csr_matrix)
            expression = sparse.csr_array(table.X)
            np.testing.assert_array_equal(expression.data, [2, 1, 1])
            np.testing.assert_array_equal(expression.indptr, [0, 2, 2, 3])
            np.testing.assert_array_equal(expression.indices, [0, 2, 1])
            assert restored.points["cell_centroids"].compute().index.tolist() == ["cell_10", "cell_007", "cell_2"]
            image = restored.images["mosaic_image"]
            labels = restored.labels["cell_labels"]
            assert isinstance(image, DataArray)
            assert isinstance(labels, DataArray)
            assert image[0, 0, 0, 5].compute().item() == 5
            values = labels.to_numpy()
            assert (values[0, 0, 5], values[2, 0, 0], values[4, 1, 6]) == (0, 3, 2)
            axes = ("z", "y", "x")
            for raster in (image, labels):
                transform = get_transformation(raster, "global")
                assert isinstance(transform, BaseTransformation)
                np.testing.assert_array_equal(
                    transform.to_affine_matrix(axes, axes) @ [0.5, 0.5, 0.5, 1], [-1, 0, 0, 1]
                )

    @pytest.mark.parametrize("product", ["cell_labels", "mosaic_image"])
    def test_standalone_native_raster(self, tmp_path: Path, runner: CliRunner, product: str) -> None:
        root = write_export(tmp_path / "source")
        (root / "cell_by_gene_v1.csv").unlink()
        output = tmp_path / "output.zarr"
        result = runner.invoke(
            cli, ["pyxa", "-i", str(root), "-o", str(output), "--elements", product, "--scale-factors", "none"]
        )
        assert result.exit_code == 0, (result.exception, result.output)
        root.rename(tmp_path / "offline")
        restored = read_zarr(output)
        assert [key for _, key, _ in restored.gen_elements()] == [product]
        assert json_object(restored.attrs, "spatialdata_io", "dataset") == {"assumed_micrometre_axes": ["z", "y", "x"]}
        raster = restored[product]
        assert isinstance(raster, DataArray)
        assert raster.to_numpy().max() == (3 if product == "cell_labels" else 174)

    @pytest.mark.parametrize(
        ("args", "reason"),
        [
            (["--elements", "cells", "--elements", "cells"], "distinct"),
            (["--image-level", "0"], "mosaic_image"),
            (["--elements", "transcripts"], "cell_assigned_gene"),
            ([], "already exists"),
        ],
    )
    def test_nonzero_exit_preserves_inputs(
        self, tmp_path: Path, runner: CliRunner, args: list[str], reason: str
    ) -> None:
        root = write_export(tmp_path / "region", complete=False)
        before = {file.name: file.read_bytes() for file in root.iterdir()}
        output = tmp_path / "output.zarr"
        if not args:
            output.mkdir()
            (output / "occupied").touch()
        result = runner.invoke(cli, ["pyxa", "-i", str(root), "-o", str(output), *args])
        assert result.exit_code != 0
        assert reason in str(result.exception) + result.output
        assert {file.name: file.read_bytes() for file in root.iterdir()} == before
