"""Actual Stereo-seq command composition through persisted SpatialData."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from click.testing import CliRunner
from scipy.sparse import csr_array, csr_matrix
from spatialdata import read_zarr
from spatialdata.models import get_table_keys
from spatialdata.transformations import Scale, get_transformation
from xarray import DataTree

from spatialdata_io._cli.commands.stereoseq import stereoseq_command
from tests._assertions import json_object
from tests.integration.readers.stereoseq._fixtures import write_dataset, write_square_gef

if TYPE_CHECKING:
    from pathlib import Path


class TestStereoseqCommand:
    """Exercise selection, physical coordinates and exact table linkage together."""

    def test_cells_to_zarr(self, tmp_path: Path) -> None:
        fixture = write_dataset(tmp_path / "run", family="outs", products=("cells",))
        destination = tmp_path / "cells.zarr"
        invoked = CliRunner().invoke(
            stereoseq_command,
            ["--input", str(fixture.root), "--output", str(destination)],
        )
        assert invoked.exit_code == 0, invoked.output
        restored = read_zarr(destination)
        assert set(restored.tables) == {"cell_table"}
        assert set(restored.points) == {"cell_centroids"}
        table = restored.tables["cell_table"]
        # AnnData owns the sparse container returned by the storage round trip.
        assert isinstance(table.X, csr_array | csr_matrix)
        assert table.X.dtype == np.float32
        np.testing.assert_array_equal(table.X.data, [11, 22])
        np.testing.assert_array_equal(table.X.indices, [0, 1])
        np.testing.assert_array_equal(table.X.indptr, [0, 1, 2])
        assert table.obs_names.tolist() == ["200", "100"]
        assert table.var_names.tolist() == ["z", "a"]
        np.testing.assert_array_equal(table.obsm["spatial"], [[5, 10], [15, 20]])
        np.testing.assert_array_equal(table.obsm["spatial_grid"], [[10, 20], [30, 40]])
        assert get_table_keys(table) == ("cell_centroids", "region", "instance_id")
        points = restored.points["cell_centroids"]
        assert table.obs["instance_id"].tolist() == points.compute().index.tolist()
        transform = get_transformation(points, to_coordinate_system="global")
        assert isinstance(transform, Scale)
        np.testing.assert_array_equal(
            transform.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")),
            np.diag([0.5, 0.5, 1]),
        )

    def test_staged_products(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        fixture = write_dataset(tmp_path / "task", family="outs", products=("cells", "analysis", "registered"))
        # A version 4 square GEF and version 2 cells share a pitch but no format version.
        write_square_gef(fixture.square, profile="id_and_name")
        relative = "outs/analysis/sample.cellbin_0.5.h5ad"
        (tmp_path / relative).mkdir(parents=True)
        args = [
            "-i",
            "task",
            "-o",
            "result.zarr",
            "--elements",
            "bins",
            "--elements",
            "cells",
            "--elements",
            "analyses",
            "--elements",
            "registered_images",
            "--bin-sizes",
            "50",
            "--analysis-files",
            relative,
            "--scale-factors",
            "2",
            "--scale-factors",
            "2",
        ]
        with pytest.warns(UserWarning, match="different schema versions"):
            result = CliRunner().invoke(stereoseq_command, args)
        assert result.exit_code == 0, result.exception
        (tmp_path / "task").rename(tmp_path / "moved")
        restored = read_zarr("result.zarr")
        metadata = json_object(restored.attrs, "spatialdata_io")
        assert "format_version" not in metadata
        assert metadata["dataset"] == {"dataset_id": "sample"}
        analysis = restored.tables["cell_analysis_r0_5_table"]
        assert analysis.uns["bin_type"] == "cell_bins"
        assert analysis.uns["bin_size"] == 1
        assert analysis.uns["resolution"] == 500
        assert analysis.uns["spatialdata_io_positions"]["coordinates"]["spatial"]["calibration"] == {
            "global": "Matching raw GEF cells resolution = 500 nm per grid unit"
        }
        assert set(restored.images) == {"HE_registered_image"}
        assert {k: get_table_keys(v)[0] for k, v in restored.tables.items()} == {
            "bin_50_table": "bin_50_points",
            "cell_table": "cell_centroids",
            "cell_analysis_r0_5_table": "cell_analysis_r0_5_points",
        }

        for table in restored.tables.values():
            region, _, key = get_table_keys(table)
            assert isinstance(region, str)
            assert restored.points[region].compute().index.tolist() == table.obs[key].tolist()
        bins = restored.tables["bin_50_table"]
        assert isinstance(bins.X, csr_array | csr_matrix)
        np.testing.assert_array_equal(bins.X.data, [15, 3])
        np.testing.assert_array_equal(bins.obsm["spatial_grid"], [[50, 0], [1, 2]])
        np.testing.assert_array_equal(bins.obsm["spatial"], [[25, 0], [0.5, 1]])
        image = restored.images["HE_registered_image"]
        assert isinstance(image, DataTree)
        base = image["scale0"]["image"]
        assert base.coords["c"].values.tolist() == [0]
        assert base.data[0, 2, 5].compute() == 53
        transform = get_transformation(image, to_coordinate_system="global")
        assert not isinstance(transform, dict)
        matrix = transform.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))
        np.testing.assert_array_equal(matrix @ [5.5, 2.5, 1], [2.5, 1, 1])

    @pytest.mark.parametrize(
        "args", [["--elements", "bins", "--bin-sizes", "all"], ["--elements", "cells", "--elements", "cells"]]
    )
    def test_failure_leaves_no_store(self, tmp_path: Path, args: list[str]) -> None:
        write_dataset(tmp_path, family="outs", products=("cells",))
        out = tmp_path / "result.zarr"
        result = CliRunner().invoke(stereoseq_command, ["-i", str(tmp_path), "-o", str(out), *args])
        assert result.exit_code != 0
        assert not out.exists()
