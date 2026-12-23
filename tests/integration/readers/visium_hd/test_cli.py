"""Actual CLI composition through reader validation and persisted SpatialData."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from click.testing import CliRunner
from numpy.testing import assert_array_equal
from scipy.sparse import csr_array, csr_matrix
from spatialdata import read_zarr
from spatialdata.models import get_table_keys
from xarray import DataArray

from spatialdata_io._cli.commands.visium_hd import visium_hd_command
from spatialdata_io.readers._utils.errors import ReaderFormatError
from tests._assertions import json_object
from tests.integration.readers.visium_hd._fixtures import (
    PROBE_COUNTS,
    PROBE_IDS,
    double_pixel_size,
    write_bundle,
    write_probe_counts,
)

if TYPE_CHECKING:
    from pathlib import Path


class TestVisiumHDCommand:
    """Exercise the real command, reader and Zarr writer together."""

    def test_bin_scale_conflicts_with_native_reference(self, tmp_path: Path) -> None:
        bundle = write_bundle(tmp_path / "outs", sizes=(2, 16), segmented=False)
        path = double_pixel_size(bundle.root, 16)
        output = tmp_path / "result.zarr"
        invoked = CliRunner().invoke(
            visium_hd_command, ["-i", str(bundle.root), "-o", str(output), "--bin-sizes", "16"]
        )
        assert invoked.exit_code == 1
        assert isinstance(invoked.exception, ReaderFormatError)
        assert any(str(path) in note for note in invoked.exception.__notes__)
        assert "same microns_per_pixel" in str(invoked.exception)
        assert not output.exists()

    def test_auto_coarse_labels(self, tmp_path: Path) -> None:
        bundle = write_bundle(tmp_path / "outs", sizes=(6, 16), segmented=False)
        target = tmp_path / "auto.zarr"

        with pytest.warns(UserWarning, match="no native.*6 µm grid"):
            result = CliRunner().invoke(visium_hd_command, ["-i", str(bundle.root), "-o", str(target)])
        assert result.exit_code == 0, result.output

        reopened = read_zarr(target)
        assert reopened.coordinate_systems == ["global"]
        assert set(reopened.labels) == {"square_006um", "square_016um"}

        dataset = json_object(reopened.attrs, "spatialdata_io", "dataset")
        assert json_object(dataset, "registration")["transform_source"] == "coarse_positions"
        for name, labels in reopened.labels.items():
            table = reopened.tables[name + "_table"]
            assert get_table_keys(table) == (name, "region", "instance_id")
            assert isinstance(labels, DataArray)
            grid = labels.data.compute()
            assert_array_equal(grid[table.obs["array_row"], table.obs["array_col"]], table.obs["instance_id"])
            assert json_object(dataset, "source", "bins", name)["bin_size_um"] in (6, 16)

    def test_source_points(self, tmp_path: Path) -> None:
        bundle = write_bundle(tmp_path / "outs", sizes=(8,), segmented=False)
        target = tmp_path / "points.zarr"
        result = CliRunner().invoke(
            visium_hd_command,
            [
                "-i",
                str(bundle.root),
                "-o",
                str(target),
                "--elements",
                "bins",
                "--bin-sizes",
                "8",
                "--bin-geometry",
                "source_points",
            ],
        )
        assert result.exit_code == 0, result.output
        reopened = read_zarr(target)
        record = json_object(reopened.attrs, "spatialdata_io")
        assert record["reader"] == "visium_hd"
        assert json_object(record, "dataset")["bin_geometry"] == "source_points"
        table = reopened.tables["square_008um_table"]
        assert get_table_keys(table) == ("square_008um", "region", "instance_id")
        coordinates = table.uns["spatialdata_io_positions"]["coordinates"]
        assert list(coordinates) == ["spatial_pixels"]
        assert coordinates["spatial_pixels"]["frame"] == "fullres_pixels"
        assert "calibration" not in coordinates["spatial_pixels"]
        points = reopened.points["square_008um"].compute()
        assert_array_equal(points.index, np.arange(1, 5, dtype=np.uint32), strict=True)
        assert_array_equal(points[["x", "y"]], table.obsm["spatial_pixels"])

    def test_staged_bins_to_zarr(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        bundle = write_bundle(tmp_path / "staged outs", sizes=(2, 8, 16), segmented=False)
        monkeypatch.chdir(tmp_path)
        invoked = CliRunner().invoke(
            visium_hd_command,
            [
                "--input",
                "staged outs",
                "--output",
                "bins.zarr",
                "--elements",
                "bins",
                "--bin-sizes",
                "16",
                "--bin-sizes",
                "8",
            ],
        )
        assert invoked.exit_code == 0, invoked.output
        restored = read_zarr(tmp_path / "bins.zarr")
        assert set(restored.labels) == {"square_008um", "square_016um"}
        assert set(restored.tables) == {"square_008um_table", "square_016um_table"}
        table = restored.tables["square_008um_table"]
        assert get_table_keys(table) == ("square_008um", "region", "instance_id")
        # AnnData controls the sparse container returned by storage round trips.
        assert isinstance(table.X, csr_array | csr_matrix)
        expected = csr_array(bundle.raw[8][bundle.filtered_rows[8]])
        assert_array_equal(table.X.data, expected.data)
        assert_array_equal(table.X.indices, expected.indices)
        assert_array_equal(table.X.indptr, expected.indptr)
        assert table.var_names.tolist() == ["Gene", "Gene-1", "Other"]
        labels = restored.labels["square_008um"]
        assert isinstance(labels, DataArray)
        assert labels.dtype == np.uint32
        grid = labels.data.compute()
        assert_array_equal(grid[table.obs["array_row"], table.obs["array_col"]], table.obs["instance_id"])
        assert restored.coordinate_systems == ["global"]

    def test_native_probe_cli_to_zarr(self, tmp_path: Path) -> None:
        bundle = write_bundle(tmp_path / "outs", version="3.0.0", sizes=(2,), segmented=False)
        path = write_probe_counts(bundle.root)
        (bundle.root / "feature_slice.h5").unlink()
        (path.parent / "filtered_feature_bc_matrix.h5").unlink()
        (path.parent / "raw_feature_bc_matrix.h5").unlink()
        output = tmp_path / "probes.zarr"
        invoked = CliRunner().invoke(
            visium_hd_command,
            [
                "--input",
                str(bundle.root),
                "--output",
                str(output),
                "--bin-sizes",
                "2",
                "--bin-counts",
                "raw_probe",
                "--elements",
                "bins",
                "--bin-geometry",
                "squares",
            ],
        )
        assert invoked.exit_code == 0, invoked.output
        restored = read_zarr(output)
        assert "format_version" not in json_object(restored.attrs, "spatialdata_io")
        table = restored.tables["square_002um_table"]
        assert isinstance(table.X, csr_array | csr_matrix)
        assert_array_equal(table.X.toarray(), PROBE_COUNTS)
        assert table.var_names.tolist() == list(PROBE_IDS)
        assert table.var["filtered_probes"].tolist() == [True, False, True]
        assert table.obs["filtered_barcodes"].tolist() == [False, True, True]
        assert table.obs["instance_id"].tolist() == restored.shapes["square_002um"].index.tolist()

    @pytest.mark.parametrize(
        ("options", "error", "message"),
        [
            (["--elements", "hires_image"], FileNotFoundError, "tissue_hires_image.png"),
            (["--cell-counts", "raw"], ValueError, "cell_counts requires cell_table or nucleus_table"),
        ],
    )
    def test_unavailable_product(
        self, tmp_path: Path, options: list[str], error: type[Exception], message: str
    ) -> None:
        bundle = write_bundle(tmp_path / "outs", sizes=(2,), segmented=False)
        output = tmp_path / "result.zarr"
        invoked = CliRunner().invoke(
            visium_hd_command,
            ["--input", str(bundle.root), "--output", str(output), *options],
        )
        assert invoked.exit_code == 1
        assert isinstance(invoked.exception, error)
        assert message in str(invoked.exception)
        assert not output.exists()
