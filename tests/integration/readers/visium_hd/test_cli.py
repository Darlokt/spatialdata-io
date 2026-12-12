"""Actual CLI composition through reader validation and persisted SpatialData."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from click.testing import CliRunner
from numpy.testing import assert_array_equal
from scipy.sparse import csr_array, csr_matrix
from spatialdata import read_zarr
from spatialdata.models import get_table_keys
from xarray import DataArray

from spatialdata_io._cli.commands.visium_hd import visium_hd_command
from tests.integration.readers.visium_hd._fixtures import PROBE_COUNTS, PROBE_IDS, write_bundle, write_probe_counts

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


class TestVisiumHDCommand:
    """Exercise the real command, reader and Zarr writer together."""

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
        assert "spatialdata_io_format_version" not in restored.attrs
        table = restored.tables["square_002um_table"]
        assert isinstance(table.X, csr_array | csr_matrix)
        assert_array_equal(table.X.toarray(), PROBE_COUNTS)
        assert table.var_names.tolist() == list(PROBE_IDS)
        assert table.var["filtered_probes"].tolist() == [True, False, True]
        assert table.obs["filtered_barcodes"].tolist() == [False, True, True]
        assert table.obs["instance_id"].tolist() == restored.shapes["square_002um"].index.tolist()

    def test_missing_requested_image(self, tmp_path: Path) -> None:
        bundle = write_bundle(tmp_path / "outs", sizes=(2,), segmented=False)
        output = tmp_path / "result.zarr"
        invoked = CliRunner().invoke(
            visium_hd_command,
            ["--input", str(bundle.root), "--output", str(output), "--elements", "hires_image"],
        )
        assert invoked.exit_code == 1
        assert isinstance(invoked.exception, FileNotFoundError)
        assert "tissue_hires_image.png" in str(invoked.exception)
        assert not output.exists()
