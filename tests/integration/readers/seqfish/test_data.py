"""Verify seqFISH composition, scientific corrections and lazy ownership."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from anndata.tests.helpers import assert_equal
from numpy.testing import assert_array_equal
from scipy import sparse
from shapely.geometry import Polygon
from spatialdata import read_zarr
from spatialdata.models import get_table_keys
from spatialdata.transformations import get_transformation
from xarray import DataArray

import spatialdata_io.readers.seqfish._rasters as raster_module
from spatialdata_io.readers._utils.image.tiff import read as tiff_dask
from spatialdata_io.readers.seqfish import seqfish
from spatialdata_io.readers.seqfish._layout import DEFAULT_ELEMENTS
from tests._fixtures.positions import assert_position_roundtrip

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pytest_mock import MockerFixture


class TestManagedSample:
    def test_managed_segmentation_reproduces_cell_by_gene_counts(
        self, require_test_dataset: Callable[[str], Path]
    ) -> None:
        result = seqfish(require_test_dataset("seqfish"), scale_factors=(), chunks=(1, 256, 256))
        labels = result.labels["cell_labels_Roi1"]
        assert isinstance(labels, DataArray)
        transform = get_transformation(labels, to_coordinate_system="global")
        assert not isinstance(transform, dict)
        matrix = transform.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))
        points = result.points["transcripts_Roi1"].compute()
        assert "cell" not in points
        assert len(points) == 9051
        # Map every source molecule to its intrinsic raster location and sample
        # the containing pixel of the bounded, 1000-by-1000 vendor crop.
        xy_um = np.column_stack((points["x"], points["y"], np.ones(len(points))))
        x, y = np.floor(np.linalg.solve(matrix, xy_um.T)[:2]).astype(np.intp)
        assert labels.shape == (1000, 1000)
        assert ((x >= 0) & (x < 1000) & (y >= 0) & (y < 1000)).all()
        np.testing.assert_allclose(matrix, [[0.107161, 0, -0.107161 / 2], [0, 0.107161, -0.107161 / 2], [0, 0, 1]])
        mask = labels.data.compute()
        cell_ids = mask[y, x]
        vertices = 0
        for identifier, polygon in result.shapes["cell_boundaries_Roi1"].geometry.items():
            assert isinstance(polygon, Polygon)
            xy = np.asarray(polygon.exterior.coords)[:-1]
            np.testing.assert_array_equal(xy, xy.astype(np.intp))
            assert (mask[xy[:, 1].astype(np.intp), xy[:, 0].astype(np.intp)] == identifier).all()
            vertices += len(xy)
        assert vertices == 1147

        table = result.tables["table_Roi1"]
        assert isinstance(table.X, sparse.csr_array)
        assert table.shape == (62, 12)
        # This crop agrees with mask centroids rounded to pixel indices
        # and physical measurements printed to six significant digits.
        ids = table.obs["instance_id"].to_numpy()
        labels_present, sizes = np.unique(mask, return_counts=True)
        assert_array_equal(labels_present, [0, *ids])
        spacing = 0.107161
        np.testing.assert_allclose(table.obs["area"], sizes[1:] * spacing**2, rtol=5e-6)
        rows_y, cols_x = np.nonzero(mask)
        owners = mask[rows_y, cols_x]
        centroids = np.column_stack([np.bincount(owners, weights=axis)[1:] / sizes[1:] for axis in (cols_x, rows_y)])
        xy = np.asarray(table.obsm["spatial"], dtype=np.float64)
        np.testing.assert_allclose(xy, np.rint(centroids) * spacing, rtol=5e-6)

        assigned = cell_ids != 0
        rows = pd.Index(table.obs["instance_id"]).get_indexer(cell_ids[assigned])
        columns = table.var_names.get_indexer(points.loc[assigned, "name"])
        assert (rows >= 0).all()
        assert (columns >= 0).all()
        assert assigned.sum() == 3588
        recounted = sparse.csr_array((np.ones(len(rows), dtype=np.int64), (rows, columns)), shape=table.shape)
        assert (recounted - table.X).nnz == 0

    def test_managed_output_roundtrip(self, tmp_path: Path, require_test_dataset: Callable[[str], Path]) -> None:
        result = seqfish(require_test_dataset("seqfish"), elements=(*DEFAULT_ELEMENTS, "cell_circles"))
        assert isinstance(result.tables["table_Roi1"].X, sparse.csr_array)
        output = tmp_path / "managed.zarr"
        result.write(output)
        restored = read_zarr(output)
        table = restored.tables["table_Roi1"]
        assert table.shape == (62, 12)
        assert_equal(
            table.uns["spatialdata_io_positions"],
            result.tables["table_Roi1"].uns["spatialdata_io_positions"],
            exact=True,
        )
        assert_position_roundtrip(result.tables["table_Roi1"], tmp_path / "positions")
        assert isinstance(table.X, sparse.csr_array | sparse.csr_matrix)
        assert table.var_names.tolist() == [
            "Arg1",
            "Arg2",
            "Tgfb1",
            "Ifngr1",
            "Rac1",
            "Stat6",
            "Ifngr2",
            "Col1a2",
            "P2ry12",
            "Tgfb2",
            "Ssh1",
            "Tmem119",
        ]
        assert get_table_keys(table) == ("cell_labels_Roi1", "region", "instance_id")
        assert_array_equal(table.X.data, result.tables["table_Roi1"].X.data)
        assert_array_equal(table.obsm["spatial"], result.tables["table_Roi1"].obsm["spatial"])
        assert len(restored.points["transcripts_Roi1"].compute()) == 9051
        assert (
            restored.shapes["cell_boundaries_Roi1"].index.tolist()
            == result.shapes["cell_boundaries_Roi1"].index.tolist()
        )

    def test_calibrated_mask_crop(self, require_test_dataset: Callable[[str], Path], mocker: MockerFixture) -> None:
        graph = mocker.spy(raster_module, "read_tiff")
        pixels = mocker.spy(tiff_dask, "_read_tiff_selection")
        result = seqfish(
            require_test_dataset("seqfish"), elements=("cell_labels",), scale_factors=(), chunks=(1, 256, 256)
        )
        graph.assert_called_once()
        pixels.assert_not_called()
        mask = result.labels["cell_labels_Roi1"]
        assert isinstance(mask, DataArray)
        crop = mask.data[300:316, 325:341].compute(scheduler="synchronous")
        assert crop.shape == (16, 16)
        decoded = sum(
            (rows.stop - rows.start) * (cols.stop - cols.start)
            for call in pixels.call_args_list
            for rows, cols in [call.args[1]]
        )
        assert 0 < decoded < 1000 * 1000
