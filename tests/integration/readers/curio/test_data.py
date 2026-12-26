"""Verify the Seeker bead map and expression deposited as GEO GSM9431067."""

from __future__ import annotations

from typing import TYPE_CHECKING

import anndata as ad
import numpy as np
import shapely
from scipy import sparse
from spatialdata import read_zarr
from spatialdata.models import get_table_keys

from spatialdata_io import curio
from tests._assertions import json_object, numeric_array

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def test_choroid_plexus(require_test_dataset: Callable[[str], Path], tmp_path: Path) -> None:
    root = require_test_dataset("curio_choroid_plexus")
    source = ad.read_h5ad(root / "GSM9431067_YA.6_ChP_Curio_anndata.h5ad")
    assert isinstance(source.X, sparse.csr_array | sparse.csr_matrix)
    counts = sparse.csr_array(source.X)
    assert counts.shape == (8173, 18343)
    assert counts.nnz == 99122
    xy = numeric_array(source.obsm["X_spatial"])

    result = curio(root)
    assert isinstance(result.tables["table"].X, sparse.csr_array)
    store = tmp_path / "seeker.zarr"
    result.write(store)

    for data in (result, read_zarr(store)):
        assert json_object(data.attrs, "spatialdata_io", "dataset") == {"sample_id": "GSM9431067_YA.6_ChP_Curio"}
        table = data.tables["table"]
        circles = data.shapes["spot_circles"]
        assert get_table_keys(table) == ("spot_circles", "region", "bead_id")
        assert table.obs_names.equals(source.obs_names)
        assert table.var_names.equals(source.var_names)
        np.testing.assert_array_equal(table.obs["bead_id"], circles.index)
        np.testing.assert_array_equal(circles.index, source.obs_names)
        assert isinstance(table.X, sparse.csr_array | sparse.csr_matrix)
        assert (sparse.csr_array(table.X) - counts).count_nonzero() == 0
        np.testing.assert_array_equal(shapely.get_coordinates(circles.geometry), xy)
        np.testing.assert_array_equal(table.obsm["spatial_pixels"], xy)
        physical = numeric_array(table.obsm["spatial"])
        np.testing.assert_allclose(physical, xy.astype(np.float64) * 0.647)
