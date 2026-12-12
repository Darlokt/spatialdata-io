"""Recount the complete first field of the NSCLC Lung5 Rep2 acquisition."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from spatialdata import read_zarr
from spatialdata.models import get_table_keys
from spatialdata.transformations import get_transformation
from xarray import DataArray

from spatialdata_io import cosmx

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from numpy.typing import NDArray


def _to_global_pixels(raster: DataArray) -> NDArray[np.float64]:
    mapping = get_transformation(raster, to_coordinate_system="global_pixels")
    assert not isinstance(mapping, dict)
    return np.asarray(mapping.to_affine_matrix(("x", "y"), ("x", "y")), dtype=np.float64)


@pytest.mark.slow
def test_lung5_field(require_test_dataset: Callable[[str], Path], tmp_path: Path) -> None:
    result = cosmx(require_test_dataset("cosmx_lung5_rep2_fov1"), scale_factors=())
    table = result.tables["table"]
    assert table.shape == (2304, 980)
    assert get_table_keys(table) == ("fov_1_cell_labels", "region", "cell_ID")
    assert isinstance(table.X, sparse.csr_array)

    events = result.points["transcripts"].compute()
    assert len(events) == 581747
    assert (events["fov"] == 1).all()
    assigned = events.loc[events["cell_ID"] != 0]
    assert len(assigned) == 510989
    rows = pd.Index(table.obs["cell_ID"]).get_indexer(assigned["cell_ID"])
    cols = table.var_names.get_indexer(assigned["target"])
    assert rows.min() >= 0
    assert cols.min() >= 0
    counts = sparse.csr_array((np.ones(len(rows), dtype=np.int64), (rows, cols)), shape=table.shape)
    assert (counts - table.X).count_nonzero() == 0

    labels = result.labels["fov_1_cell_labels"]
    image = result.images["fov_1_composite_image"]
    assert isinstance(labels, DataArray)
    assert isinstance(image, DataArray)
    mask = labels.to_numpy()
    transform = _to_global_pixels(labels)
    np.testing.assert_array_equal(transform, _to_global_pixels(image))
    xy = assigned[["x", "y"]].to_numpy(dtype=np.float64)
    centres = (xy - transform[:2, 2]) @ np.linalg.inv(transform[:2, :2]).T - 0.5
    local = np.column_stack((assigned["x_local"], mask.shape[0] - assigned["y_local"]))
    np.testing.assert_allclose(centres, local, rtol=0, atol=1e-8)
    # This field assigns exact half-index ties to the even pixel.
    x, y = np.rint(local).astype(np.int64).T
    assert 0 <= x.min() <= x.max() < mask.shape[1]
    assert 0 <= y.min() <= y.max() < mask.shape[0]
    np.testing.assert_array_equal(mask[y, x], assigned["cell_ID"])

    store = tmp_path / "field.zarr"
    result.write(store)
    restored = read_zarr(store)
    stored = restored.points["transcripts"].compute()
    np.testing.assert_array_equal(stored["cell_ID"], events["cell_ID"])
    np.testing.assert_array_equal(stored[["x", "y"]], events[["x", "y"]])
    np.testing.assert_array_equal(restored.labels["fov_1_cell_labels"].to_numpy(), mask)
    matrix = restored.tables["table"].X
    assert isinstance(matrix, sparse.csr_array | sparse.csr_matrix)
    assert (counts - sparse.csr_array(matrix)).count_nonzero() == 0
