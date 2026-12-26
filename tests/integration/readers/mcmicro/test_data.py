"""Check the published nf-core/mcmicro 2.0.0 WSI against its native pixels."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import tifffile
from scipy import sparse
from spatialdata.models import get_table_keys

from spatialdata_io import mcmicro
from tests._assertions import json_object

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


@pytest.mark.data
def test_nfcore_wsi(require_test_dataset: Callable[[str], Path]) -> None:
    root = require_test_dataset("mcmicro_nfcore_wsi")
    result = mcmicro(root, elements=("registered_image", "table"), dataset_id="TEST1")
    assert set(result.images) == {"registered_image"}
    assert set(result.labels) == {"mccellpose_cell_labels"}
    table = result.tables["table"]
    assert table.shape == (2119, 4)
    assert isinstance(table.X, sparse.csr_array)
    assert get_table_keys(table) == ("mccellpose_cell_labels", "region", "CellID")
    names = ["DNA 1", "Na/K ATPase", "CD3", "CD45RO"]
    assert table.var_names.tolist() == names
    metadata = json_object(result.attrs, "spatialdata_io")
    assert metadata["dataset"] == {"dataset_id": "TEST1", "source": {"pipeline": "nf_core"}}
    assert "format_version" not in metadata
    assert json_object(metadata, "elements", "registered_image")["channels"] == [
        {"name": name, "source_name": name, "marker": name, "source": {"cycle_number": "1", "channel_number": str(i)}}
        for i, name in enumerate(names, start=1)
    ]
    image = tifffile.imread(root / "registration/ashlar/TEST1.ome.tif")
    labels = tifffile.imread(root / "segmentation/mccellpose/TEST1_mask.ome.tif")
    np.testing.assert_array_equal(result.images["registered_image"].c, names)
    np.testing.assert_array_equal(result.images["registered_image"], image)
    np.testing.assert_array_equal(result.labels["mccellpose_cell_labels"], labels)
    ids = table.obs["CellID"].to_numpy()
    np.testing.assert_array_equal(np.unique(labels)[1:], np.sort(ids))
    flat = labels.ravel()
    areas = np.bincount(flat)[ids]
    np.testing.assert_array_equal(table.obs["Area"], areas)
    y, x = np.indices(labels.shape)
    means = np.column_stack([np.bincount(flat, weights=plane.ravel())[ids] / areas for plane in (*image, x, y)])
    np.testing.assert_allclose(table.X.toarray(), means[:, :4], rtol=0, atol=1e-10)
    np.testing.assert_allclose(np.asarray(table.obsm["spatial_pixels"]), means[:, 4:])
    np.testing.assert_allclose(np.asarray(table.obsm["spatial"]), (means[:, 4:] + 0.5) * 0.65)
