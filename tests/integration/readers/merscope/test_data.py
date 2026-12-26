"""Verify the U2OS measurements, VPT segmentation planes and instrument mosaic."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely
import tifffile
from dask.callbacks import Callback
from scipy import sparse
from spatialdata.models import get_table_keys
from spatialdata.transformations import get_transformation
from xarray import DataArray

from spatialdata_io import merscope
from tests._assertions import numeric_array

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def test_vpt_u2os(require_test_dataset: Callable[[str], Path]) -> None:
    root = require_test_dataset("merscope_vpt_u2os")
    planes = tuple(range(7))
    tasks: list[object] = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        data = merscope(
            root,
            elements=("table", "cell_boundaries", "cell_boundary_slices", "mosaics"),
            boundary_z_layers=planes,
            scale_factors=(),
        )
    assert not tasks

    counts = pd.read_csv(root / "cell_by_gene.csv", dtype={"cell": "string"}).set_index("cell")
    meta = pd.read_csv(root / "cell_metadata.csv", dtype={"EntityID": "string"}).set_index("EntityID").loc[counts.index]
    table = data.tables["table"]
    assert table.shape == (997, 130)
    assert get_table_keys(table) == ("cell_boundaries", "cells_region", "EntityID")
    assert isinstance(table.X, sparse.csr_array)
    assert (table.X - sparse.csr_array(counts.to_numpy())).count_nonzero() == 0
    np.testing.assert_array_equal(table.var_names, counts.columns)
    np.testing.assert_array_equal(table.obs_names, counts.index)
    np.testing.assert_array_equal(table.obs["EntityID"], data.shapes["cell_boundaries"].index)
    centres = numeric_array(table.obsm["spatial"])
    np.testing.assert_allclose(centres, meta[["center_x", "center_y"]].to_numpy(), rtol=0, atol=1e-12)

    source = pq.read_table(root / "cell_boundaries.parquet", columns=["EntityID", "ZIndex", "Geometry"])
    geometry = shapely.from_wkb(source["Geometry"].to_numpy())
    occupied = ~shapely.is_empty(geometry)
    assert occupied.sum() == 6490
    z_indices = source["ZIndex"].to_numpy()
    owners = source["EntityID"].to_numpy().astype(str)
    for z in planes:
        rows = occupied & (z_indices == z)
        layer = data.shapes[f"cell_boundaries_z{z}"]
        np.testing.assert_array_equal(layer["EntityID"], owners[rows])
        assert shapely.equals_exact(layer.geometry, geometry[rows], tolerance=0).all()

    image = data.images["mosaic_z0"]
    assert isinstance(image, DataArray)
    assert image.shape == (1, 3960, 3953)
    matrix = np.loadtxt(root / "images/micron_to_mosaic_pixel_transform.csv")
    transform = get_transformation(image, to_coordinate_system="global")
    assert not isinstance(transform, dict)
    # Vizgen maps micrometres to pixels. The image transform must take those pixels back to each cell.
    pixels = matrix @ np.column_stack((centres, np.ones(len(centres)))).T
    recovered = transform.to_affine_matrix(("x", "y"), ("x", "y")) @ pixels
    np.testing.assert_allclose(recovered[:2].T, centres, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(image[0].to_numpy(), tifffile.imread(root / "images/mosaic_DAPI_z0.tif"), strict=True)
