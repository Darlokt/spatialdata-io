"""Check linked positions independently of SpatialData's container writer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import anndata as ad
from anndata.tests.helpers import assert_equal
from numpy.testing import assert_array_equal
from spatialdata.models import get_table_keys

if TYPE_CHECKING:
    from pathlib import Path


def assert_position_roundtrip(table: ad.AnnData, path: Path) -> None:
    """Preserve the coordinate declaration, embeddings and linked row order in both AnnData formats."""
    h5ad = path.with_suffix(".h5ad")
    zarr = path.with_suffix(".zarr")
    linkage = get_table_keys(table)
    instance = linkage[2]
    table.write_h5ad(h5ad)
    table.write_zarr(zarr)
    for loaded in (ad.read_h5ad(h5ad), ad.read_zarr(zarr)):
        assert_equal(loaded.uns["spatialdata_io_positions"], table.uns["spatialdata_io_positions"], exact=True)
        assert_equal(loaded.obsm, table.obsm, exact=True)
        assert get_table_keys(loaded) == linkage
        assert loaded.obs_names.equals(table.obs_names)
        assert_array_equal(loaded.obs[instance].to_numpy(), table.obs[instance].to_numpy(), strict=True)
