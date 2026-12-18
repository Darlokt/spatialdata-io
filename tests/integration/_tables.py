"""Check linked reader tables through both AnnData and SpatialData storage."""

from __future__ import annotations

from typing import TYPE_CHECKING

import anndata as ad
from anndata.tests.helpers import assert_equal
from spatialdata import read_zarr

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata import SpatialData


def assert_table_roundtrip(result: SpatialData, directory: Path) -> None:
    """Compare every table, including CSR buffers, annotations and linkage, on small fixtures."""
    # The default sparse matrix read can downcast CSR indices on tiny inputs.
    # Reopen as arrays so exact comparisons include the stored index widths.
    with ad.settings.override(use_sparse_array_on_read=True):
        for name, table in result.tables.items():
            path = directory / f"{name}.h5ad"
            table.write_h5ad(path, convert_strings_to_categoricals=False)
            assert_equal(ad.read_h5ad(path), table, exact=True)

        store = directory / "result.zarr"
        result.write(store)
        restored = read_zarr(store)
        for name, table in result.tables.items():
            assert_equal(restored.tables[name], table, exact=True)
