"""Check the real all-products conversion against an independently selected Python read."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from click.testing import CliRunner
from scipy import sparse
from spatialdata import read_zarr
from spatialdata.models import get_table_keys

from spatialdata_io._cli import cli

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata import SpatialData


def check_all_products(command: str, root: Path, output: Path, expected: SpatialData) -> None:
    """Compare keys, frames, expression, identities and links after persistence."""
    result = CliRunner().invoke(cli, [command, "-i", str(root), "-o", str(output), "--elements", "all"])
    assert result.exit_code == 0, (result.output, result.exception)

    actual = read_zarr(output)
    assert set(actual.coordinate_systems) == set(expected.coordinate_systems)
    assert actual.images.keys() == expected.images.keys()
    assert actual.labels.keys() == expected.labels.keys()
    assert actual.points.keys() == expected.points.keys()
    assert actual.shapes.keys() == expected.shapes.keys()
    assert actual.tables.keys() == expected.tables.keys()

    for key, source in expected.tables.items():
        table = actual.tables[key]
        assert table.obs_names.equals(source.obs_names)
        assert table.var_names.equals(source.var_names)

        if isinstance(source.X, sparse.csr_array):
            assert isinstance(table.X, sparse.csr_array | sparse.csr_matrix)
            np.testing.assert_array_equal(source.X.data, table.X.data)
            np.testing.assert_array_equal(source.X.indices, table.X.indices)
            np.testing.assert_array_equal(source.X.indptr, table.X.indptr)

        if "spatialdata_attrs" in source.uns:
            region, column, instance = get_table_keys(source)
            target, restored_column, restored_instance = get_table_keys(table)
            np.testing.assert_array_equal(target, region)
            assert (restored_column, restored_instance) == (column, instance)
            np.testing.assert_array_equal(table.obs[column], source.obs[column])
            np.testing.assert_array_equal(table.obs[instance], source.obs[instance])
