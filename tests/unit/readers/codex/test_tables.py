"""CODEX radius-one geometry, source IDs, and coordinate ownership."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
from spatialdata.transformations import get_transformation

from spatialdata_io.readers.codex._tables import _make_shapes, _set_positions
from spatialdata_io.readers.codex._transforms import Calibration
from tests._assertions import numeric_array


class TestMakeShapes:
    """Keep cell centers and integer IDs independent of observation names."""

    def test_geometry_and_input_ownership(self) -> None:
        coordinates = np.asarray([[20.0, 1.5], [2.5, 30.0]])
        identifiers = np.asarray([7, 2], dtype=np.uint64)

        result = _make_shapes(identifiers, coordinates, frame="table_pixels", calibration=None)

        assert result.index.tolist() == [7, 2]
        np.testing.assert_array_equal(result.geometry.x, [20, 2.5])
        np.testing.assert_array_equal(result.geometry.y, [1.5, 30])
        np.testing.assert_array_equal(result["radius"], [1, 1])
        np.testing.assert_array_equal(coordinates, [[20, 1.5], [2.5, 30]])
        pd.testing.assert_index_equal(result.index, pd.Index(identifiers, name="cell_id"))
        assert result.index.dtype == np.dtype(np.uint64)
        assert identifiers.tolist() == [7, 2]
        transform = get_transformation(result, to_coordinate_system="table_pixels")
        np.testing.assert_array_equal(transform.to_affine_matrix(("x", "y"), ("x", "y")), np.eye(3))


class TestSetPositions:
    """Physical finalization borrows native XY and preserves owned expression."""

    def test_physical_positions_own_a_float64_buffer(self) -> None:
        table = ad.AnnData(X=np.eye(2))
        coordinates = np.array([[-3.0, -0.0], [np.finfo(float).tiny, 4.0]])
        expected = np.array([[-1.5, -0.0], [float.fromhex("0x0.8p-1022"), 2.0]])

        _set_positions(table, coordinates, calibration=Calibration(0.5, "Caller metric.", None), frame="global")

        physical = numeric_array(table.obsm["spatial"])
        np.testing.assert_array_equal(physical, expected, strict=True)
        assert np.signbit(physical[0, 1])
        assert not np.shares_memory(physical, coordinates)
        np.testing.assert_array_equal(coordinates, expected * 2)
