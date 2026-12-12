"""CODEX radius-one geometry, source IDs, and coordinate ownership."""

from __future__ import annotations

from typing import cast

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from spatialdata.transformations import BaseTransformation, Identity, get_transformation

from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.readers.codex._tables import _make_shapes, _set_positions


class TestMakeShapes:
    """Keep cell centers and integer IDs independent of observation names."""

    def test_geometry_and_input_ownership(self) -> None:
        coordinates = np.asarray([[20.0, 1.5], [2.5, 30.0]])
        identifiers = np.asarray([7, 2], dtype=np.uint64)

        result = _make_shapes(identifiers, coordinates, frame="table_pixels", transformation=Identity())

        assert result.index.tolist() == [7, 2]
        np.testing.assert_array_equal(result.geometry.x, [20, 2.5])
        np.testing.assert_array_equal(result.geometry.y, [1.5, 30])
        np.testing.assert_array_equal(result["radius"], [1, 1])
        np.testing.assert_array_equal(coordinates, [[20, 1.5], [2.5, 30]])
        pd.testing.assert_index_equal(result.index, pd.Index(identifiers, name="cell_id"))
        assert result.index.dtype == np.dtype(np.uint64)
        assert identifiers.tolist() == [7, 2]
        transform = cast("BaseTransformation", get_transformation(result, to_coordinate_system="table_pixels"))
        np.testing.assert_array_equal(transform.to_affine_matrix(("x", "y"), ("x", "y")), np.eye(3))


class TestSetPositions:
    """Physical finalization borrows native XY and preserves owned expression."""

    def test_expression_and_native_buffers_are_unchanged(self) -> None:
        table = ad.AnnData(X=np.eye(3))
        coordinates = np.arange(6, dtype=np.float64).reshape(3, 2)
        expression = table.X
        original = coordinates.copy()
        _set_positions(table, coordinates, pixel_size_um=0.5, calibration="Caller-declared source metric.")
        assert table.X is expression
        np.testing.assert_array_equal(coordinates, original)
        assert not np.shares_memory(table.obsm["spatial"], coordinates)

    @pytest.mark.parametrize(
        ("coordinate", "scale"),
        [(2.0, 1e308), (-2.0, 1e308)],
    )
    def test_invalid_conversion_precedes_mutation(self, coordinate: float, scale: float) -> None:
        """Reject overflow before replacing positions or their metadata."""
        table = ad.AnnData(X=np.eye(3))
        coordinates = np.full((3, 2), coordinate, dtype=np.float64)
        original = coordinates.copy()
        expression = table.X
        previous_positions = np.arange(6, dtype=np.float64).reshape(3, 2)
        previous_metadata = {"sentinel": "existing position metadata"}
        table.obsm["spatial"] = previous_positions
        table.uns[POSITIONS_KEY] = previous_metadata

        with np.errstate(over="ignore"), pytest.raises(ValueError, match="nonfinite physical"):
            _set_positions(table, coordinates, pixel_size_um=scale, calibration="Caller metric.")

        assert table.obsm["spatial"] is previous_positions
        assert table.uns[POSITIONS_KEY] is previous_metadata
        assert table.X is expression
        np.testing.assert_array_equal(coordinates, original)

    @pytest.mark.parametrize(
        ("coordinate", "scale", "expected"),
        [
            (0.0, 1e-300, 0.0),
            (-0.0, float.fromhex("0x0.0000000000001p-1022"), -0.0),
            (float.fromhex("0x1p-1022"), 0.5, float.fromhex("0x0.8p-1022")),
            (-float.fromhex("0x1p-1022"), 0.5, -float.fromhex("0x0.8p-1022")),
            (
                float.fromhex("0x0.0000000000001p-1022"),
                0.75,
                float.fromhex("0x0.0000000000001p-1022"),
            ),
            (
                -float.fromhex("0x0.0000000000001p-1022"),
                0.75,
                -float.fromhex("0x0.0000000000001p-1022"),
            ),
            (-3.0, 0.5, -1.5),
        ],
    )
    def test_zero_subnormal_and_negative_positions(self, coordinate: float, scale: float, expected: float) -> None:
        """Keep true zero, representable subnormals, and ordinary negative coordinates."""
        table = ad.AnnData(X=np.eye(3))
        coordinates = np.full((3, 2), coordinate, dtype=np.float64)
        original = coordinates.copy()

        with np.errstate(under="ignore"):
            _set_positions(table, coordinates, pixel_size_um=scale, calibration="Caller metric.")

        np.testing.assert_array_equal(table.obsm["spatial"], np.full((3, 2), expected))
        physical = table.obsm["spatial"]
        assert isinstance(physical, np.ndarray)
        np.testing.assert_array_equal(np.signbit(physical), np.signbit(np.full((3, 2), expected)))
        np.testing.assert_array_equal(coordinates, original)
        assert table.obsm["spatial"].dtype == np.dtype(np.float64)
