"""Tests for Visium spot geometry and transformations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from spatialdata.transformations import BaseTransformation, get_transformation

from spatialdata_io.readers.visium._geometry import Grid, make_circles
from spatialdata_io.readers.visium._metadata import ScaleFactors

if TYPE_CHECKING:
    from geopandas import GeoDataFrame


def _matrix(element: GeoDataFrame, coordinate_system: str) -> np.ndarray:
    transformation = get_transformation(element, to_coordinate_system=coordinate_system)
    assert isinstance(transformation, BaseTransformation)
    return np.asarray(transformation.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")))


class TestMakeCircles:
    """Preserve barcode identity and construct radius rather than diameter."""

    def test_constructs_barcode_indexed_fullres_pixel_circles(self) -> None:
        index = pd.Index(["a", "b"], name="barcode")
        grid = Grid("sample", ScaleFactors(0.5, 0.25, 3, {}), None)
        circles = make_circles(index, np.array([[20.0, 10.0], [40.0, 30.0]]), grid)

        assert circles.index.tolist() == ["a", "b"]
        assert circles.index.name == "spot_id"
        assert index.name == "barcode"
        np.testing.assert_array_equal(circles.geometry.x, np.asarray([20.0, 40.0]))
        np.testing.assert_array_equal(circles.geometry.y, np.asarray([10.0, 30.0]))
        np.testing.assert_array_equal(circles["radius"], np.asarray([3.0, 3.0]))

        transformations = get_transformation(circles, get_all=True)
        assert isinstance(transformations, dict)
        assert set(transformations) == {
            "sample_pixels",
            "sample_hires_pixels",
            "sample_lowres_pixels",
        }
        np.testing.assert_array_equal(_matrix(circles, "sample_pixels"), np.eye(3))
        np.testing.assert_array_equal(_matrix(circles, "sample_hires_pixels"), np.diag([0.5, 0.5, 1.0]))
        np.testing.assert_array_equal(_matrix(circles, "sample_lowres_pixels"), np.diag([0.25, 0.25, 1.0]))
