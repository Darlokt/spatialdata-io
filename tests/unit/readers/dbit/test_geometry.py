"""Verify native cell bounds and representability at both grid extremes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import shapely
from spatialdata.transformations import Identity, Scale, get_transformation

from spatialdata_io.readers.dbit._geometry import make_grid
from spatialdata_io.readers.dbit._images import ImageGrid


def test_observed_squares_and_asymmetric_scale() -> None:
    squares, centres = make_grid(
        pd.Index(["x", "y"]),
        ([1, 2], [2, 1]),
        frame="grid",
        side=2,
        spot_inset=0.125,
        aligned_image=ImageGrid("pixels", 10, 8, None),
    )
    np.testing.assert_array_equal(centres, [[0.5, 1.5], [1.5, 0.5]])
    np.testing.assert_array_equal(squares.bounds, [[0.125, 1.125, 0.875, 1.875], [1.125, 0.125, 1.875, 0.875]])
    assert not shapely.is_ccw(squares.exterior).any()
    assert squares.contains(squares.centroid).all()
    assert get_transformation(squares, get_all=True) == {"grid": Identity(), "pixels": Scale([5, 4], axes=("x", "y"))}


@pytest.mark.parametrize("ordinal", [1, 50])
def test_rounding_cannot_put_the_centre_on_an_edge(ordinal: int) -> None:
    with pytest.raises(ValueError, match=r"spot_inset.*spot-1"):
        make_grid(
            pd.Index(["spot-1"]),
            ([ordinal], [ordinal]),
            frame="grid",
            side=50,
            spot_inset=float(np.nextafter(0.5, 0)),
            aligned_image=None,
        )
