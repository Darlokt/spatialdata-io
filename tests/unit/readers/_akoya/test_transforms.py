"""Numerical contracts for measured image and mask registrations."""

from __future__ import annotations

import numpy as np
import pytest
from spatialdata.transformations import Affine

from spatialdata_io.readers._akoya._transforms import matching_pixel_sizes, matching_stage_positions, validate_xy_affine

pytestmark = [pytest.mark.akoya_qptiff, pytest.mark.codex]


def test_invalid_xy_registration() -> None:
    xy = ("x", "y")
    with pytest.raises(ValueError, match="exactly XY"):
        validate_xy_affine(Affine(np.eye(3), ("y", "x"), xy), option="registration")
    matrix = np.eye(3)
    matrix[2, 0] = 1e-14
    with pytest.raises(ValueError, match="finite float64"):
        validate_xy_affine(Affine(matrix, xy, xy), option="registration")
    with pytest.raises(ValueError, match="invertible"):
        validate_xy_affine(Affine(np.diag([1e-310, 1.0, 1.0]), xy, xy), option="registration")


def test_invertibility_of_xy_linear_part() -> None:
    xy = ("x", "y")
    # Proportional rows can still yield a finite numerical inverse.
    singular = Affine(np.array([[5, 7, 0], [45, 63, 0], [0, 0, 1]]), xy, xy)
    with pytest.raises(ValueError, match="invertible"):
        validate_xy_affine(singular, option="registration")

    # The determinant underflows in float64, but both axes have finite inverses.
    validate_xy_affine(Affine(np.diag([1e-200, 1e-180, 1]), xy, xy), option="registration")


def test_rational_rounding_tolerances() -> None:
    assert matching_stage_positions((0.0, 2.0), (0.001, 2.0))
    assert not matching_stage_positions((0.0, 2.0), (0.0011, 2.0))
    assert matching_pixel_sizes((0.5, 0.5), (0.5, 0.5000004))
    assert not matching_pixel_sizes((0.5, 0.5), (0.5, 0.5000006))
