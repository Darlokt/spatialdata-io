"""Numerical contracts of Explorer registrations on pairs of XY arrays."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest

from spatialdata_io.readers._explorer.transforms import (
    fit_keypoints,
    invertible_xy,
    mask_spacing,
    ome_pitch,
    physical_transform,
    recover_pitch,
)
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.atera, pytest.mark.xenium]


class TestPitch:
    def test_mask_only(self, tmp_path: Path) -> None:
        context = ReaderErrorContext("xenium", "calibration")
        gain = float(np.float32(1 / 0.2125))
        spacing = mask_spacing(np.diag([gain, gain, 1, 1]), pixel_size=None, context=context, path=tmp_path)
        assert spacing == (1 / gain, 1 / gain)

        with pytest.warns(UserWarning, match="mask.*homogeneous_transform"):
            assert recover_pitch([], spacing, context=context, path=tmp_path) == {
                "pixel_size_um": 1 / gain,
                "source": "mask_transform",
            }

        with pytest.warns(UserWarning, match="native morphology"):
            assert recover_pitch([0.2125], spacing, context=context, path=tmp_path) == {
                "pixel_size_um": 0.2125,
                "source": "morphology_ome",
            }

        assert recover_pitch([], None, context=context, path=tmp_path) is None

    def test_reject_ambiguous_evidence(self, tmp_path: Path) -> None:
        context = ReaderErrorContext("atera", "calibration")

        for gains in ((0, 0), (-1, -1), (4, 5)):
            with pytest.raises(ReaderFormatError, match="diagonal"):
                mask_spacing(np.diag([*gains, 1.0, 1.0]), pixel_size=None, context=context, path=tmp_path)

        for xy in ((None, 0.2), (0.2, None), (0.2, 0.3)):
            with pytest.raises(ReaderFormatError, match="isotropic"):
                ome_pitch(*xy, context=context, path=tmp_path)

        for ome in ([0.2, 0.3], [0.3]):
            with pytest.raises(ReaderFormatError, match="one common"):
                recover_pitch(ome, (0.2, 0.2), context=context, path=tmp_path)


class TestFitKeypoints:
    @pytest.mark.parametrize("model", ["similarity", "affine"])
    def test_reflection_and_translation(self, model: Literal["similarity", "affine"]) -> None:
        moving = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        fixed = np.array([[3.0, 1.0], [3.0, 3.0], [5.0, 1.0], [5.0, 3.0]])
        fixed.flags.writeable = moving.flags.writeable = False
        matrix = fit_keypoints(fixed, moving, model=model)
        np.testing.assert_allclose(matrix, [[0, 2, 3], [2, 0, 1], [0, 0, 1]], atol=1e-14)

    def test_shear_preserves_direction_of_registration(self) -> None:
        moving = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        fixed = np.array([[2.0, 4.0], [3.0, 4.0], [3.0, 5.0]])
        matrix = fit_keypoints(fixed, moving, model="affine")
        np.testing.assert_allclose(matrix, [[1, 1, 2], [0, 1, 4], [0, 0, 1]], atol=1e-14)

    @pytest.mark.parametrize("model", ["similarity", "affine"])
    def test_collinear_points(self, model: Literal["similarity", "affine"]) -> None:
        points = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
        with pytest.raises(np.linalg.LinAlgError, match="degenerate"):
            fit_keypoints(points, points, model=model)

    def test_unrepresentably_small_similarity_scale(self) -> None:
        points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        with pytest.raises(np.linalg.LinAlgError, match="unrepresentable"):
            fit_keypoints(points * 1e-200, points * 1e150, model="similarity")


class TestPhysicalTransform:
    def test_scales_translation_in_morphology_units(self) -> None:
        matrix = np.array([[0.0, -2.0, 4.0], [2.0, 0.0, -1.0], [0.0, 0.0, 1.0]])
        transform = physical_transform(matrix, pixel_size=0.25)
        np.testing.assert_array_equal(transform.matrix, [[0.0, -0.5, 1.0], [0.5, 0.0, -0.25], [0.0, 0.0, 1.0]])


class TestInvertibleXy:
    @pytest.mark.parametrize("scale", [1e-300, 1e300])
    def test_determinant_beyond_float_range(self, scale: float) -> None:
        matrix = np.diag([scale, scale, 1.0])
        assert invertible_xy(matrix)
        matrix[1] = matrix[0]
        assert not invertible_xy(matrix)
