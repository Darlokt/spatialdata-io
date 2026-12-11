"""Map post-run image pixels to morphology pixels and then to micrometres.

Coordinates are XY column vectors with the origin at the upper left, X
increasing to the right and Y down. The moving coordinates belong to the
post-run image. The fixed coordinates belong to the full-resolution DAPI
image. For a pixel registration ``M`` and morphology pitch ``p`` in micrometres
per pixel, the physical map is ``diag(p, p, 1) @ M``. The translation therefore
scales along with the linear part.

The `10x Explorer alignment algorithm
<https://www.10xgenomics.com/support/software/tenx-explorer/latest/tutorials/image-alignment#image-alignment-algorithm>`_
describes a least-squares similarity with a uniform scale and possible
reflection. Here an orthogonal Procrustes fit solves that objective in two
dimensions. The general affine option is a reader extension allowing shear
and independent axis scales. Neither fit promises to reproduce every version
of Explorer. A supplied matrix records the exported registration directly.

Fitting leaves the input arrays unchanged. Scaling consumes an owned matrix.
The exact invertibility check applies to finite coefficients and avoids
floating-point overflow or underflow in a determinant.
"""

from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING, Literal

import numpy as np
from spatialdata.transformations import Affine

if TYPE_CHECKING:
    from numpy.typing import NDArray


_XY_DIMENSIONS = 2


def invertible_xy(matrix: NDArray[np.float64]) -> bool:
    """Test the four finite XY coefficients exactly, including subnormal scales."""
    # An extreme scale can overflow or underflow a floating-point determinant
    # even when the two columns are identical.
    a, b, c, d = (Fraction(float(value)) for value in matrix[:2, :2].flat)
    return a * d != b * c


def fit_keypoints(
    fixed: NDArray[np.float64],
    moving: NDArray[np.float64],
    *,
    model: Literal["similarity", "affine"],
) -> NDArray[np.float64]:
    """Fit a least-squares similarity or general affine from image to morphology pixels.

    At least three finite, noncollinear pairs must constrain an invertible fit.
    Both models allow reflection.

    Parameters
    ----------
    fixed, moving
        Corresponding finite XY coordinates in morphology and image pixels,
        respectively. Both arrays have shape (n, 2) and remain unchanged.
    model
        Fit a uniform scale and orthogonal map, or an unrestricted linear map.
        Both include translation.

    Returns
    -------
    numpy.ndarray
        A 3 x 3 homogeneous transform acting on column vectors.

    Raises
    ------
    numpy.linalg.LinAlgError
        If the landmarks are degenerate or the fit is unrepresentable.
    """
    # Extreme finite coordinates can overflow intermediate float64 arithmetic.
    with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
        fixed_center, moving_center = fixed.mean(axis=0), moving.mean(axis=0)
        source = moving - moving_center
        target = fixed - fixed_center
        if not np.isfinite(source).all() or not np.isfinite(target).all():
            message = "keypoint fit overflow"
            raise np.linalg.LinAlgError(message)

        if model == "affine":
            coefficients, _, rank, _ = np.linalg.lstsq(source, target, rcond=None)
            if rank != _XY_DIMENSIONS:
                message = "degenerate source keypoints"
                raise np.linalg.LinAlgError(message)
            linear = coefficients.T
        else:
            cross = target.T @ source
            squared_radius = np.sum(source**2)
            if not np.isfinite(cross).all() or not np.isfinite(squared_radius):
                message = "keypoint fit overflow"
                raise np.linalg.LinAlgError(message)

            # Orthogonal Procrustes allows both rotations and reflections. The common
            # scale minimizes squared distances after applying that orthogonal map.
            left, singular, right = np.linalg.svd(cross)
            if singular[1] <= np.finfo(np.float64).eps * _XY_DIMENSIONS * singular[0]:
                message = "degenerate keypoint fit"
                raise np.linalg.LinAlgError(message)
            scale = singular.sum() / squared_radius
            linear = scale * (left @ right)
            if scale <= 0:
                message = "unrepresentable keypoint fit"
                raise np.linalg.LinAlgError(message)
        translation = fixed_center - linear @ moving_center
        if not np.isfinite(linear).all() or not np.isfinite(translation).all():
            message = "unrepresentable keypoint fit"
            raise np.linalg.LinAlgError(message)
        if model == "affine" and np.linalg.matrix_rank(linear) != _XY_DIMENSIONS:
            message = "singular affine fit from keypoints"
            raise np.linalg.LinAlgError(message)

    matrix = np.eye(3)
    matrix[:2, :2] = linear
    matrix[:2, 2] = translation
    return matrix


def physical_transform(matrix: NDArray[np.float64], *, pixel_size: float) -> Affine:
    """Scale an owned pixel registration in place and verify its physical XY map.

    Parameters
    ----------
    matrix
        Owned homogeneous transform from image pixels to morphology pixels.
        The first two rows are consumed even on failure.
    pixel_size
        Morphology pixel size in micrometres.

    Returns
    -------
    spatialdata.transformations.Affine
        Image pixels to morphology micrometres, in XY order.

    Raises
    ------
    numpy.linalg.LinAlgError
        If scaling produces nonfinite coefficients or a singular XY map.
    """
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        matrix[:2] *= pixel_size
    if not np.isfinite(matrix).all() or not invertible_xy(matrix):
        message = f"unrepresentable alignment at {pixel_size} µm/pixel"
        raise np.linalg.LinAlgError(message)
    return Affine(matrix, input_axes=("x", "y"), output_axes=("x", "y"))
