"""Reconcile native XY calibration and map post-run image pixels to micrometres.

When the manifest lacks pixel size, selected morphology metadata and
physical-to-mask gains can supply the native spacing. Compare the OME
declarations at decimal precision and mask gains at float32 precision.
Keep mask coefficients for label lookup near pixel edges.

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

import math
from fractions import Fraction
from typing import TYPE_CHECKING, Literal, TypedDict

import numpy as np
from spatialdata.transformations import Affine

from spatialdata_io.readers._utils.errors import ReaderFormatError, warn_user

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from numpy.typing import NDArray

    from spatialdata_io.readers._utils.errors import ReaderErrorContext


_XY_DIMENSIONS = 2


# The stored inverse pitch can round to either adjacent float32 value.
_GAIN_RTOL = 4 * float(np.finfo(np.float32).eps)
_OME_RTOL = 1e-9


def mask_spacing(
    matrix: NDArray[np.float64], *, pixel_size: float | None, context: ReaderErrorContext, path: Path
) -> tuple[float, float]:
    """Validate an Explorer 4x4 physical-to-mask map and keep its exact inverse XY gains."""
    gain = float(matrix[0, 0]) if pixel_size is None else 1 / pixel_size
    expected = np.diag([gain, gain, 1, 1])
    if (
        gain <= 0
        or matrix[1, 1] <= 0
        or not np.isfinite(matrix).all()
        or not np.allclose(matrix, expected, rtol=_GAIN_RTOL, atol=0)
    ):
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"masks/homogeneous_transform {matrix.tolist()}",
            expected="a positive physical-to-mask diagonal diag(1/pixel_size, 1/pixel_size, 1, 1)"
            + (f" matching pixel_size={pixel_size}" if pixel_size is not None else ""),
        )

    # A rounded manifest reciprocal can move an event across a label edge.
    spacing = (1 / float(matrix[0, 0]), 1 / float(matrix[1, 1]))
    if not np.isfinite(spacing).all():
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"mask spacing {spacing}",
            expected="finite inverse mask scales in micrometres",
        )
    return spacing


def ome_pitch(x: float | None, y: float | None, *, context: ReaderErrorContext, path: Path) -> float:
    """Require one complete native XY pitch for morphology when the manifest omits it."""
    if x is None or y is None or not math.isfinite(x) or x <= 0 or not math.isclose(x, y, rel_tol=_OME_RTOL):
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"OME XY spacing {(x, y)}",
            expected="complete isotropic OME morphology spacing in the absence of manifest pixel_size",
        )
    return x


class RecoveredPitch(TypedDict):
    """The finest selected morphology pitch in µm and its evidence."""

    pixel_size_um: float
    source: Literal["morphology_ome", "mask_transform"]


def recover_pitch(
    ome: Sequence[float], mask: tuple[float, float] | None, *, context: ReaderErrorContext, path: Path
) -> RecoveredPitch | None:
    """Reconcile selected native declarations only when the manifest pitch is absent."""
    if ome:
        value = ome[0]
        if any(not math.isclose(p, value, rel_tol=_OME_RTOL) for p in ome[1:]) or (
            mask is not None and any(not math.isclose(p, value, rel_tol=_GAIN_RTOL) for p in mask)
        ):
            raise ReaderFormatError(
                context=context,
                path=path,
                found=f"OME pitches {list(ome)} and mask spacing {mask}",
                expected="one common native XY pixel size",
            )

        result = RecoveredPitch(pixel_size_um=value, source="morphology_ome")
        origin = "the native morphology OME spacing"
    elif mask is not None:
        result = RecoveredPitch(pixel_size_um=mask[0], source="mask_transform")
        origin = "masks/homogeneous_transform"
    else:
        return None

    warn_user(
        f"{context.reader}: manifest pixel_size is absent. Using {result['pixel_size_um']:.10g} µm/pixel from {origin}."
    )
    return result


def invertible_xy(matrix: NDArray[np.float64]) -> bool:
    """Test whether the finite XY linear part has a nonzero determinant using exact arithmetic."""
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
    """Convert image pixels to morphology micrometres in XY order.

    Scale both the linear part and translation by the morphology pixel size.
    The first two rows of the supplied matrix are modified even if a singular
    or nonfinite result raises ``numpy.linalg.LinAlgError``.
    """
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        matrix[:2] *= pixel_size
    if not np.isfinite(matrix).all() or not invertible_xy(matrix):
        message = f"unrepresentable alignment at {pixel_size} µm/pixel"
        raise np.linalg.LinAlgError(message)
    return Affine(matrix, input_axes=("x", "y"), output_axes=("x", "y"))
