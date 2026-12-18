"""Coordinate maps between the 2 µm barcode grid, image pixels and ``global`` micrometres.

Three coordinate spaces meet in a Visium HD output::

    spot (col, row)      2 µm barcode grid indices; spot (0, 0) is the first square
    image (x, y) px      full-resolution microscope pixels (``pxl_col/row_in_fullres``)
    global (x, y) µm     the returned physical frame

The slide is a manufactured continuous grid of 2 x 2 µm squares, so grid
micrometres are ``2 * (index + 0.5)`` at a square's centre. Space Ranger
registers the grid to the microscope image with one homography ``H``
(spot -> image pixels), declared by the feature slice or fitted from the 2 µm positions.
When only coarser bins are available, undo Space Ranger's constant
pixel offset to recover the native map from the finest selected grid.
The positions reader supplies landmarks and affine fit parameters from
bounded batches. These numerical operations use in-memory arrays and
leave the input matrices unchanged.

``global`` is grid micrometres, rigidly rotated (and, if the image is mirrored
relative to the slide, reflected) so that the tissue appears as in the
microscope image, with its origin at the fitted position of image pixel
``(0, 0)``. The rigid map preserves distances in micrometres and areas in
square micrometres. For vertices, invert ``H`` to recover spot indices,
convert to grid micrometres and apply the rigid map. Microscope rasters
use a least-squares affine approximation with a recorded residual.
All maps act on homogeneous ``(x, y, 1)`` columns in SpatialData's
pixel-corner convention.

References
----------
- `10x Genomics, Space Ranger spatial outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
- `10x Genomics, Space Ranger bin position calculation
  <https://github.com/10XGenomics/spaceranger/blob/0bc95c49e1c4db6247a97ed57998f7fe3719e2fa/lib/rust/spatial/src/stages/bin_count_matrix.rs#L99-L124>`_
- `10x Genomics, Space Ranger segmented outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/segmented-outputs>`_
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from spatialdata_io.readers._utils.errors import ReaderFormatError

if TYPE_CHECKING:
    from collections.abc import Generator

    from numpy.typing import NDArray

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

SPOT_PITCH_UM = 2
_PROJECTIVE_COEFFICIENTS = 8


@dataclass(frozen=True, slots=True)
class SlideFrame:
    """Owned slide registration; matrices map homogeneous x/y coordinates.

    The global origin is the fitted image affine's pixel-zero origin. The exact
    inverse homography can differ there by the measured projective residual.
    """

    spot_to_image: NDArray[np.float64]
    grid_um_to_global: NDArray[np.float64]
    image_pixels_to_global: NDArray[np.float64]
    max_residual_um: float
    rms_residual_um: float


@contextmanager
def registration_source(path: ArtifactFile) -> Generator[None]:
    """Name the source of a registration failure in a path-independent transform."""
    try:
        yield
    except ReaderFormatError as error:
        error.add_note(f"While registering {path}")
        raise


def check_footprint(
    matrix: NDArray[np.float64],
    corners: NDArray[np.float64],
    *,
    context: ReaderErrorContext,
) -> None:
    """Reject horizons between sampled sites, including the outer half-pitch.

    The homogeneous denominator is affine. Its extrema on a rectangle
    occur at corners, so either sign is valid if it holds at all four.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        values = corners @ matrix[2, :2] + matrix[2, 2]
    if not np.isfinite(values).all() or values.min() <= 0 <= values.max():
        raise context.error(
            found="projective horizon intersects the image or slide",
            expected="a finite continuous registration over the entire footprint",
        )


def apply_projective(
    matrix: NDArray[np.float64], xy: NDArray[np.float64], *, context: ReaderErrorContext
) -> NDArray[np.float64]:
    """Evaluate a validated homogeneous map on an N-by-2 coordinate array.

    ``context`` names the artifact whose coordinates are transformed.
    """
    denominator = xy @ matrix[2, :2] + matrix[2, 2]
    if np.any(denominator == 0) or not np.all(np.isfinite(denominator)):
        raise context.error(
            found="zero or nonfinite projective denominator",
            expected="finite coordinates away from the projective horizon",
        )

    with np.errstate(over="ignore", invalid="ignore"):
        result = (xy @ matrix[:2, :2].T + matrix[:2, 2]) / denominator[:, None]
    if not np.isfinite(result).all():
        raise context.error(found="nonfinite transformed coordinates", expected="finite projective coordinates")
    return result


def grid_to_global(frame: SlideFrame, xy: NDArray[np.float64]) -> NDArray[np.float64]:
    """Transform physical grid micrometres to image-oriented global micrometres."""
    return xy @ frame.grid_um_to_global[:2, :2].T + frame.grid_um_to_global[:2, 2]


def image_to_global(frame: SlideFrame, xy: NDArray[np.float64], *, context: ReaderErrorContext) -> NDArray[np.float64]:
    """Exactly reproject full-resolution image coordinates into global micrometres."""
    # Finite external vertices and centroids can still overflow during reprojection.
    with np.errstate(over="ignore", invalid="ignore"):
        spots = apply_projective(np.linalg.inv(frame.spot_to_image), xy, context=context)
        transformed = grid_to_global(frame, SPOT_PITCH_UM * (spots + 0.5))
    if not np.isfinite(transformed).all():
        raise context.error(
            found="nonfinite transformed coordinates", expected="finite global coordinates representable in float64"
        )
    return transformed


def bin_centers(
    frame: SlideFrame,
    rows: NDArray[np.uint32],
    cols: NDArray[np.uint32],
    pitch: float,
) -> NDArray[np.float64]:
    """Return exact nominal bin centres, preserving the source table order."""
    grid = np.stack((cols, rows), axis=1, dtype=np.float64)
    return grid_to_global(frame, pitch * (grid + 0.5))


def fit_homography(
    source: NDArray[np.float64], target: NDArray[np.float64], *, context: ReaderErrorContext
) -> NDArray[np.float64]:
    """Fit a normalized projective map from well-spread validated correspondences.

    Pair reference grid (column, row) sites with full-resolution image (x, y)
    pixels. Normalize both axes for the least-squares solve and return the
    read-only map in the original units. Reject degenerate samples and singular maps.
    """
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    source_scale, target_scale = source.std(axis=0), target.std(axis=0)
    if np.any(source_scale == 0) or np.any(target_scale == 0):
        raise context.error(
            found="degenerate coordinate extent", expected="a two-dimensional grid and invertible registration"
        )

    normalized_source = (source - source_mean) / source_scale
    normalized_target = (target - target_mean) / target_scale
    # Alternating rows encode the x and y equations with the final coefficient fixed to one.
    design = np.zeros((2 * len(source), 8), dtype=np.float64)
    homogeneous = np.column_stack((normalized_source, np.ones(len(source))))
    design[::2, :3] = homogeneous
    design[1::2, 3:6] = homogeneous
    design[::2, 6:] = -normalized_target[:, 0, None] * normalized_source
    design[1::2, 6:] = -normalized_target[:, 1, None] * normalized_source

    solution, _, rank, _ = np.linalg.lstsq(design, normalized_target.ravel(), rcond=None)
    if rank != _PROJECTIVE_COEFFICIENTS:
        raise context.error(found=f"projective fit rank {rank}", expected="eight independent projective coefficients")

    normalized_matrix = np.append(solution, 1).reshape(3, 3)
    source_normalizer = np.eye(3)
    source_normalizer[:2, :2] = np.diag(1 / source_scale)
    source_normalizer[:2, 2] = -source_mean / source_scale
    target_denormalizer = np.eye(3)
    target_denormalizer[:2, :2] = np.diag(target_scale)
    target_denormalizer[:2, 2] = target_mean
    if np.linalg.matrix_rank(normalized_matrix) != normalized_matrix.shape[0]:
        raise context.error(found="singular fitted homography", expected="an invertible two-dimensional registration")

    matrix = target_denormalizer @ normalized_matrix @ source_normalizer
    matrix = matrix / matrix[2, 2]
    matrix.flags.writeable = False
    return matrix


def native_map(coarse: NDArray[np.float64], factor: int, context: ReaderErrorContext) -> NDArray[np.float64]:
    """Recover the native homography from the producer's fixed coarse-bin offset.

    For C(u) = H(k u) + d, the offset d cancels in
    (C((k-1)/k, (k-1)/k) - C(0, 0)) / 2. Undo it before predicting
    positions at other resolutions. No native edge count is needed.
    """
    if factor == 1:
        return coarse
    t = (factor - 1) / factor
    corners = apply_projective(coarse, np.array([[0, 0], [t, t]]), context=context)

    translation = np.eye(3)
    translation[:2, 2] = (corners[0] - corners[1]) / 2

    native = translation @ coarse @ np.diag([1 / factor, 1 / factor, 1])
    native.flags.writeable = False
    return native


def orient_frame(
    linear: NDArray[np.float64], origin: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Orient the physical grid like the image, retaining any reflection and all slide distances.

    The fit maps image pixels to manufactured grid micrometres. Return
    the rigid grid-to-global map and the corresponding image-to-global
    affine. Both place the fitted image origin at zero.
    """
    left, _, right = np.linalg.svd(linear)
    # Keep reflections: changing the determinant would mirror the tissue relative to its image.
    orthogonal = left @ right

    rigid = np.eye(3)
    rigid[:2, :2] = orthogonal.T
    rigid[:2, 2] = -orthogonal.T @ origin

    affine = np.eye(3)
    affine[:2, :2] = orthogonal.T @ linear
    rigid.flags.writeable = affine.flags.writeable = False
    return rigid, affine
