"""Resample the Space Ranger CytAssist camera onto a regular physical grid.

The feature slice supplies a projective map from native grid centres to
camera pixels. Invert it over the complete image footprint and sample the
output at the area-equivalent pitch at its centre. Each tile reads the
clipped source window needed for bilinear interpolation. Samples outside
the original pixel centres use zero background. Pixel decoding remains
in the shared TIFF tasks.

References
----------
- `10x Genomics, Space Ranger spatial outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import dask.array as da
import numpy as np
import shapely
from dask import delayed
from scipy.ndimage import map_coordinates
from shapely.geometry import MultiPoint, Polygon, box

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.visium_hd._transforms import apply_projective, check_footprint

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers.visium_hd._transforms import SlideFrame

# Each spatial tile builds a clipped graph before any pixels are requested.
# This admits a 3200 by 3000 camera at 32-pixel chunks and bounds construction
# even when registration puts a projective horizon just outside the image.
MAX_WARP_TILES = 16_384

# Allow for the two length-three dot products in a composed map, homogeneous
# division, pitch calculation and the pixel-centre offsets in float64.
_ROUNDING = 16 * np.finfo(np.float64).eps


def _warp_grid(
    source_shape: tuple[int, int], source_to_global: NDArray[np.float64], *, context: ReaderErrorContext
) -> tuple[tuple[int, int], NDArray[np.float64], Polygon]:
    """Derive the axis-aligned output grid and its projected source footprint.

    Choose a square output pixel with the same area as a source pixel
    at the image centre. Return the YX extent, the output-pixel to global
    micrometre affine and the source footprint in output XY pixels. A
    projective horizon crossing the source makes this grid undefined.
    """
    height, width = source_shape
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float64)

    check_footprint(source_to_global, corners, context=context)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        footprint = apply_projective(source_to_global, corners, context=context)

        # The absolute Jacobian determinant gives area in µm² even for a reflected image.
        center = np.array([[width / 2, height / 2]], dtype=np.float64)
        denominator = float(center[0] @ source_to_global[2, :2] + source_to_global[2, 2])
        mapped = apply_projective(source_to_global, center, context=context)[0]
        jacobian = (source_to_global[:2, :2] - np.outer(mapped, source_to_global[2, :2])) / denominator
        step = float(np.sqrt(abs(np.linalg.det(jacobian))))

        origin = footprint.min(axis=0)
        output_footprint = (footprint - origin) / step
        extent = output_footprint.max(axis=0)

        # Subtracting a translated origin can lose precision at either end.
        # Propagate the absolute coordinate error into output pixel units.
        error = _ROUNDING * (np.abs(footprint).max(axis=0) + np.abs(origin)) / step
        nearest = np.rint(extent)
        dimensions = np.where((nearest >= 1) & (np.abs(extent - nearest) <= error), nearest, np.ceil(extent))

    if (
        not np.isfinite(step)
        or step <= 0
        or not np.isfinite(dimensions).all()
        or np.any(dimensions < 1)
        or np.any(dimensions >= 2**63)
    ):
        raise ReaderFormatError(
            context=context,
            found=f"output dimensions {dimensions.tolist()} at pitch {step}",
            expected="a finite positive output pitch and two positive output dimensions within int64",
        )

    matrix = np.array([[step, 0, origin[0]], [0, step, origin[1]], [0, 0, 1]], dtype=np.float64)
    polygon = Polygon(output_footprint)
    if not polygon.is_valid:
        raise ReaderFormatError(
            context=context,
            found="degenerate projected source rectangle",
            expected="a representable, nondegenerate output footprint",
        )
    return (int(dimensions[1]), int(dimensions[0])), matrix, polygon


def _source_window(
    footprint: Polygon,
    output_to_source: NDArray[np.float64],
    output_slice: tuple[int, int, int, int],
    source_shape: tuple[int, int],
    *,
    context: ReaderErrorContext,
) -> tuple[int, int, int, int] | None:
    """Bound bilinear sampling by clipping the output tile to the finite footprint."""
    y0, y1, x0, x1 = output_slice
    left, right, top, bottom = x0 + 0.5, x1 - 0.5, y0 + 0.5, y1 - 0.5
    centre_region = (
        MultiPoint(((left, top), (right, bottom))).convex_hull
        if left == right or top == bottom
        else box(left, top, right, bottom)
    )
    clipped = shapely.get_coordinates(footprint.intersection(centre_region))
    if not len(clipped):
        return None

    # The inverse denominator has one sign on the footprint. Coordinate extrema
    # therefore occur at the clipped vertices, even when a tile crosses the horizon.
    mapped = apply_projective(output_to_source, clipped, context=context) - 0.5
    height, width = source_shape
    left, top = np.clip(np.floor(mapped.min(axis=0)), 0, [width, height]).astype(np.int64)
    right, bottom = np.clip(np.ceil(mapped.max(axis=0)) + 1, 0, [width, height]).astype(np.int64)
    if right <= left or bottom <= top:
        return None
    return int(top), int(bottom), int(left), int(right)


def _warp_tile(
    source: NDArray[np.generic],
    output_to_source: NDArray[np.float64],
    output_slice: tuple[int, int, int, int],
    source_origin: tuple[int, int],
    source_shape: tuple[int, int],
) -> NDArray[np.generic]:
    """Sample one output tile bilinearly from its bounded source window.

    The source and output arrays use CYX order. Project pixel centres in
    XY and convert to window-relative YX before interpolation. Locations
    outside the source footprint receive zero in every channel.
    """
    y0, y1, x0, x1 = output_slice
    yy, xx = np.indices((y1 - y0, x1 - x0), dtype=np.float64)

    # SpatialData transforms operate on pixel corners; scipy indexes centres at integers.
    points = np.column_stack(((xx + x0 + 0.5).ravel(), (yy + y0 + 0.5).ravel()))
    denominator = points @ output_to_source[2, :2] + output_to_source[2, 2]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        coordinates = (points @ output_to_source[:2, :2].T + output_to_source[:2, 2]) / denominator[:, None]

    # An inverse horizon can cross the rectangular output outside the projected source.
    # Its undefined pixels sample background, just like other out-of-source positions.
    coordinates[~np.isfinite(coordinates)] = -1
    coordinates -= 0.5

    # Resolve roundoff only at the two outer pixel centres in each axis.
    # A tile boundary is internal to the image and must never extrapolate.
    limit = np.array([source_shape[1] - 1, source_shape[0] - 1])
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        magnitude = points @ np.abs(output_to_source[:2, :2]).T + np.abs(output_to_source[:2, 2])
        tolerance = _ROUNDING * (1 + magnitude / np.abs(denominator[:, None]))
    tolerance[~np.isfinite(tolerance)] = 0
    coordinates = np.where(np.abs(coordinates) <= tolerance, 0, coordinates)
    coordinates = np.where(np.abs(coordinates - limit) <= tolerance, limit, coordinates)

    coordinates -= np.array([source_origin[1], source_origin[0]], dtype=np.float64)
    scipy_coordinates = np.stack((coordinates[:, 1], coordinates[:, 0])).reshape(2, y1 - y0, x1 - x0)

    return np.stack(
        [
            map_coordinates(channel, scipy_coordinates, order=1, mode="constant", cval=0, prefilter=False)
            for channel in source
        ]
    )


def warp_cytassist(
    pixels: da.Array,
    frame: SlideFrame,
    spot_to_cytassist: NDArray[np.float64],
    options: RasterOptions,
    *,
    context: ReaderErrorContext,
) -> tuple[da.Array, NDArray[np.float64]]:
    """Return the lazy bilinear resampling and its pixel-to-global affine.

    Each output tile depends only on the source window covering its
    projected footprint. Half-pixel offsets convert between SpatialData
    pixel corners and SciPy array indices at pixel centres. Interpolation
    preserves the source dtype, including rounding for integer images.
    """
    spot_to_grid_um = np.array([[2, 0, 1], [0, 2, 1], [0, 0, 1]], dtype=np.float64)
    source_to_global = frame.grid_um_to_global @ spot_to_grid_um @ np.linalg.inv(spot_to_cytassist)
    source_shape = (int(pixels.shape[1]), int(pixels.shape[2]))
    shape, matrix, footprint = _warp_grid(source_shape, source_to_global, context=context)
    output_to_source = np.linalg.inv(source_to_global) @ matrix

    chunks = options.image_chunks()
    tile_count = ((shape[0] + chunks["y"] - 1) // chunks["y"]) * ((shape[1] + chunks["x"] - 1) // chunks["x"])
    if tile_count > MAX_WARP_TILES:
        raise ReaderFormatError(
            context=context,
            found=f"{tile_count} CytAssist tiles for {shape}",
            expected=f"at most {MAX_WARP_TILES} tiles. Check the registration or increase the spatial chunks",
        )

    rows: list[da.Array] = []
    for y0 in range(0, shape[0], chunks["y"]):
        columns: list[da.Array] = []
        y1 = min(y0 + chunks["y"], shape[0])
        for x0 in range(0, shape[1], chunks["x"]):
            x1 = min(x0 + chunks["x"], shape[1])

            output_slice = (y0, y1, x0, x1)
            window = _source_window(footprint, output_to_source, output_slice, source_shape, context=context)
            tile_shape = (pixels.shape[0], y1 - y0, x1 - x0)
            if window is None:
                tile = da.zeros(tile_shape, dtype=pixels.dtype, chunks=tile_shape)
            else:
                top, bottom, left, right = window
                roi = pixels[:, top:bottom, left:right]
                task = delayed(_warp_tile)(roi, output_to_source, output_slice, (top, left), source_shape)
                tile = da.from_delayed(task, shape=tile_shape, dtype=pixels.dtype)
            columns.append(tile)
        rows.append(da.concatenate(columns, axis=2))

    return da.concatenate(rows, axis=1), matrix
