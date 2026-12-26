"""Place calibrated QPI grids and validate XY registrations.

TIFF stage coordinates locate the upper-left pixel edge in micrometres. For
example, the centre of column ``j`` lies at ``stage_x + (j + 0.5) * pixel_size_x``.
With calibration alone the transform supplies a scale about the local origin.
A single calibrated scan uses ``global``. Several scans share that frame only
when all have calibration, stage positions and the same known slide identifier.
Otherwise each region keeps its own physical or pixel frame. A single
uncalibrated scan uses ``image_pixels``.

Explicit mask-to-image and CODEX image-to-table registrations require
invertible XY affines with a finite float64 inverse and finite mapped
grid boundaries.

TIFF ResolutionUnit 3 uses centimetres for the corner and pixels per
centimetre for resolution. The reader rejects conflicting measured grids.
A 96 dpi declaration supplies no physical scale. Placement uses only the
inspected metadata and supplies the grid units to the mask reader.

References
----------
- `Akoya, Phenochart 2.2.0, Appendix B, QPTIFF specification
  <https://www.quanterix.com/wp-content/uploads/2026/01/Phenochart-User-Guide-for-version-2.2.0.pdf#page=53>`_
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Literal

import numpy as np
from spatialdata.transformations import Affine, Identity, Scale, Sequence, Translation

from spatialdata_io.readers._utils.errors import ReaderFormatError, warn_user

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence as PageSequence

    from numpy.typing import NDArray
    from spatialdata.transformations import BaseTransformation

    from spatialdata_io.readers._akoya._images import QpiScan
    from spatialdata_io.readers._utils.image.tiff.metadata import TiffPageMetadata

_XY = ("x", "y")


@dataclass(frozen=True, slots=True)
class Placement:
    """Full-resolution YX extent and XY mapping into one named coordinate system."""

    shape: tuple[int, int]
    frame: str
    unit: Literal["pixel", "micrometer"]
    transform: BaseTransformation


def has_finite_inverse(matrix: NDArray[np.floating]) -> bool:
    """Check the inverse used to map XY back into this image, including its translation."""
    # A numerical inverse can be finite even for exactly proportional rows.
    # Compare the products exactly, including at extreme axis scales.
    a, b, c, d = (Fraction(float(value)) for value in matrix[:2, :2].flat)
    if a * d == b * c:
        return False

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        try:
            inverse = np.linalg.inv(matrix)
        except np.linalg.LinAlgError:
            return False
    return bool(np.isfinite(inverse).all())


def validate_xy_affine(affine: Affine, *, option: str) -> None:
    """Require a finite, invertible XY registration with an exact affine bottom row."""
    if not isinstance(affine, Affine):
        msg = f"{option} must be an Affine."
        raise TypeError(msg)
    if affine.input_axes != _XY or affine.output_axes != _XY:
        msg = f"{option} must map exactly XY input axes to XY output axes."
        raise ValueError(msg)
    # The general transform conversion reconstructs its bottom row; inspect
    # the caller's original matrix so near-projective terms cannot disappear.
    matrix = affine.matrix
    if (
        matrix.shape != (3, 3)
        or matrix.dtype != np.dtype(np.float64)
        or not np.isfinite(matrix).all()
        or not np.array_equal(matrix[2], [0, 0, 1])
    ):
        msg = f"{option} must be a finite float64 3-by-3 affine matrix."
        raise ValueError(msg)
    if not has_finite_inverse(matrix):
        msg = f"{option} must be invertible."
        raise ValueError(msg)


def validate_grid_extent(matrix: NDArray[np.floating], shape: tuple[int, int], *, option: str) -> None:
    """Check that the affine maps the full YX raster into finite XY coordinates."""
    # Affine extrema occur at corners. The origin is the validated translation.
    height, width = shape
    corners = np.array([[width, 0], [0, height], [width, height]], dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        mapped = corners @ matrix[:2, :2].T + matrix[:2, 2]
    if not np.isfinite(mapped).all():
        message = f"{option} must produce a finite extent for raster shape YX {shape}."
        raise ValueError(message)


def scan_placements(
    scans: Mapping[str, QpiScan], *, reader: str, independent_frames: Mapping[str, str] | None = None
) -> dict[str, Placement]:
    """Resolve local or common-slide coordinates for selected primary scans.

    The caller can supply independent frame names to separate scans from
    other products. The grid determines the unit suffix.
    """
    slides = {scan.slide_id for scan in scans.values()}
    together = (
        len(scans) > 1
        and len(slides) == 1
        and None not in slides
        and all(scan.pixel_size_um is not None and scan.stage_position_um is not None for scan in scans.values())
    )
    result: dict[str, Placement] = {}
    for region, scan in scans.items():
        local = region if len(scans) > 1 else None
        if independent_frames:
            local = independent_frames[region]
        if scan.pixel_size_um is None:
            result[region] = Placement(scan.shape, f"{local or 'image'}_pixels", "pixel", Identity())
        else:
            scale = Scale(list(scan.pixel_size_um), axes=_XY)
            transform: BaseTransformation = (
                scale
                if scan.stage_position_um is None
                else Sequence([scale, Translation(list(scan.stage_position_um), axes=_XY)])
            )
            frame = "global" if local is None or together else f"{local}_um"
            result[region] = Placement(scan.shape, frame, "micrometer", transform)

    unscaled = [item.frame for item in result.values() if item.unit == "pixel"]
    if unscaled:
        warn_user(
            f"{reader}: missing measured QPTIFF spacing in pixels per centimetre. "
            f"Keeping {len(unscaled)} scan(s) in pixels, starting with {unscaled[0]}."
        )
    elif len(scans) > 1 and len(slides) == 1 and not together:
        warn_user(
            f"{reader}: incomplete slide identity or stage positions. Keeping scans in independent micrometre frames."
        )

    return result


_CENTIMETRE = 3  # TIFF ResolutionUnit
_UM_PER_CM = 10_000
_TIFF_POSITION_TOLERANCE_UM = 1e-3
_TIFF_RESOLUTION_RTOL = 1e-6


def matching_pixel_sizes(first: tuple[float, float], second: tuple[float, float]) -> bool:
    """Compare scales while allowing a TIFF rational encoding to round."""
    return all(math.isclose(a, b, rel_tol=_TIFF_RESOLUTION_RTOL) for a, b in zip(first, second, strict=True))


def matching_stage_positions(first: tuple[float, float], second: tuple[float, float]) -> bool:
    """Allow stage positions to differ by at most one nanometre per axis."""
    return all(
        math.isclose(a, b, rel_tol=0.0, abs_tol=_TIFF_POSITION_TOLERANCE_UM) for a, b in zip(first, second, strict=True)
    )


def _tiff_pixel_size(page: TiffPageMetadata) -> tuple[float, float] | None:
    """Convert calibrated TIFF resolutions to square-pixel XY spacing in micrometres."""
    # In QPI, the inch unit (typically 96 px/in) is an uncalibrated display default.
    if page.resolution_unit != _CENTIMETRE:
        return None
    x, y = page.x_resolution, page.y_resolution
    if x is None or y is None or min(*x, *y) <= 0:
        message = (
            f"Expected two positive pixels-per-centimetre TIFF rationals. "
            f"Found invalid XResolution/YResolution in IFD {page.index}."
        )
        raise ReaderFormatError(message)
    scales = (_UM_PER_CM * x[1] / x[0], _UM_PER_CM * y[1] / y[0])
    if not math.isclose(*scales, rel_tol=_TIFF_RESOLUTION_RTOL):
        message = (
            f"Expected matching X and Y pixel sizes for a square-pixel QPI raster. "
            f"Found different XResolution and YResolution in IFD {page.index}."
        )
        raise ReaderFormatError(message)
    return scales


def _tiff_stage_position(page: TiffPageMetadata) -> tuple[float, float] | None:
    """Read paired stage coordinates in micrometres when the TIFF declares centimetres."""
    if page.resolution_unit != _CENTIMETRE or (page.x_position is None and page.y_position is None):
        return None
    x, y = page.x_position, page.y_position
    if x is None or y is None or x[1] <= 0 or y[1] <= 0:
        message = (
            f"Expected XPosition and YPosition TIFF rationals with positive denominators. "
            f"Found invalid stage position in IFD {page.index}."
        )
        raise ReaderFormatError(message)
    return _UM_PER_CM * x[0] / x[1], _UM_PER_CM * y[0] / y[1]


def scan_grid(pages: PageSequence[TiffPageMetadata]) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
    """Return XY pixel sizes and stage positions in micrometres when known.

    A measured stack must use one resolution convention throughout.
    Stage positions may be absent on individual pages, but all declared
    positions must agree within the TIFF rounding tolerance.
    """
    sizes = [(page.index, size) for page in pages if (size := _tiff_pixel_size(page)) is not None]
    if sizes and len(sizes) != len(pages):
        message = (
            "Expected one calibration convention for all measured planes. "
            "Found mixed calibrated and display-only full-resolution IFDs."
        )
        raise ReaderFormatError(message)

    positions = [(page.index, position) for page in pages if (position := _tiff_stage_position(page)) is not None]

    for tag, measures, agree in (
        ("pixel sizes", sizes, matching_pixel_sizes),
        ("stage positions", positions, matching_stage_positions),
    ):
        if measures and any(not agree(value, measures[0][1]) for _, value in measures[1:]):
            message = (
                f"Expected a single registered grid for the full-resolution channels. "
                f"Found conflicting {tag} in full-resolution IFDs {measures}."
            )
            raise ReaderFormatError(message)

    return sizes[0][1] if sizes else None, positions[0][1] if positions else None
