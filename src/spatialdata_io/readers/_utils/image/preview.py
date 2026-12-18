"""Validate preview extents and compare independently rounded grids without reading pixels."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from spatialdata_io.readers._utils.errors import ReaderFormatError


@dataclass(frozen=True, slots=True)
class PreviewReference:
    """Reference width and height in pixels, with a scale only for a previously validated preview."""

    shape: tuple[int, int]
    name: str
    scale: float | None = None


def validate_preview_grid(
    shape: tuple[int, int],
    scale: float,
    *,
    reference: PreviewReference | None = None,
) -> None:
    """Check a preview's (width, height) and declared full-resolution-to-preview scale.

    Each preview can contribute one pixel of rounding or padding per axis.
    Convert the reference preview's allowance to the current grid. An original
    image contributes no rounding error. Registration always uses the declared
    factors, even at the inclusive rounding boundary.
    """
    if not 0 < scale < float("inf") or not isfinite(max(shape) / scale):
        message = (
            f"Expected a positive finite scale and finite preview extent in full-resolution pixels. "
            f"Found {shape} at scale {scale}."
        )
        raise ReaderFormatError(message)
    if reference is None:
        return

    ratio = scale if reference.scale is None else scale / reference.scale
    tolerance = 1 if reference.scale is None else 1 + ratio
    expected_width, expected_height = (size * ratio for size in reference.shape)
    width, height = shape
    if (
        not 0 < expected_width < float("inf")
        or not 0 < expected_height < float("inf")
        or abs(width - expected_width) > tolerance
        or abs(height - expected_height) > tolerance
    ):
        message = (
            f"Expected the {reference.name} grid scaled by {ratio:g} ({expected_width:g} by {expected_height:g} "
            f"before rounding or padding). Found {width} by {height} pixels."
        )
        raise ReaderFormatError(message)
