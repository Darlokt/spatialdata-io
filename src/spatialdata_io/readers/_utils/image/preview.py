"""Validate preview extents and compare independently rounded grids without reading pixels."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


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
    context: ReaderErrorContext,
    path: ArtifactFile,
) -> None:
    """Check a preview's (width, height) and declared full-resolution-to-preview scale.

    Each preview can contribute one pixel of rounding or padding per axis.
    Convert the reference preview's allowance to the current grid. An original
    image contributes no rounding error. Registration always uses the declared
    factors, even at the inclusive rounding boundary.
    """
    if not 0 < scale < float("inf") or not isfinite(max(shape) / scale):
        raise context.error(
            path,
            found=f"{shape} at scale {scale}",
            expected="a positive finite scale and finite preview extent in full-resolution pixels",
        )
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
        raise context.error(
            path,
            found=f"{width} by {height} pixels",
            expected=f"the {reference.name} grid scaled by {ratio:g} "
            f"({expected_width:g} by {expected_height:g} before rounding or padding)",
        )
