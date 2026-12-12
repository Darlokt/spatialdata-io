"""Check the pixel dimensions of a scaled preview against a reference grid.

The calling reader selects the reference and supplies the expected scale
and rounding allowance. A preview may itself serve as the reference if
its rounding error is included in the allowance. Compare width and height
independently using metadata alone. The declared scale still determines
the spatial transform even when the stored dimensions have been rounded.
"""

from __future__ import annotations

from math import isfinite
from typing import TYPE_CHECKING

from spatialdata_io.readers._utils.errors import ReaderFormatError

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


def validate_preview_grid(  # noqa: PLR0913 - Grid dimensions, registration and artifact context.
    shape: tuple[int, int],
    scale: float,
    reference: tuple[int, int],
    *,
    tolerance: float,
    reference_name: str,
    context: ReaderErrorContext,
    path: ArtifactFile,
) -> None:
    """Compare (width, height) pairs with an inclusive tolerance in preview pixels.

    Multiply the reference dimensions by the reference-to-preview scale.
    A ratio of finite, positive factors can itself overflow or underflow.
    Report an unrepresentable result or a mismatch against the preview file.
    """
    expected_width, expected_height = (size * scale for size in reference)
    width, height = shape
    if (
        not isfinite(tolerance)
        or not 0 < expected_width < float("inf")
        or not 0 < expected_height < float("inf")
        or abs(width - expected_width) > tolerance
        or abs(height - expected_height) > tolerance
    ):
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"{width} by {height} pixels",
            expected=(
                f"the {reference_name} grid scaled by {scale:g} "
                f"({expected_width:g} by {expected_height:g} before rounding or padding)"
            ),
        )
