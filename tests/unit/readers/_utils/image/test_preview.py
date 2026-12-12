"""Verify the shared preview comparison in width, height order."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.image.preview import validate_preview_grid
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

if TYPE_CHECKING:
    from pathlib import Path


class TestValidatePreviewGrid:
    """Allow inclusive absolute error on each axis and preserve the failing artifact."""

    @pytest.mark.parametrize(
        ("shape", "scale", "reference", "tolerance"),
        [
            ((600, 540), 0.1, (6000, 5394), 1.0),
            ((6, 2), 0.5, (10, 6), 1.0),
            ((5, 1), 0.5, (7, 5), 1.5),
        ],
    )
    def test_rounding_and_padding(
        self, tmp_path: Path, shape: tuple[int, int], scale: float, reference: tuple[int, int], tolerance: float
    ) -> None:
        validate_preview_grid(
            shape,
            scale,
            reference,
            tolerance=tolerance,
            reference_name="source",
            context=ReaderErrorContext("visium", "preview"),
            path=ArtifactFile(tmp_path / "preview.png"),
        )

    @pytest.mark.parametrize(
        ("shape", "scale", "tolerance"),
        [
            ((5, 2), 0.5, 1.0),
            ((4, 5), 0.5, 1.5),
            ((4, 2), 1e308, 1.0),
            ((1, 1), 0.0, 1.0),
            ((4, 2), 0.5, float("inf")),
        ],
    )
    def test_incompatible_grid(self, tmp_path: Path, shape: tuple[int, int], scale: float, tolerance: float) -> None:
        path = ArtifactFile(tmp_path / "preview.png")
        context = ReaderErrorContext("visium_hd", "lowres image", "4.0.1")
        with pytest.raises(ReaderFormatError, match="hires image") as error:
            validate_preview_grid(
                shape, scale, (7, 5), tolerance=tolerance, reference_name="hires image", context=context, path=path
            )
        assert error.value.context == context
        assert error.value.path == path
        assert f"{shape[0]} by {shape[1]} pixels" in str(error.value)
