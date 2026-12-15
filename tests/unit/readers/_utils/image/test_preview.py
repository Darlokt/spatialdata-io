"""Verify preview extents and independent rounding in width, height order."""

from __future__ import annotations

from pathlib import Path

import pytest

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.image.preview import PreviewReference, validate_preview_grid
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_CONTEXT = ReaderErrorContext("visium_hd", "lowres image", "4.0.1")
_PATH = ArtifactFile(Path("preview.png"))


class TestValidatePreviewGrid:
    def test_standalone_preview(self) -> None:
        validate_preview_grid((1, 1), 1e-308, context=_CONTEXT, path=_PATH)

    @pytest.mark.parametrize("scale", [0.0, -1.0, float("inf"), float("nan"), 1e-308])
    def test_invalid_standalone_extent(self, scale: float) -> None:
        with pytest.raises(ReaderFormatError, match="finite preview extent") as error:
            validate_preview_grid((1, 2), scale, context=_CONTEXT, path=_PATH)
        assert error.value.context == _CONTEXT
        assert error.value.path == _PATH

    @pytest.mark.parametrize(
        ("shape", "scale", "reference"),
        [
            ((600, 540), 0.1, PreviewReference((6000, 5394), "original")),
            ((6, 2), 0.5, PreviewReference((10, 6), "original")),
            ((5, 1), 0.25, PreviewReference((7, 5), "hires image", 0.5)),
            ((5, 1), 0.5, PreviewReference((7, 5), "hires image", 1.0)),
        ],
    )
    def test_inclusive_rounding_and_padding(
        self, shape: tuple[int, int], scale: float, reference: PreviewReference
    ) -> None:
        validate_preview_grid(shape, scale, reference=reference, context=_CONTEXT, path=_PATH)

    @pytest.mark.parametrize(
        ("shape", "scale", "reference"),
        [
            ((5, 2), 0.5, PreviewReference((7, 5), "original")),
            ((4, 5), 0.25, PreviewReference((7, 5), "hires image", 0.5)),
            ((4, 2), 1e308, PreviewReference((7, 5), "original")),
            ((1, 1), 1e308, PreviewReference((1, 1), "hires image", 1e-308)),
            ((1, 1), 1e-308, PreviewReference((1, 1), "hires image", 1e308)),
        ],
    )
    def test_incompatible_grid(self, shape: tuple[int, int], scale: float, reference: PreviewReference) -> None:
        with pytest.raises(ReaderFormatError, match=reference.name) as error:
            validate_preview_grid(shape, scale, reference=reference, context=_CONTEXT, path=_PATH)
        assert error.value.context == _CONTEXT
        assert error.value.path == _PATH
        assert f"{shape[0]} by {shape[1]} pixels" in str(error.value)
