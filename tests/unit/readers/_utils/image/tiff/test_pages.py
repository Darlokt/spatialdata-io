"""Tests for physical page tag and ImageJ label interpretation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import tifffile

from spatialdata_io.readers._utils.errors import RasterFormatError
from spatialdata_io.readers._utils.image.tiff._pages import imagej_labels, integer_tag, rational_tag, sample_tag

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


class TestPageTags:
    """Reject malformed values of physically present numeric tags."""

    @pytest.mark.parametrize(
        ("parser", "code", "required"),
        [(rational_tag, 282, "rational"), (integer_tag, 296, "integer"), (sample_tag, 340, "numeric")],
    )
    def test_present_tag_with_wrong_representation(
        self,
        tmp_path: Path,
        parser: Callable[[tifffile.TiffPage, int], object],
        code: int,
        required: str,
    ) -> None:
        path = tmp_path / "tags.tif"
        tifffile.imwrite(path, np.zeros((3, 5), dtype=np.uint8), extratags=[(340, "B", 1, 1, False)])

        with tifffile.TiffFile(path) as tiff:
            page = tiff.pages.first
            page.tags[code].value = "wrong"
            with pytest.raises(RasterFormatError, match=required):
                parser(page, code)


class TestImagejLabels:
    """Interpret one label and reject unsupported values without reading pixels."""

    @pytest.mark.parametrize(("labels", "expected"), [("DNA", ("DNA",)), (None, None), (["DNA", 3], None)])
    def test_decoded_tag_values(
        self,
        tmp_path: Path,
        labels: str | list[str | int] | None,
        expected: tuple[str, ...] | None,
    ) -> None:
        path = tmp_path / "imagej.tif"
        tifffile.imwrite(path, np.zeros((3, 5), dtype=np.uint8), imagej=True, metadata={"Labels": ["DNA"]})

        with tifffile.TiffFile(path) as tiff:
            tiff.pages.first.tags[50839].value = {"Labels": labels}
            if isinstance(labels, list):
                with pytest.raises(RasterFormatError, match="must contain text entries"):
                    imagej_labels(tiff)
            else:
                assert imagej_labels(tiff) == expected
