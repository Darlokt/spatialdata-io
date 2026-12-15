"""Select the decoder from the caller's filename before any I/O."""

from __future__ import annotations

from pathlib import Path

import pytest

from spatialdata_io.readers._utils.image.raster import image_format


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("full.tif", "tiff"),
        ("full.TIFF", "tiff"),
        ("full.btf", "tiff"),
        ("full.ome.tif", "tiff"),
        ("full.png", "png"),
        ("full.JPG", "jpeg"),
        ("full.jpeg", "jpeg"),
    ],
)
def test_image_format(name: str, expected: str) -> None:
    assert image_format(Path("dir") / name) == expected
    assert image_format(name) == expected


@pytest.mark.parametrize("name", ["full.bmp", "full", "full.tif.gz"])
def test_rejects_unsupported_suffixes(name: str) -> None:
    with pytest.raises(ValueError, match=r"Unsupported image suffix .* for image_file") as error:
        image_format(name, parameter="image_file")
    assert repr(Path(name).suffix) in str(error.value)
