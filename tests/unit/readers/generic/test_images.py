"""Unit tests for generic image loading and model construction."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import tifffile

from spatialdata_io.readers._utils.errors import ReaderErrorContext
from spatialdata_io.readers.generic import image

if TYPE_CHECKING:
    from pathlib import Path


class TestImage:
    """Validate axes, dispatch, chunks, and lazy model construction."""

    def test_rejects_missing_and_directory_sources(self, tmp_path: Path) -> None:
        directory = tmp_path / "image.png"
        directory.mkdir()

        with pytest.raises(FileNotFoundError, match=r"reader 'generic', artifact 'image'") as missing:
            image(tmp_path / "missing.tif", data_axes="yx", coordinate_system="global")
        with pytest.raises(IsADirectoryError, match="expected an existing regular file; found a directory"):
            image(directory, data_axes="yx", coordinate_system="global")

        assert missing.value.filename == str(tmp_path / "missing.tif")

    @pytest.mark.parametrize(("suffix", "tiff_series", "tiff_level"), [("png", None, 1), ("jpeg", 0, 0)])
    def test_rejects_tiff_selection_for_encoded_images(
        self, suffix: str, tiff_series: int | None, tiff_level: int
    ) -> None:
        with pytest.raises(ValueError, match="only select TIFF"):
            image(
                f"image.{suffix}",
                data_axes="yx",
                coordinate_system="global",
                tiff_series=tiff_series,
                tiff_level=tiff_level,
            )

    @pytest.mark.parametrize(
        "axes",
        ["", "x", "cy", "tcyx", "cyyx", "yxx", "syx", "channel,y,x"],
    )
    def test_rejects_unsupported_or_malformed_axes(self, axes: str) -> None:
        message = f"data_axes must be a permutation of 'yx', 'cyx', 'zyx', or 'czyx'; found {axes!r}."
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            image("image.tif", data_axes=axes, coordinate_system="global")

    @pytest.mark.parametrize(
        ("axes", "found"),
        [(3, "int"), (("c", "y", "x"), "tuple"), (["y", "x"], "list"), (b"yx", "bytes")],
    )
    def test_rejects_nonstring_axes(self, axes: object, found: str) -> None:
        with pytest.raises(TypeError, match=f"^data_axes must be a string such as 'cyx'; found {found}.$"):
            image("image.tif", data_axes=cast("str", axes), coordinate_system="global")

    def test_axes_of_another_rank_are_a_caller_error_with_context(self, tmp_path: Path) -> None:
        path = tmp_path / "image.tif"
        tifffile.imwrite(path, np.zeros((2, 4, 5), dtype=np.uint8), photometric="minisblack", metadata={"axes": "CYX"})

        # Every supported axis set is a subset of its canonical target, so only the rank can disagree.
        with pytest.raises(ValueError, match="source_axes rank 2 does not match array rank 3") as caught:
            image(path, data_axes="yx", coordinate_system="global")

        assert type(caught.value) is ValueError
        assert caught.value.__notes__ == [
            f"While handling {ReaderErrorContext('generic', 'image').describe(path=path)}."
        ]

    @pytest.mark.parametrize(
        ("tiff_series", "tiff_level", "error", "match"),
        [
            (-1, 0, ValueError, r"tiff_series must be nonnegative; found -1\."),
            (0, -1, ValueError, r"tiff_level must be nonnegative; found -1\."),
            (True, 0, TypeError, "tiff_series must be an integer or None; found bool"),
            ("0", 0, TypeError, "tiff_series must be an integer or None; found str"),
            (0, 1.0, TypeError, "tiff_level must be an integer; found float"),
        ],
    )
    def test_rejects_invalid_tiff_selection(
        self,
        tiff_series: int,
        tiff_level: int,
        error: type[Exception],
        match: str,
    ) -> None:
        with pytest.raises(error, match=match):
            image(
                "image.tif",
                data_axes="yx",
                coordinate_system="global",
                tiff_series=tiff_series,
                tiff_level=tiff_level,
            )

    def test_rank_and_ownership(self, tmp_path: Path) -> None:
        path = tmp_path / "z.tif"
        tifffile.imwrite(path, np.zeros((9, 12, 16), dtype=np.uint8), photometric="minisblack")
        factors = [2]
        pyramid = image(path, data_axes="zyx", coordinate_system="pixels", chunks=(1, 5, 7), scale_factors=factors)
        assert factors == [2]
        assert pyramid["scale0"]["image"].chunksizes == {"c": (1,), "z": (8, 1), "y": (5, 5, 2), "x": (7, 7, 2)}
        with pytest.raises(ValueError, match="volume"):
            image("missing.tif", data_axes="yx", coordinate_system="pixels", chunks=(1, 2, 3, 4))
        with pytest.raises(TypeError, match="chunks"):
            image(
                "missing.tif", data_axes="yx", coordinate_system="pixels", chunks=cast("int", {"x": 1, "y": 1, "c": 1})
            )
        with pytest.raises(ValueError, match="exceed"):
            image(path, data_axes="zyx", coordinate_system="pixels", scale_factors=(16,))

    def test_suffix(self) -> None:
        with pytest.raises(ValueError, match="Unsupported image suffix"):
            image("input.bmp", data_axes="yx", coordinate_system="pixels")
