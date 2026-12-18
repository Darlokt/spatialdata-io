"""Public Visium product dependencies must fail before dataset discovery."""

from __future__ import annotations

import pytest

from spatialdata_io.readers.visium import visium


class TestVisium:
    """Selections are exact, with independent image and spot inputs."""

    @pytest.mark.parametrize(
        ("options", "error", "field"),
        [
            ({"elements": "spots"}, TypeError, "elements"),
            ({"elements": []}, ValueError, "elements"),
            ({"elements": ["spots", "spots"]}, ValueError, "elements"),
            ({"elements": ["table"]}, ValueError, "table"),
            ({"elements": ["fullres_image"]}, ValueError, "fullres_image_file"),
            ({"fullres_image_file": "slide.bmp"}, ValueError, "fullres_image_file"),
            ({"fullres_image_file": "slide.png", "tiff_series": 0}, ValueError, "TIFF-family"),
            ({"fullres_image_file": "slide.jpg", "data_axes": "YX"}, ValueError, "TIFF-family"),
            ({"scale_factors": (2,)}, ValueError, "scale_factors require fullres_image_file"),
            ({"data_axes": "YY", "tiff_series": -1}, ValueError, "data_axes must contain"),
            ({"elements": ["spots"], "fullres_image_file": "a.tif"}, ValueError, "fullres_image"),
            ({"elements": ["hires_image"], "counts_source": "matrix.h5"}, ValueError, "spots"),
            ({"elements": ["lowres_image"], "make_var_names_unique": False}, ValueError, "spots"),
            ({"dataset_id": "_"}, ValueError, "dataset_id"),
            ({"make_var_names_unique": 1}, TypeError, "make_var_names_unique"),
        ],
    )
    def test_invalid_request(self, options: dict[str, object], error: type[Exception], field: str) -> None:
        with pytest.raises(error, match=field):
            visium("missing", **options)  # pyrefly: ignore[bad-argument-type] - Deliberately invalid runtime options.
