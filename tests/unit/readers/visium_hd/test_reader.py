"""Validate product names and dependencies before opening a dataset."""

from __future__ import annotations

import pytest

from spatialdata_io import visium_hd


class TestVisiumHD:
    """Invalid options fail independently of the files in the input directory."""

    @pytest.mark.parametrize(
        ("options", "error", "field"),
        [
            ({"elements": "bins"}, TypeError, "elements"),
            ({"elements": ()}, ValueError, "elements"),
            ({"elements": ["bins", "bins"]}, ValueError, "elements"),
            ({"elements": ["cell_boundaries"]}, ValueError, "cell_boundaries"),
            ({"elements": ["fullres_image"]}, ValueError, "fullres_image_file"),
            ({"elements": ["bins"], "fullres_image_file": "a.tif"}, ValueError, "fullres_image"),
            ({"elements": ["cell_table"], "bin_sizes": [8]}, ValueError, "bin_sizes"),
            ({"elements": ["nucleus_boundaries"], "cell_counts": "raw"}, ValueError, "cell_counts"),
            ({"bin_sizes": []}, ValueError, "bin_sizes"),
            ({"bin_sizes": "8"}, ValueError, "bin_sizes"),
            ({"bin_sizes": 8}, TypeError, "bin_sizes"),
            ({"bin_sizes": [True]}, TypeError, "bin_sizes"),
            ({"bin_sizes": [3]}, ValueError, "bin_sizes"),
            ({"bin_sizes": [2, 2]}, ValueError, "bin_sizes"),
            ({"bin_counts": "raw_probe"}, ValueError, "bin_sizes"),
            ({"cell_counts": "all"}, ValueError, "cell_counts"),
            ({"bin_geometry": "source_points", "cell_counts": "raw"}, ValueError, "source_points"),
            ({"bin_geometry": "labels", "elements": ["cell_table"]}, ValueError, "require bins"),
            (
                {"bin_geometry": "source_points", "elements": ["bins", "cell_table"], "bin_sizes": [8]},
                ValueError,
                "source_points",
            ),
            (
                {
                    "bin_geometry": "source_points",
                    "elements": ["bins"],
                    "bin_sizes": [8],
                    "fullres_image_file": "a.tif",
                },
                ValueError,
                "source_points",
            ),
            ({"bin_geometry": None}, TypeError, "bin_geometry"),
            ({"make_var_names_unique": 1}, TypeError, "make_var_names_unique"),
            ({"fullres_image_file": True}, TypeError, "fullres_image_file"),
            ({"tiff_series": 0}, ValueError, "fullres_image_file"),
            ({"data_axes": "YY", "tiff_series": -1}, ValueError, "data_axes must contain"),
            ({"invalid_geometries": "repair"}, ValueError, "invalid_geometries"),
        ],
    )
    def test_invalid_request(self, options: dict[str, object], error: type[Exception], field: str) -> None:
        with pytest.raises(error, match=field):
            visium_hd("missing", **options)  # pyrefly: ignore[bad-argument-type] - Deliberately invalid runtime input.
