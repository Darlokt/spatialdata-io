"""Validate requests before accessing the dataset."""

from __future__ import annotations

import pytest

from spatialdata_io import macsima


@pytest.mark.parametrize(
    ("options", "error", "field"),
    [
        ({"elements": "fullres_image"}, TypeError, "elements"),
        ({"elements": []}, ValueError, "elements"),
        ({"elements": ["fullres_image"] * 2}, ValueError, "elements"),
        ({"elements": ["image"]}, ValueError, "image"),
        ({"layout": 1}, TypeError, "layout"),
        ({"layout": "other"}, ValueError, "layout"),
        ({"regions": ["A"]}, ValueError, "regions"),
        ({"layout": "multiple_regions", "regions": ["../A"]}, ValueError, "regions"),
        ({"layout": "multiple_regions", "regions": [".A"]}, ValueError, "regions"),
        ({"layout": "multiple_regions", "regions": ["  "]}, ValueError, "regions"),
        ({"regions": b"A"}, TypeError, "regions"),
        ({"cycles": [True]}, TypeError, "cycles"),
        ({"cycles": [1.0]}, TypeError, "cycles"),
        ({"cycles": [-1]}, ValueError, "cycles"),
        ({"cycles": [2**64]}, ValueError, "cycles"),
        ({"cycles": [0, 0]}, ValueError, "cycles"),
        ({"channel_names": "other"}, ValueError, "channel_names"),
        ({"nuclei_marker": "DAPI"}, ValueError, "nuclei_marker"),
        ({"nuclei_marker": 1}, TypeError, "nuclei_marker"),
        ({"elements": ["nuclei_image"], "nuclei_marker": " "}, ValueError, "nuclei_marker"),
        ({"elements": ["nuclei_channel_table"]}, ValueError, "nuclei_channel_table"),
        ({"elements": ["fullres_image", "channel_table"]}, ValueError, "channel_table"),
        ({"scale_factors": (1,)}, ValueError, "scale_factors"),
        ({"chunks": 0}, ValueError, "chunks"),
        ({"path_policy": "unsafe"}, ValueError, "path_policy"),
    ],
)
def test_invalid_request(options: dict[str, object], error: type[Exception], field: str) -> None:
    with pytest.raises(error, match=field):
        macsima("missing", **options)  # pyrefly: ignore[bad-argument-type] - Deliberately invalid runtime options.
