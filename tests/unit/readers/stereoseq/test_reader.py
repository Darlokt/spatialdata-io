"""Reject inconsistent Stereo-seq selections before accessing the input."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from spatialdata_io import stereoseq

if TYPE_CHECKING:
    from pathlib import Path


class TestStereoseq:
    """Check the public boundary on a missing root."""

    @pytest.mark.parametrize(
        ("kwargs", "error"),
        [
            ({"elements": "cells"}, TypeError),
            ({"elements": ()}, ValueError),
            ({"elements": ("cells", 1)}, TypeError),
            ({"elements": ("unknown",)}, ValueError),
            ({"dataset_id": 1}, TypeError),
            ({"dataset_id": "../chip"}, ValueError),
            ({"elements": ("bins",)}, ValueError),
            ({"bin_sizes": (1,)}, ValueError),
            ({"elements": ("bins",), "bin_sizes": (True,)}, TypeError),
            ({"elements": ("bins",), "bin_sizes": (0,)}, ValueError),
            ({"elements": ("bins",), "bin_sizes": (50, 50)}, ValueError),
            ({"elements": ("analyses",)}, ValueError),
            ({"analysis_files": ("sample.h5ad",)}, ValueError),
            ({"elements": ("analyses",), "analysis_files": ("a", "./a")}, ValueError),
            ({"cell_geometry": 0}, TypeError),
            ({"cell_geometry": "polygons"}, ValueError),
            ({"elements": ("analyses",), "analysis_files": "sample.h5ad"}, TypeError),
            ({"elements": "all", "analysis_files": ()}, ValueError),
            ({"cell_counts_file": 1}, TypeError),
            ({"adjusted_cell_counts_file": "a"}, ValueError),
            ({"elements": ("cell_masks",), "cell_geometry": "polygon"}, ValueError),
            ({"invalid_geometries": "drop"}, ValueError),
            ({"chunks": 32}, ValueError),
            ({"path_policy": "open"}, ValueError),
        ],
    )
    def test_invalid_selection(self, tmp_path: Path, kwargs: dict[str, object], error: type[Exception]) -> None:
        with pytest.raises(error):
            stereoseq(tmp_path / "missing", **kwargs)  # pyrefly: ignore[bad-argument-type]  # Deliberately invalid public inputs.
