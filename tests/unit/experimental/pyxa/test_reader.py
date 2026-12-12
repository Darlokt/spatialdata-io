"""Public Pyxa options are checked before reading the dataset."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from spatialdata_io.experimental import pyxa

if TYPE_CHECKING:
    from pathlib import Path


class TestPyxa:
    @pytest.mark.parametrize(
        ("options", "name"),
        [
            *[
                ({"elements": value}, "elements")
                for value in ("cells", b"cells", {"cells"}, (), ["wrong"], [1], ["cells", "cells"])
            ],
            ({"analysis": "on"}, "analysis"),
            ({"analysis": True, "elements": ["transcripts"]}, "analysis"),
            ({"invalid_geometries": "repair"}, "invalid_geometries"),
            ({"invalid_geometries": "drop"}, "segmentation"),
            ({"mosaic_source": True}, "mosaic_source"),
            ({"mosaic_source": "root"}, "mosaic_source"),
            ({"image_level": 0}, "mosaic_image"),
            ({"label_level": 0}, "cell_labels"),
            ({"chunks": 2}, "chunks"),
            ({"scale_factors": ()}, "scale_factors"),
            ({"image_level": -1}, "image_level"),
            ({"chunks": (1, 8)}, "chunks"),
            ({"scale_factors": True}, "scale_factors"),
            ({"scale_factors": (2, 1)}, "scale_factors"),
            ({"scale_factors": (2,)}, "scale_factors"),
            ({"label_level": True}, "label_level"),
            ({"label_level": -1}, "label_level"),
            ({"label_level": "0"}, "label_level"),
            ({"path_policy": "unknown"}, "path_policy"),
        ],
    )
    def test_invalid_dynamic_input(self, tmp_path: Path, options: dict[str, object], name: str) -> None:
        with pytest.raises((TypeError, ValueError), match=name):
            pyxa(tmp_path / "missing", **options)  # pyrefly: ignore[bad-argument-type]  # exercise untyped callers
