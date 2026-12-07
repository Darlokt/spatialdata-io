"""Public Pyxa options are checked before reading the dataset."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

import pytest

from spatialdata_io.experimental import pyxa

if TYPE_CHECKING:
    from pathlib import Path


class TestPyxa:
    def test_format_options_and_defaults(self) -> None:
        defaults = {k: v.default for k, v in inspect.signature(pyxa).parameters.items() if k != "path"}
        assert defaults == {
            "include_transcripts": False,
            "include_studio": False,
            "boundaries": "none",
            "image_level": None,
            "label_level": None,
            "scale_factors": "auto",
            "chunks": None,
            "mosaic_path": None,
            "invalid_geometries": "keep",
            "path_policy": "strict",
        }

    @pytest.mark.parametrize(
        ("options", "name"),
        [
            ({"include_transcripts": 1}, "booleans"),
            ({"include_studio": "yes"}, "booleans"),
            ({"invalid_geometries": "repair"}, "invalid_geometries"),
            ({"boundaries": "mesh"}, "boundaries"),
            ({"boundaries": False}, "boundaries"),
            ({"image_level": 0, "mosaic_path": True}, "mosaic_path"),
            ({"image_level": -1}, "image_level"),
            ({"chunks": (1, 8)}, "chunks"),
            ({"scale_factors": True}, "scale_factors"),
            ({"scale_factors": (2, 1)}, "scale_factors"),
            ({"scale_factors": (2,)}, "scale_factors require image_level or label_level"),
            ({"label_level": True}, "label_level"),
            ({"label_level": -1}, "label_level"),
            ({"label_level": "0"}, "label_level"),
            ({"path_policy": "unknown"}, "path_policy"),
        ],
    )
    def test_invalid_dynamic_input(self, tmp_path: Path, options: dict[str, object], name: str) -> None:
        with pytest.raises((TypeError, ValueError), match=name):
            pyxa(tmp_path, **options)  # pyrefly: ignore[bad-argument-type]  # exercise untyped callers
