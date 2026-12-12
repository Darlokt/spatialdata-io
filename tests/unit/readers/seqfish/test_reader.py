"""Reject invalid public selections before dataset access."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from spatialdata_io import seqfish

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("option", "value", "error"),
    [
        ("elements", "table", TypeError),
        ("elements", b"images", TypeError),
        ("elements", [None], TypeError),
        ("elements", [], ValueError),
        ("elements", ["table", "table"], ValueError),
        ("elements", ["labels"], ValueError),
        ("elements", ["table"], ValueError),
        ("rois", 1, TypeError),
        ("rois", [1], TypeError),
        ("rois", [], ValueError),
        ("rois", ["A", "A"], ValueError),
        ("rois", [".."], ValueError),
        ("rois", ["a/b"], ValueError),
        ("rois", ["a\\b"], ValueError),
        ("rois", ["\x00"], ValueError),
        ("table_target", True, TypeError),
        ("table_target", "other", ValueError),
        ("invalid_geometries", "other", ValueError),
        ("chunks", 0, ValueError),
        ("scale_factors", [1], ValueError),
        ("path_policy", "unsafe", ValueError),
    ],
)
def test_invalid_option(tmp_path: Path, option: str, value: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        seqfish(tmp_path / "missing", **{option: value})  # pyrefly: ignore[bad-argument-type]  # Deliberately invalid public inputs.


@pytest.mark.parametrize(
    "options", [{"table_target": "cell_circles"}, {"invalid_geometries": "drop"}, {"chunks": 32}, {"scale_factors": ()}]
)
def test_options_require_their_consumer(tmp_path: Path, options: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="require"):
        seqfish(tmp_path / "missing", elements=("cell_circles",), **options)  # pyrefly: ignore[bad-argument-type]  # Deliberately incompatible options.
