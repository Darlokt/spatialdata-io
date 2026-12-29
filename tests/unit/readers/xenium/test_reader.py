"""Reject invalid Xenium selections before trying to open a missing bundle."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from spatialdata_io.readers.xenium import xenium

if TYPE_CHECKING:
    from pathlib import Path


class TestXenium:
    """Options must describe a consistent set of outputs and dependencies."""

    @pytest.mark.parametrize(
        ("options", "error"),
        [
            ({"transcripts_source": 1}, TypeError),
            ({"transcripts_source": "zip"}, ValueError),
            ({"transcripts_source": "explorer", "elements": ("cell_labels",)}, ValueError),
            ({"feature_types": "Gene Expression"}, TypeError),
            ({"feature_types": [1]}, TypeError),
            ({"feature_types": []}, ValueError),
            ({"feature_types": [" "]}, ValueError),
            ({"feature_types": ["Gene Expression", "all"]}, ValueError),
            ({"feature_types": ["Gene Expression", "Gene Expression"]}, ValueError),
            ({"table_target": "nucleus_labels"}, ValueError),
            ({"elements": ("table",)}, ValueError),
            ({"elements": "table"}, TypeError),
            ({"elements": (1,)}, TypeError),
            ({"elements": ()}, ValueError),
            ({"elements": ("cell_labels", "cell_labels")}, ValueError),
            ({"elements": ("none",)}, ValueError),
            ({"elements": ("cell_labels",), "analysis": True}, ValueError),
            ({"elements": ("cell_labels",), "table_target": "cell_circles"}, ValueError),
            ({"elements": ("transcripts",), "feature_types": "all"}, ValueError),
            ({"elements": ("if_image",), "he_alignment": "affine"}, ValueError),
            ({"he_alignment": 1}, TypeError),
            ({"he_alignment": "rigid"}, ValueError),
            ({"table_target": 42}, TypeError),
            ({"analysis": 1}, TypeError),
        ],
    )
    def test_options_precede_io(self, tmp_path: Path, options: dict[str, object], error: type[Exception]) -> None:
        with pytest.raises(error):
            xenium(tmp_path / "missing", **options)  # pyrefly: ignore[bad-argument-type] - Invalid runtime inputs.
