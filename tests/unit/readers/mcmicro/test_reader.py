"""Public selection errors take precedence over a missing dataset."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from spatialdata_io import mcmicro

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"elements": "table"}, TypeError, "elements"),
        ({"elements": []}, ValueError, "elements"),
        ({"elements": ("table", "table")}, ValueError, "elements"),
        ({"elements": ("missing",), "dataset_id": 1}, ValueError, "elements"),
        ({"dataset_id": 1}, TypeError, "dataset_id"),
        ({"dataset_id": "  "}, ValueError, "dataset_id"),
        ({"core_ids": "1"}, TypeError, "core_ids"),
        ({"core_ids": []}, ValueError, "core_ids"),
        ({"segmentation_methods": ["a", "a"]}, ValueError, "segmentation_methods"),
        ({"core_ids": [True]}, TypeError, "core_ids"),
        ({"core_ids": [0]}, ValueError, "core_ids"),
        ({"core_ids": [1], "elements": ["registered_image"]}, ValueError, "core_ids"),
        ({"segmentation_methods": ["unmicst"], "elements": ["tissue_masks"]}, ValueError, "segmentation_methods"),
        ({"segmentation_methods": ["", "a"]}, ValueError, "segmentation_methods"),
        ({"pipeline": "nf-core"}, ValueError, "pipeline"),
        ({"elements": ["segmentations"], "markers_file": "a.csv"}, ValueError, "markers_file"),
        ({"scale_factors": (1,), "chunks": 0}, ValueError, "scale_factors"),
        ({"chunks": (1, 2)}, ValueError, "chunks"),
        ({"path_policy": "open"}, ValueError, "path_policy"),
    ],
)
def test_invalid_options(tmp_path: Path, options: dict[str, object], error: type[Exception], match: str) -> None:
    with pytest.raises(error, match=match):
        mcmicro(tmp_path / "missing", **options)  # pyrefly: ignore[bad-argument-type] - Exercise invalid public input.
