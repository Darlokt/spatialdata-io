"""Check the Atera selection contract before accessing an ROI."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from spatialdata_io.readers.atera import atera

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"elements": "table"}, TypeError),
        ({"elements": b"table"}, TypeError),
        ({"elements": {"table"}}, TypeError),
        ({"elements": [1]}, TypeError),
        ({"elements": []}, ValueError),
        ({"elements": ["cell_labels"] * 2}, ValueError),
        ({"elements": ["missing"]}, ValueError),
        ({"elements": ["table"]}, ValueError),
        ({"table_target": None}, ValueError),
        ({"table_target": True}, TypeError),
        ({"table_target": "transcripts"}, ValueError),
        ({"table_bbox": (0, 0, 1, 1)}, ValueError),
        ({"feature_types": "all"}, ValueError),
        ({"transcript_feature_names": ["G1"]}, ValueError),
        ({"invalid_geometries": "drop"}, ValueError),
        ({"he_alignment": "similarity", "elements": ["if_image"]}, ValueError),
        ({"he_alignment": 1}, TypeError),
        ({"morphology_focus_level": True}, TypeError),
        ({"morphology_3d_level": 1}, ValueError),
        ({"morphology_focus_level": None}, TypeError),
        ({"cell_boundary_level": 0}, ValueError),
        ({"cell_boundary_bbox": (0, 0, 1, 1)}, ValueError),
        ({"elements": ["cell_boundaries"], "cell_boundary_level": True}, TypeError),
        ({"elements": ["cell_boundaries"], "cell_boundary_level": -1}, ValueError),
        ({"elements": ["transcripts"], "chunks": 256}, ValueError),
        ({"elements": ["transcripts"], "scale_factors": ()}, ValueError),
    ],
)
def test_selection_precedes_io(tmp_path: Path, options: dict[str, object], error: type[Exception]) -> None:
    with pytest.raises(error):
        atera(tmp_path / "absent", **options)  # pyrefly: ignore[bad-argument-type] - Invalid runtime inputs.


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"table_cell_ids": [1], "table_bbox": (0, 0, 1, 1)}, ValueError),
        ({"table_cell_ids": "1"}, TypeError),
        ({"table_cell_ids": [True]}, TypeError),
        ({"table_cell_ids": [-1]}, ValueError),
        ({"table_cell_ids": [2**63]}, ValueError),
        ({"table_cell_ids": [2, 2]}, ValueError),
        ({"table_bbox": (0, 0, 1, True)}, TypeError),
        ({"table_bbox": (0, 0, 1, 10**500)}, ValueError),
        ({"table_bbox": (0, 0, 0, 1)}, ValueError),
        ({"table_bbox": (0, 0, 1, float("inf"))}, ValueError),
        ({"feature_types": "all", "feature_ids": ["id"]}, ValueError),
        ({"feature_types": ["all"]}, ValueError),
        ({"feature_types": "Gene Expression"}, TypeError),
        ({"feature_ids": [1]}, TypeError),
        ({"feature_ids": []}, ValueError),
        ({"feature_ids": ["  "]}, ValueError),
        ({"feature_ids": ["id", "id"]}, ValueError),
    ],
)
def test_query_precedes_io(tmp_path: Path, options: dict[str, object], error: type[Exception]) -> None:
    with pytest.raises(error):
        atera(tmp_path / "absent", elements=["table", "cell_labels"], **options)  # pyrefly: ignore[bad-argument-type] - Invalid runtime inputs.
