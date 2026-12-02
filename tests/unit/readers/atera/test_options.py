"""Public Atera input normalization."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, cast

import pytest

from spatialdata_io import atera
from spatialdata_io.readers.atera._options import _names

if TYPE_CHECKING:
    from pathlib import Path


class TestSelectProducts:
    def test_inconsistent_selections_fail_before_discovery(self, tmp_path: Path) -> None:
        absent = tmp_path / "absent"
        with pytest.raises(TypeError, match="table_target"):
            atera(absent, table_target=cast('Literal["cell_labels"]', ["cell_labels"]))
        with pytest.raises(ValueError, match="table_target"):
            atera(absent, table_target=cast('Literal["cell_labels"]', "nuclei"))
        with pytest.raises(ValueError, match="table_target"):
            atera(absent, include_table=True, include_cell_labels=False)
        with pytest.raises(ValueError, match="at least one"):
            atera(absent, include_cell_labels=False, morphology_level=None)
        with pytest.raises(ValueError, match="scale_factors require a selected Atera image or mask"):
            atera(
                absent, include_cell_labels=False, morphology_level=None, include_transcripts=True, scale_factors=(2,)
            )
        with pytest.raises(ValueError, match="Feature selection"):
            atera(absent, feature_ids=["A"])
        with pytest.raises(ValueError, match="Choose one"):
            atera(absent, include_table=True, feature_ids=["A"], feature_types="all")
        with pytest.raises(ValueError, match="transcript_features"):
            atera(absent, transcript_features=["A"])
        with pytest.raises(TypeError, match="booleans"):
            atera(absent, include_table=cast("bool", 1))

    def test_inconsistent_cell_selectors_fail_before_discovery(self, tmp_path: Path) -> None:
        absent = tmp_path / "absent"
        with pytest.raises(ValueError, match="Cell selection requires"):
            atera(absent, table_cell_ids=[1])
        with pytest.raises(ValueError, match="Choose one"):
            atera(absent, include_table=True, table_cell_ids=[1], table_bbox=(0, 0, 1, 1))
        with pytest.raises(ValueError, match="distinct packed int64"):
            atera(absent, include_table=True, table_cell_ids=[-1])
        with pytest.raises(ValueError, match="finite coordinates and positive width"):
            atera(absent, include_table=True, table_bbox=(0, 0, 1, float("nan")))
        with pytest.raises(ValueError, match="cell_boundary_bbox requires"):
            atera(absent, include_cell_boundaries=True, cell_boundary_bbox=(0, 0, 1, 1))
        with pytest.raises(ValueError, match="cell_boundary_level requires"):
            atera(absent, cell_boundary_level=0)


class TestNames:
    def test_owns_selected_names(self) -> None:
        original = ["β", "007"]
        names = _names(original, "feature_ids")
        original.clear()
        assert names == ("β", "007")
        assert _names(None, "feature_ids") is None

    @pytest.mark.parametrize("values", [[], ["x", "x"], ["  "]])
    def test_ambiguous_values(self, values: list[str]) -> None:
        with pytest.raises(ValueError, match="distinct nonempty"):
            _names(values, "feature_ids")

    def test_single_string(self) -> None:
        with pytest.raises(TypeError, match="sequence"):
            _names("geneA", "feature_ids")
