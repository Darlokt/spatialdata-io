"""Pin native gridded ring validation and deterministic cell identities."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.atera._geometry import BoundarySource
from spatialdata_io.readers.atera._gridded import read_gridded_cells
from spatialdata_io.readers.atera._options import GriddedCellSelection
from spatialdata_io.readers.atera._schemas import open_group
from tests.integration.readers.atera.cells_fixture import CELL_IDS, write_cells

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path
    from typing import Literal

    from geopandas import GeoDataFrame
    from numpy.typing import NDArray

_TILE = "gridded_polygon_sets/1/0/1,0"
_VERTICES = np.array([0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 255, 255, 0, 255], dtype=np.uint8)


def _read(
    path: Path,
    overrides: Mapping[str, NDArray[np.generic]],
    *,
    policy: Literal["keep", "drop", "raise"] = "keep",
) -> GeoDataFrame:
    options: dict[str, NDArray[np.generic] | None] = {
        f"{_TILE}/cell_index": np.array([2, 0], np.uint32),
        f"{_TILE}/num_vertices": np.array([3, 4], np.int32),
        f"{_TILE}/relative_vertices": _VERTICES,
    }
    options.update(overrides)
    write_cells(path, overrides=options)
    artifact = ArtifactFile(path)
    with open_group(artifact) as group:
        source = BoundarySource.from_group(group, artifact=artifact, version="6.3", pixel_sizes=(0.25, 0.25))
        return read_gridded_cells(
            group,
            source,
            cell_ids=pd.Index(CELL_IDS, name="cell_id"),
            selection=GriddedCellSelection(0, None),
            policy=policy,
        )


class TestReadGriddedCells:
    def test_orders_shapes_by_original_mask_ordinals(self, tmp_path: Path) -> None:
        shapes = _read(tmp_path / "cells.zip", {})
        assert shapes.index.tolist() == [CELL_IDS[0], CELL_IDS[2]]
        assert shapes["label_id"].tolist() == [1, 3]
        assert_array_equal(shapes.geometry.area, [0.390625, 0.1953125])

    @pytest.mark.parametrize(
        ("key", "data", "message"),
        [
            (f"{_TILE}/cell_index", np.array([0, 0], np.uint32), "unique valid cell owners"),
            (f"{_TILE}/cell_index", np.array([0, 99], np.uint32), "unique valid cell owners"),
            (f"{_TILE}/cell_index", np.array([0, 1], np.int64), "uint32 cell_index"),
            (f"{_TILE}/num_vertices", np.array([-1, 8], np.int32), "counts partitioning"),
            (f"{_TILE}/relative_vertices", _VERTICES.astype(np.uint32), "uint8 XY pairs"),
            ("polygon_sets/1/method", np.array([0, 1, 10], np.uint32), "segmentation methods"),
        ],
    )
    def test_rejects_malformed_ragged_inputs(
        self, tmp_path: Path, key: str, data: NDArray[np.generic], message: str
    ) -> None:
        with pytest.raises(ReaderFormatError, match=message):
            _read(tmp_path / "cells.zip", {key: data})

    def test_unbuildable_outline_can_be_dropped(self, tmp_path: Path) -> None:
        overrides = {f"{_TILE}/num_vertices": np.array([2, 5], np.int32)}
        with pytest.raises(ReaderFormatError, match="at least three vertices"):
            _read(tmp_path / "invalid.zip", overrides)
        shapes = _read(tmp_path / "drop.zip", overrides, policy="drop")
        assert shapes.index.tolist() == [CELL_IDS[0]]
