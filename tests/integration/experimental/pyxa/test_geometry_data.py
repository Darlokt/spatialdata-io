"""Verify Pyxa footprint coverage on original manufacturer polygons."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
import shapely

from spatialdata_io.experimental import pyxa

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


@pytest.mark.data
def test_footprints_preserve_source_slices_and_exclude_uncovered_holes(
    require_test_dataset: Callable[[str], Path],
) -> None:
    root = require_test_dataset("pyxa_small")
    footprints = pyxa(root, boundaries="footprints").shapes["cell_footprints"]
    # On this native grid, cascading unions can lose source area, and binary
    # overlays can contain a zero-area linear member alongside the polygon.
    witnesses = {"Region_3": None, "Region_515": shapely.Point(10229.043374, -45075.678659)}
    source = pq.read_table(
        root / "segmentation_geometries_v1.parquet",
        columns=["cell_id", "geometry"],
        filters=[("cell_id", "in", tuple(witnesses))],
    )
    for cell_id, witness in witnesses.items():
        rows = source.filter(pc.field("cell_id") == cell_id)
        slices = shapely.from_wkb(rows["geometry"].to_numpy(zero_copy_only=False))
        footprint = footprints.at[cell_id, "geometry"]
        assert isinstance(footprint, shapely.Polygon | shapely.MultiPolygon)
        assert footprint.is_valid
        # Compare in native pixel-square units. The tolerance admits numerical
        # slivers from overlay while requiring each actual source plane.
        missing_area = np.max(shapely.area(shapely.difference(slices, footprint)))
        assert missing_area < 1e-6
        uncovered = footprint
        for polygon in slices:
            uncovered = uncovered.difference(polygon)
        assert uncovered.area < 1e-6
        if witness is not None:
            assert shapely.contains(slices, witness).any()
            assert footprint.contains(witness)
