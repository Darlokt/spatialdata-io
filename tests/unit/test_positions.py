"""Position declarations on owned AnnData tables."""

from __future__ import annotations

import numpy as np
from anndata import AnnData

from spatialdata_io._positions import POSITIONS_KEY, FixedFrame, set_position_metadata


def test_replace_and_clear_position_metadata() -> None:
    xy = np.array([[1.5, 2.5]])
    table = AnnData(obsm={"spatial_pixels": xy}, uns={POSITIONS_KEY: {"stale": True}, "sample": "A"})
    description: FixedFrame = {
        "axes": ["x", "y"],
        "units": "pixel",
        "frame": "image",
        "position": "spot centre",
    }

    set_position_metadata(table, {"spatial_pixels": description})
    assert table.uns["spatialdata_io_positions"] == {
        "schema_version": 1,
        "coordinates": {"spatial_pixels": description},
    }
    set_position_metadata(table, {})
    assert table.uns == {"sample": "A"}
    np.testing.assert_array_equal(table.obsm["spatial_pixels"], [[1.5, 2.5]])
