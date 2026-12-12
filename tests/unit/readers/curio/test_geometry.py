"""Native Seeker coordinates, trusted numerical domains and independent circle identity."""

from __future__ import annotations

from typing import TYPE_CHECKING

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from spatialdata.transformations import Scale, get_transformation

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.curio._geometry import make_circles, prepare_positions

if TYPE_CHECKING:
    from pathlib import Path


class TestPreparePositions:
    @pytest.mark.parametrize(("native", "repeat"), [("int64", "float64"), ("float32", "float64"), ("uint64", "int64")])
    def test_agreeing_mixed_repeat(self, tmp_path: Path, native: str, repeat: str) -> None:
        xy = np.array([[2**53, 0], [1, 2]], dtype=native)
        if native == "int64":
            xy[1, 0] = -(2**53)
        table = ad.AnnData(np.ones((2, 1)))
        table.obsm["X_spatial"] = xy
        table.obsm["spatial"] = xy.astype(repeat)
        assert prepare_positions(table, ArtifactFile(tmp_path / "test.h5ad")) is xy
        assert table.obsm["spatial_pixels"] is xy
        assert "X_spatial" not in table.obsm
        np.testing.assert_array_equal(table.obsm["spatial"], xy.astype(np.float64) * 0.647, strict=True)

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            ("X_spatial", np.ones((1, 3))),
            ("X_spatial", np.array([[True, False]])),
            ("X_spatial", np.array([[2**53 + 1, 0]], dtype=np.uint64)),
            ("X_spatial", np.array([[-(2**53) - 1, 0]], dtype=np.int64)),
            ("X_spatial", np.array([[np.inf, 0]])),
            ("spatial", np.array([[np.nan, 1]])),
            ("spatial", np.array([[1.0, 1.00000000001]])),
            ("spatial", np.array([[2**53 + 1, 0]], dtype=np.int64)),
            ("spatial", np.ones((1, 2), dtype=np.complex128)),
            ("spatial_pixels", np.ones((1, 2))),
            ("X_SPATIAL", np.ones((1, 2))),
        ],
    )
    def test_conflict_or_invalid_pair(self, tmp_path: Path, key: str, value: np.ndarray) -> None:
        table = ad.AnnData(np.ones((1, 1)))
        table.obsm["X_spatial"] = np.ones((1, 2))
        table.obsm[key] = value
        with pytest.raises(ReaderFormatError, match=key):
            prepare_positions(table, ArtifactFile(tmp_path / "test.h5ad"))
        assert table.obsm[key] is value
        assert "X_spatial" in table.obsm

    def test_spatial_alone_does_not_establish_primary_pixels(self, tmp_path: Path) -> None:
        table = ad.AnnData(np.ones((1, 1)))
        table.obsm["spatial"] = np.ones((1, 2))
        with pytest.raises(ReaderFormatError, match="X_spatial"):
            prepare_positions(table, ArtifactFile(tmp_path / "test.h5ad"))


def test_coincident_beads_have_independent_identity() -> None:
    ids = pd.Index(["007", "7"], name="bead_id")
    circles = make_circles(np.array([[-2, 3], [-2, 3]], dtype=np.int16), ids)
    np.testing.assert_array_equal(circles.geometry.x, [-2, -2])
    np.testing.assert_array_equal(circles.geometry.y, [3, 3])
    np.testing.assert_allclose(circles.radius, [5 / 0.647] * 2)
    assert get_transformation(circles, "global") == Scale([0.647, 0.647], axes=("x", "y"))
    assert circles.index.equals(ids)
    circles.index.name = "changed"
    assert ids.name == "bead_id"
