"""Counts, molecule assignments and cell lookup on both original Stellaromics crops."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import shapely
import spatialdata as sd
from scipy import sparse
from xarray import DataTree

from spatialdata_io.experimental import pyxa

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


class TestPyxaCrops:
    @pytest.mark.parametrize(
        ("key", "cells", "molecules", "assigned"),
        [
            ("pyxa_xsmall", 187, 23_495, 20_757),
            ("pyxa_small", 4_372, 395_667, 334_676),
        ],
    )
    def test_source_molecules_reproduce_every_count(
        self, require_test_dataset: Callable[[str], Path], key: str, cells: int, molecules: int, assigned: int
    ) -> None:
        data = pyxa(require_test_dataset(key), include_transcripts=True, image_level=0)
        table = data.tables["table"]
        assert table.shape == (cells, 241)
        points = data.points["transcripts"].compute()
        assert len(points) == molecules
        present = points.loc[points["assigned"]]
        assert len(present) == assigned
        expected = sparse.coo_array(
            (
                np.ones(assigned),
                (table.obs_names.get_indexer(present["cell_id"]), table.var_names.get_indexer(present["Gene"])),
            ),
            shape=table.shape,
        ).tocsr()
        assert isinstance(table.X, sparse.csr_array)
        expected.sort_indices()
        np.testing.assert_array_equal(expected.indptr, table.X.indptr)
        np.testing.assert_array_equal(expected.indices, table.X.indices)
        np.testing.assert_array_equal(expected.data, table.X.data)
        pyramid = data.images["mosaic_image"]
        assert isinstance(pyramid, DataTree)
        image = pyramid["scale0"]["image"]
        assert image.dtype == np.uint8
        assert image.c.to_numpy().tolist() == ["DAPI"]
        assert image.isel(c=0, z=12, y=slice(35, 38), x=slice(27, 30)).to_numpy().shape == (3, 3)

    def test_coincident_transcript_records_keep_both_source_assignments(
        self, require_test_dataset: Callable[[str], Path]
    ) -> None:
        region = pyxa(require_test_dataset("pyxa_xsmall"), include_transcripts=True, boundaries="planes")
        transcripts = region.points["transcripts"].compute()
        fos = transcripts.loc[
            (transcripts["Gene"] == "Fos")
            & (transcripts["x"] == 907.0854177474976)
            & (transcripts["y"] == -5063.293434968218)
            & (transcripts["z"] == 58.5)
        ]
        assert fos["cell_id"].tolist() == ["Region_3939", "Region_4081"]
        assert fos["assigned"].all()

        # Check the two source assignments against the native slice before any rasterization.
        planes = region.shapes["cell_boundaries_z"]
        slab = planes.loc[planes["ZIndex"] == 117]
        inside = shapely.contains_xy(slab.geometry.to_numpy(), fos["X_pixels"].iloc[0], fos["Y_pixels"].iloc[0])
        assert sorted(slab.loc[inside, "cell_id"]) == sorted(fos["cell_id"])

    def test_crop_gene_lookup_and_depth_selection(self, require_test_dataset: Callable[[str], Path]) -> None:
        root = require_test_dataset("pyxa_xsmall")
        data = pyxa(root)
        joined = sd.match_table_to_element(data, "cell_centroids")
        source = pd.read_csv(root / "cell_by_gene_v1.csv", usecols=["cell_id", "Abtb3"]).set_index("cell_id")
        gene = joined[:, ["Abtb3"]].X
        assert isinstance(gene, sparse.csr_array)
        assert gene.shape == (187, 1)
        np.testing.assert_array_equal(gene.toarray()[:, 0], source.loc[joined.obs_names, "Abtb3"])
        cropped = data.query.bounding_box(
            axes=("x", "y", "z"),
            min_coordinate=np.array([900.0, -5140.0, 20.0]),
            max_coordinate=np.array([1000.0, -5040.0, 50.0]),
            target_coordinate_system="global",
        )
        assert cropped.tables["table"].n_obs == 44
