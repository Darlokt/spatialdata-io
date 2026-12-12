"""Counts, molecule assignments and cell lookup on both original Stellaromics crops."""

from __future__ import annotations

from hashlib import sha256
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
import shapely
import spatialdata as sd
from numpy.testing import assert_array_equal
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
        data = pyxa(require_test_dataset(key), elements=("cells", "transcripts", "mosaic_image"))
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
        region = pyxa(require_test_dataset("pyxa_xsmall"), elements=("transcripts", "cell_boundaries"))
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
        planes = region.shapes["cell_boundaries"]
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

    def test_manufacturer_crop_conflict_and_coarse_missing_cells(
        self, require_test_dataset: Callable[[str], Path]
    ) -> None:
        source = require_test_dataset("pyxa_xsmall")
        data = pyxa(source, elements=("cells", "cell_labels"), scale_factors=(), label_level=0)
        finest = data.labels["cell_labels"].to_numpy()
        assert finest.shape == (200, 217, 218)
        assert np.count_nonzero(finest) == 4_148_344
        observations = data.tables["table"].obs
        assert isinstance(observations, pd.DataFrame)
        cells = observations.set_index("label_id")["cell_id"]
        assert cells.loc[finest[12, 35, 26:29]].tolist() == ["Region_3666", "Region_3666", "Region_3641"]
        assert (
            sha256(finest.astype("<u4", copy=False)).hexdigest()
            == "387b2a0b9f657009520d7698b714df2d598ccaf7810e94d1f58abbaec717c06d"
        )

        data = pyxa(source, elements=("cells", "cell_labels"), scale_factors=(), label_level=4)
        observations = data.tables["table"].obs
        assert isinstance(observations, pd.DataFrame)
        assert_array_equal(observations.sort_index()["label_id"], np.arange(1, 188, dtype=np.uint32))
        coarsest = data.labels["cell_labels"].to_numpy()
        assert coarsest.shape == (12, 14, 13)
        missing = observations.loc[~observations["label_id"].isin(np.unique(coarsest))]
        assert sorted(missing.index) == ["Region_4819", "Region_4841"]
        assert (
            sha256(coarsest.astype("<u4", copy=False)).hexdigest()
            == "176211808fa51ed997e7fb3eb406d801cb60c21c36f2a8b79daf8451bd9b145b"
        )

    @pytest.mark.parametrize(
        ("level", "expected_digest"),
        [
            pytest.param(0, "0b094a2ec4589c0ce9e44bbee63f778f25fcf71faaca559dd1baa3b4e3abdec3", marks=pytest.mark.slow),
            (4, "d21c7e1a18191601681bb09d7b74ea58ce7fa5639144b8aa1ff496511dea9e6f"),
        ],
    )
    def test_manufacturer_small_matches_native_polygons(
        self, require_test_dataset: Callable[[str], Path], level: int, expected_digest: str
    ) -> None:
        """Compare every voxel to the original-polygon reference without collecting the entire volume."""
        labels = pyxa(
            require_test_dataset("pyxa_small"),
            elements=("cell_labels",),
            scale_factors=(),
            label_level=level,
            chunks=(1, 8, 256, 256),
        ).labels["cell_labels"]
        digest = sha256()
        start = 0
        for depth in labels.data.chunks[0]:
            slab = labels.isel(z=slice(start, start + depth)).to_numpy()
            digest.update(np.ascontiguousarray(slab, dtype="<u4"))
            start += depth
        assert digest.hexdigest() == expected_digest


def test_footprints_preserve_source_slices_and_exclude_uncovered_holes(
    require_test_dataset: Callable[[str], Path],
) -> None:
    root = require_test_dataset("pyxa_small")
    footprints = pyxa(root, elements=("cell_footprints",)).shapes["cell_footprints"]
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
        footprint = footprints.loc[cell_id, "geometry"]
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
