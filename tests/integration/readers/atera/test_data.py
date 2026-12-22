"""Scientific cross-product checks on the checksummed public 10x example ROI."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import zarr
from scipy.sparse import coo_array, csr_array
from shapely import Polygon
from spatialdata import SpatialData, bounding_box_query, match_table_to_element
from spatialdata.transformations import BaseTransformation, get_transformation
from xarray import DataArray
from zarr.storage import ZipStore

from spatialdata_io import atera

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


class TestTinyAtera:
    def test_gridded_cells_keep_native_identities_at_every_level(
        self, require_test_dataset: Callable[[str], Path]
    ) -> None:
        source = require_test_dataset("atera_tiny")
        full = atera(source, elements=["cell_boundaries", "cell_labels"]).shapes["cell_boundaries"]
        for level in range(5):
            detail = atera(source, elements=["cell_boundaries", "cell_labels"], cell_boundary_level=level).shapes[
                "cell_boundaries"
            ]
            assert detail.index.equals(full.index)
            assert detail["label_id"].tolist() == full["label_id"].tolist()
            assert detail["segmentation_method"].tolist() == full["segmentation_method"].tolist()
            assert (detail.geometry.area > 0).all()

    def test_all_transcripts_match_raw_codewords_and_gene_intervals(
        self, require_test_dataset: Callable[[str], Path]
    ) -> None:
        source = require_test_dataset("atera_tiny")
        points = atera(source, elements=["transcripts"]).points["transcripts"].compute()
        with ZipStore(source / "transcripts.zarr.zip", read_only=True) as store:
            root = zarr.open_group(store, mode="r")
            tile = root.get_group("grid/0,0")
            codes = np.asarray(tile.get_array("codeword_identity")[:, 0])
            offsets = np.asarray(tile.get_array("gene_offset")[:])
            mapping = np.asarray(root.attrs["codeword_gene_mapping"])
            names = np.asarray(root.attrs["gene_names"])

        # A full read uses codewords. The single tile's gene intervals give an independent assignment.
        rows = np.arange(1023)
        features = np.searchsorted(offsets[:, 1], rows, side="right")
        np.testing.assert_array_equal(points.index, rows)
        np.testing.assert_array_equal(points["codeword"], codes)
        np.testing.assert_array_equal(mapping[codes], features)
        np.testing.assert_array_equal(points["feature_index"], features)
        np.testing.assert_array_equal(points["feature_name"], names[features])

    def test_every_assigned_q20_molecule_reproduces_native_counts(
        self, require_test_dataset: Callable[[str], Path]
    ) -> None:
        data = atera(
            require_test_dataset("atera_tiny"),
            elements=["table", "transcripts", "cell_labels", "morphology_focus"],
            feature_types="all",
        )
        table = data.tables["table"]
        points = data.points["transcripts"].compute()
        assert len(points) == 1023
        assigned = points.loc[points["cell_id"].notna() & (points["qv"] >= 20)]
        assert len(assigned) == 674
        rows = pd.Index(table.obs["cell_id"]).get_indexer(assigned["cell_id"])
        cols = assigned["feature_index"].to_numpy(dtype=np.intp)
        np.testing.assert_array_equal(table.var["feature_name"].to_numpy()[cols], assigned["feature_name"])
        reconstructed = coo_array((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=table.shape).tocsr()
        assert isinstance(table.X, csr_array)
        assert table.X.shape == (13, 132)
        assert table.X.nnz == 315
        assert table.X.sum() == 674
        projected = atera(
            require_test_dataset("atera_tiny"), elements=("table", "cell_labels"), feature_ids=("ENSG00000103460",)
        ).tables["table"]
        assert projected.shape == (13, 1)
        assert projected.var["feature_name"].to_dict() == {"ENSG00000103460": "TOX3"}
        assert isinstance(projected.X, csr_array)
        assert projected.X.nnz == 6
        assert projected.X.sum() == 16
        np.testing.assert_array_equal(projected.X.toarray(), table.X[:, table.var_names == "ENSG00000103460"].toarray())
        np.testing.assert_array_equal(reconstructed.toarray(), table.X.toarray())

    def test_source_geometry_registration_and_query(self, require_test_dataset: Callable[[str], Path]) -> None:
        data = atera(
            require_test_dataset("atera_tiny"),
            elements=["table", "cell_boundaries", "nucleus_boundaries", "nucleus_labels", "cell_labels"],
        )
        table = data.tables["table"]
        for kind in ("cell", "nucleus"):
            raster = data.labels[f"{kind}_labels"]
            assert isinstance(raster, DataArray)
            mask = raster.data.compute()
            shapes = data.shapes[f"{kind}_boundaries"]
            labels = shapes["label_id"] if kind == "cell" else shapes.index
            image_transform = get_transformation(raster)
            shape_transform = get_transformation(shapes)
            assert isinstance(image_transform, BaseTransformation)
            assert isinstance(shape_transform, BaseTransformation)
            xy = ("x", "y")
            to_pixels = np.linalg.inv(image_transform.to_affine_matrix(xy, xy))
            to_global = shape_transform.to_affine_matrix(xy, xy)
            for label, polygon in zip(labels, shapes.geometry, strict=True):
                assert isinstance(polygon, Polygon)
                coords = np.asarray(polygon.exterior.coords)[:-1]
                homogeneous = np.column_stack((coords, np.ones(len(coords)))).T
                x, y = np.floor((to_pixels @ to_global @ homogeneous)[:2]).astype(int)
                assert np.all(mask[y, x] == label)
            if kind == "cell":
                centroids = table.obsm["spatial"]
                assert isinstance(centroids, np.ndarray)
                x, y = np.floor((to_pixels @ np.column_stack((centroids, np.ones(table.n_obs))).T)[:2]).astype(int)
                np.testing.assert_array_equal(mask[y, x], table.obs["label_id"])
        nuclei = data.shapes["nucleus_boundaries"]
        assert nuclei["cell_id"].value_counts().loc[5_217_424_078] == 2

        crop = bounding_box_query(
            data, axes=("x", "y"), min_coordinate=[0, 0], max_coordinate=[15, 15], target_coordinate_system="global"
        )
        assert isinstance(crop, SpatialData)
        np.testing.assert_array_equal(np.unique(crop.labels["cell_labels"].data.compute()), [0, 1, 8, 13])
        subset = crop.tables["table"]
        assert isinstance(subset.obs, pd.DataFrame)
        assert isinstance(table.obs, pd.DataFrame)
        pd.testing.assert_frame_equal(subset.obs, table.obs.loc[table.obs["label_id"].isin([1, 8, 13])])
        assert isinstance(subset.X, csr_array)

    def test_table_matches_cell_labels(self, require_test_dataset: Callable[[str], Path]) -> None:
        data = atera(require_test_dataset("atera_tiny"), elements=["table", "cell_labels"])
        table = data.tables["table"]
        matched = match_table_to_element(data, element_name="cell_labels", table_name="table")
        np.testing.assert_array_equal(matched.obs["label_id"], np.arange(1, 14))
        assert isinstance(matched.obs, pd.DataFrame)
        assert isinstance(table.obs, pd.DataFrame)
        pd.testing.assert_frame_equal(matched.obs, table.obs)
        assert isinstance(matched.X, csr_array)
