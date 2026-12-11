"""Public Pyxa import, native physical registration, cell queries and persistence."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import shapely
import spatialdata as sd
from dask.callbacks import Callback
from scipy import sparse
from spatialdata.models import get_table_keys
from spatialdata.transformations import get_transformation
from xarray import DataArray

from spatialdata_io.experimental import pyxa
from spatialdata_io.readers._utils.errors import ReaderFormatError
from tests.integration.experimental.pyxa._fixtures import write_export

if TYPE_CHECKING:
    from pathlib import Path


class TestPyxa:
    def test_missing_shard_target_raises_on_selected_pixels(self, tmp_path: Path) -> None:
        source = write_export(tmp_path, split=True)
        shard = source / "Region/mosaic/mosaic_3d.ome.zarr/scale0/image/c/0/0/0/0/0"
        shard.unlink()
        shard.symlink_to("missing")
        data = pyxa(source, image_level=0)
        image = data.images["mosaic_image"]
        assert isinstance(image, DataArray)
        with pytest.raises(ReaderFormatError, match="Zarr member"):
            image.isel(z=0, y=0, x=1).to_numpy()

    def test_minimal_export(self, tmp_path: Path) -> None:
        data = pyxa(write_export(tmp_path, complete=False))
        assert list(data.points) == ["cell_centroids"]
        assert list(data.tables) == ["table"]
        assert not data.images
        assert not data.labels
        assert not data.shapes
        table = data.tables["table"]
        assert isinstance(table.X, sparse.csr_array)
        assert table.X.has_canonical_format
        assert table.X.dtype == np.float32
        assert table.obs_names.tolist() == ["cell_007", "cell_2", "cell_10"]
        assert get_table_keys(table) == ("cell_centroids", "region", "cell_id")
        np.testing.assert_array_equal(table.X.indptr, [0, 2, 2, 3])
        np.testing.assert_array_equal(table.X.indices, [0, 2, 1])
        np.testing.assert_array_equal(table.X.data, [2, 1, 1])

    def test_workshop_snapshot_round_trip(self, tmp_path: Path) -> None:
        source = write_export(tmp_path / "blobs")
        snapshot = tmp_path / "snapshot"
        snapshot.mkdir()
        try:
            for path in source.iterdir():
                (snapshot / path.name).symlink_to(path)
        except OSError:
            pytest.skip("symlinks are unavailable")
        data = pyxa(snapshot, include_studio=True, image_level=0, label_level=0, path_policy="relaxed")
        store = tmp_path / "workshop.zarr"
        data.write(store)
        reopened = sd.read_zarr(store)
        table = reopened.tables["table"]
        assert isinstance(table.obs, pd.DataFrame)
        assert table[table.obs["Cluster"].notna().to_numpy()].obs_names.tolist() == ["cell_007", "cell_10"]
        assert get_table_keys(table) == ("cell_centroids", "region", "cell_id")
        labels = reopened.labels["cell_labels"]
        assert set(reopened.labels) == {"cell_labels"}
        assert isinstance(labels, DataArray)
        window = {"z": 2, "y": 2, "x": slice(0, 5, 2)}
        ids = labels.isel(window).to_numpy()
        np.testing.assert_array_equal(ids, [3, 3, 3])
        matched = table.obs.set_index("label_id").loc[np.unique(ids), "cell_id"]
        assert matched.tolist() == ["cell_2"]

    @pytest.mark.parametrize(("split", "suffix"), [(False, "v1"), (True, "v1"), (False, "v12")])
    def test_registered_query_and_round_trip(self, tmp_path: Path, *, split: bool, suffix: str) -> None:
        root = write_export(tmp_path / "source", split=split)
        if suffix != "v1":
            for path in root.glob("*_v1.*"):
                path.rename(path.with_name(path.name.replace("_v1.", f"_{suffix}.")))
        executed = []
        with Callback(pretask=lambda key, *_: executed.append(key)):
            data = pyxa(root, image_level=1, boundaries="both", include_transcripts=True, include_studio=True)
        assert executed == []
        store = tmp_path / "region.zarr"
        data.write(store)
        for obj in (data, sd.read_zarr(store)):
            assert obj.attrs["spatialdata_io_format_version"] == suffix
            table = obj.tables["table"]
            assert table.obs_names.tolist() == ["cell_007", "cell_2", "cell_10"]
            assert table.var_names.tolist() == ["GeneB", "Blank1", "GeneA"]
            assert table.obs["Cluster"].cat.categories.tolist() == ["007", "7"]
            assert isinstance(table.obs, pd.DataFrame)
            assert pd.isna(table.obs.loc["cell_2", "Cluster"])
            np.testing.assert_array_equal(table.obsm["spatial"], [[1, 1], [1, 2], [3, 1]])
            np.testing.assert_array_equal(table.obsm["X_umap"], [[4, 5, 6], [np.nan] * 3, [1, 2, 3]])
            np.testing.assert_array_equal(table.obs["Z_um"], [-1, 1, 3])
            assert set(obj.shapes) == {"cell_footprints", "cell_boundaries_z"}
            planes = obj.shapes["cell_boundaries_z"]
            assert planes["ZIndex"].tolist() == [-1, 1, 3, 1]
            assert planes["Z_um"].tolist() == [-0.5, 1.5, 3.5, 1.5]
            multipart = planes.geometry.iloc[0]
            assert isinstance(multipart, shapely.MultiPolygon)
            assert len(multipart.geoms) == 2
            assert len(multipart.geoms[0].interiors) == 1
            points = obj.points["transcripts"].compute()
            assert points["assigned"].tolist() == [True, True, True, True, False]
            assert points["cell_id"].tolist() == ["cell_007", "cell_007", "cell_007", "cell_10", "Region_-1"]
            image = obj.images["mosaic_image"]
            assert isinstance(image, DataArray)
            assert image.dims == ("c", "z", "y", "x")
            assert image.dtype == np.uint8
            np.testing.assert_array_equal(image.to_numpy().ravel(), np.arange(41, 77, dtype=np.uint8))
            transform = get_transformation(image, to_coordinate_system="global")
            assert not isinstance(transform, dict)
            matrix = transform.to_affine_matrix(("z", "y", "x"), ("z", "y", "x"))
            np.testing.assert_array_equal(matrix @ [0.5, 0.5, 0.5, 1.0], [-0.25, 0.25, 0.75, 1.0])
            joined = sd.match_table_to_element(obj, "cell_centroids")
            assert set(joined.obs_names) == set(table.obs_names)
            # Query only targets with three spatial axes. Slice polygons are XY shapes with depth annotations.
            centroids = sd.SpatialData(points={"cell_centroids": obj.points["cell_centroids"]}, tables={"table": table})
            query = centroids.query.bounding_box(
                axes=("x", "y", "z"),
                min_coordinate=np.array([0.0, 0.0, -2.0]),
                max_coordinate=np.array([2.0, 3.0, 0.0]),
                target_coordinate_system="global",
            )
            assert query.tables["table"].obs_names.tolist() == ["cell_007"]
