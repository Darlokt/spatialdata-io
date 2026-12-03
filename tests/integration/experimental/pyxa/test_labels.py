"""Verify lazily derived Pyxa label geometry through the public reader and Zarr."""

from __future__ import annotations

import json
import tempfile
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import dask
import dask.array as da
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import shapely
from dask.callbacks import Callback
from numpy.testing import assert_allclose, assert_array_equal
from spatialdata import read_zarr
from spatialdata.transformations import BaseTransformation, get_transformation
from xarray import DataArray, DataTree

from spatialdata_io.experimental import pyxa
from spatialdata_io.experimental.pyxa import _labels
from spatialdata_io.readers._utils.errors import ReaderFormatError
from tests.integration.experimental.pyxa._fixtures import write_export, write_mosaic

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray
    from pytest_mock import MockerFixture
    from spatialdata import SpatialData

_AXES = ("z", "y", "x")
_LABEL_IDS = {"cell_007": 1, "cell_10": 2, "cell_2": 3}
_BOWTIE = shapely.Polygon([(0, 0), (1, 1), (0, 1), (1, 0), (0, 0)])


@pytest.fixture
def pyxa_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


def _label_arrays(data: SpatialData) -> tuple[DataArray, DataArray]:
    assert set(data.labels) == {"cell_labels", "cell_label_ambiguity"}
    labels, ambiguity = data.labels["cell_labels"], data.labels["cell_label_ambiguity"]
    assert isinstance(labels, DataArray)
    assert isinstance(ambiguity, DataArray)
    assert labels.dims == ambiguity.dims == _AXES
    assert labels.dtype == np.dtype(np.uint32)
    assert ambiguity.dtype == np.dtype(np.bool_)
    return labels, ambiguity


def _assert_centroid_mapping(data: SpatialData) -> None:
    assert set(data.tables) == {"table"}
    table = data.tables["table"]
    assert table.obs_names.tolist() == ["cell_007", "cell_2", "cell_10"]
    assert table.obs["label_id"].tolist() == [1, 3, 2]
    assert table.obs["label_id"].dtype == np.dtype(np.uint32)
    assert table.obs["cell_id"].tolist() == table.obs_names.tolist()
    assert "present" not in table.obs
    assert "dropped_invalid" not in table.obs
    assert "pyxa_label_ambiguous_voxels" not in data.attrs
    assert table.uns["spatialdata_attrs"]["region"] == "cell_centroids"
    assert table.uns["spatialdata_attrs"]["instance_key"] == "cell_id"


def _finest_oracle(
    path: Path, *, shape: tuple[int, int, int] = (5, 5, 7)
) -> tuple[NDArray[np.uint32], NDArray[np.bool_]]:
    """Score each synthetic voxel with independent scalar polygon predicates."""
    rows = pq.read_table(path, columns=["cell_id", "ZIndex", "geometry"]).to_pydict()
    polygons = [
        (_LABEL_IDS[cell_id], plane, shapely.from_wkb(wkb)) for cell_id, plane, wkb in zip(*rows.values(), strict=True)
    ]
    expected = np.zeros(shape, dtype=np.uint32)
    conflicts = np.zeros(expected.shape, dtype=np.bool_)
    for z, y, x in np.ndindex(expected.shape):
        point = shapely.Point(x, y)
        native_slab = z - 1
        inside = [label for label, plane, polygon in polygons if plane == native_slab and polygon.contains(point)]
        touching = [label for label, plane, polygon in polygons if plane == native_slab and polygon.touches(point)]
        eligible = inside or touching
        if len(eligible) == 1:
            expected[z, y, x] = eligible[0]
        conflicts[z, y, x] = len(eligible) > 1
    return expected, conflicts


def _sha256(values: NDArray[np.uint32] | NDArray[np.bool_]) -> str:
    return sha256(values.tobytes(order="C")).hexdigest()


def _pyramid_scale(element: DataArray | DataTree, index: int) -> DataArray:
    assert isinstance(element, DataTree)
    assert list(element.children) == ["scale0", "scale1"]
    scale = element.children[f"scale{index}"]
    return scale.to_dataset()[next(iter(scale.data_vars))]


def _assert_registered_coarse_scales(
    data: SpatialData, expected: NDArray[np.uint32], conflicts: NDArray[np.bool_]
) -> None:
    image = _pyramid_scale(data.images["mosaic_image"], 1)
    labels = _pyramid_scale(data.labels["cell_labels"], 1)
    ambiguity = _pyramid_scale(data.labels["cell_label_ambiguity"], 1)
    assert image.dims == ("c", *_AXES)
    assert labels.dims == ambiguity.dims == _AXES
    assert image.dtype == np.dtype(np.uint16)
    assert labels.dtype == np.dtype(np.uint32)
    assert ambiguity.dtype == np.dtype(np.bool_)
    assert image.c.to_numpy().tolist() == ["Cy3", "DAPI"]
    # Each output voxel covers an aligned 2 by 2 by 2 block in the native ramp.
    means = np.array(
        [
            [[20, 22, 24, 26], [36, 38, 40, 42]],
            [[84, 86, 88, 90], [100, 102, 104, 106]],
            [[148, 150, 152, 154], [164, 166, 168, 170]],
        ],
        dtype=np.uint16,
    )
    assert_array_equal(image.to_numpy(), np.stack([means, means + 192]))
    nearest = np.ix_([1, 3, 5], [1, 3], [1, 3, 5, 7])
    assert_array_equal(labels.to_numpy(), expected[nearest])
    assert_array_equal(ambiguity.to_numpy(), conflicts[nearest])
    for array in (image, labels, ambiguity):
        transform = get_transformation(array, "global")
        assert isinstance(transform, BaseTransformation)
        affine = transform.to_affine_matrix(_AXES, _AXES)
        assert_allclose(affine @ [0, 0, 0, 1], [-1.5, -0.25, -0.25, 1])
        assert_allclose(affine @ [3, 2, 4, 1], [4.5, 1.75, 3.75, 1])
        assert_allclose(affine @ [0.5, 0.5, 0.5, 1], [-0.5, 0.25, 0.25, 1])


@pytest.mark.usefixtures("pyxa_cache")
class TestPyxaLabels:
    def test_pyramids_sample_the_registered_volume_and_round_trip(self, tmp_path: Path, mocker: MockerFixture) -> None:
        root = write_export(tmp_path / "input", split=True)
        finest_shape = (6, 4, 8)
        write_mosaic(
            root / "Region/mosaic/mosaic_3d.ome.zarr",
            channels=("Cy3", "DAPI"),
            dtype=np.uint16,
            finest_shape=finest_shape,
        )
        geometry = root / "ag_output/segmentation_geometries_v1.parquet"
        planes = pq.read_table(geometry)
        planes = planes.set_column(planes.schema.get_field_index("ZIndex"), "ZIndex", pa.array([-1, 2, 3, 2]))
        # Put overlap and exclusive territory on the Z/Y/X samples selected at scale1.
        wkb = [*planes["geometry"].to_pylist()[:-1], shapely.to_wkb(shapely.box(0.25, 0, 2.5, 4))]
        planes = planes.set_column(planes.schema.get_field_index("geometry"), "geometry", pa.array(wkb))
        pq.write_table(planes, geometry)
        expected, conflicts = _finest_oracle(geometry, shape=finest_shape)
        assert conflicts[3, 1, 1]
        assert expected[3, 1, 3] == 3

        mocker.patch.object(_labels, "_CHUNKS", (2, 2, 3))
        tasks = mocker.Mock()
        with Callback(pretask=tasks):
            data = pyxa(root, image_level=0, label_level=0, scale_factors=(2,))
        tasks.assert_not_called()
        _assert_centroid_mapping(data)
        image = _pyramid_scale(data.images["mosaic_image"], 0)
        labels = _pyramid_scale(data.labels["cell_labels"], 0)
        ambiguity = _pyramid_scale(data.labels["cell_label_ambiguity"], 0)
        assert image.data.chunks == ((1, 1), (2, 2, 2), (2, 2), (2, 2, 2, 2))
        assert labels.data.chunks == ambiguity.data.chunks == ((2, 2, 2), (2, 2), (3, 3, 2))
        assert_array_equal(image.to_numpy(), np.arange(384, dtype=np.uint16).reshape((2, *finest_shape)))
        assert_array_equal(labels.to_numpy(), expected)
        assert_array_equal(ambiguity.to_numpy(), conflicts)
        _assert_registered_coarse_scales(data, expected, conflicts)

        destination = tmp_path / "pyramid.zarr"
        data.write(destination)
        root.rename(tmp_path / "moved-input")
        restored = read_zarr(destination)
        _assert_centroid_mapping(restored)
        _assert_registered_coarse_scales(restored, expected, conflicts)

    @pytest.mark.parametrize("label_only", [True, False])
    def test_pyramid_requires_extent_on_z_before_reading_cells(
        self, tmp_path: Path, mocker: MockerFixture, *, label_only: bool
    ) -> None:
        root = write_export(tmp_path / "input", split=True)
        header = root / "Region" / "mosaic" / "mosaic_3d.ome.zarr" / "scale0" / "image" / "zarr.json"
        metadata = json.loads(header.read_text())
        metadata["shape"] = [1, 1, 1, 5, 7]
        header.write_text(json.dumps(metadata))
        read_cells = mocker.patch("spatialdata_io.experimental.pyxa._reader.read_cells")
        name = "cell_labels" if label_only else "mosaic_image"
        with pytest.raises(ValueError, match=name):
            pyxa(root, image_level=None if label_only else 0, label_level=0 if label_only else None, scale_factors=[2])
        read_cells.assert_not_called()

    def test_exact_occupancy_and_combined_round_trip(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
    ) -> None:
        root = write_export(tmp_path / "input", split=True)
        parquet = root / "ag_output" / "segmentation_geometries_v1.parquet"
        expected, conflicts = _finest_oracle(parquet)
        destination = tmp_path / "combined.zarr"
        mocker.patch.object(_labels, "_CHUNKS", (2, 2, 3))

        with tempfile.TemporaryDirectory(dir=tmp_path) as cache, monkeypatch.context() as environment:
            environment.setenv("XDG_CACHE_HOME", cache)
            with tempfile.TemporaryDirectory(dir=tmp_path) as work, monkeypatch.context() as temporary:
                temporary.setenv("TMPDIR", work)
                temporary.setattr(tempfile, "tempdir", work)
                tasks = mocker.Mock()
                with Callback(pretask=tasks):
                    data = pyxa(
                        root,
                        label_level=0,
                        image_level=1,
                        boundaries="planes",
                        include_transcripts=True,
                        include_studio=True,
                    )
                tasks.assert_not_called()
            assert not Path(work).exists()
            assert not destination.exists()
            _assert_centroid_mapping(data)
            labels, ambiguity = _label_arrays(data)
            assert labels.shape == (5, 5, 7)
            assert isinstance(labels.data, da.Array)
            assert isinstance(ambiguity.data, da.Array)
            assert labels.data.chunks == ambiguity.data.chunks == ((2, 2, 1), (2, 2, 1), (3, 3, 1))
            transformation = get_transformation(labels, "global")
            assert isinstance(transformation, BaseTransformation)
            assert transformation == get_transformation(ambiguity, "global")
            affine = transformation.to_affine_matrix(_AXES, _AXES)
            assert_array_equal(affine @ [0.5, 0.5, 0.5, 1], [-1, 0, 0, 1])
            assert_array_equal(affine @ [2.5, 4.5, 6.5, 1], [1, 2, 3, 1])
            actual, mask = dask.compute(labels.data, ambiguity.data)
            assert_array_equal(actual, expected)
            assert_array_equal(mask, conflicts)
            assert set(data.points) == {"cell_centroids", "transcripts"}
            assert set(data.shapes) == {"cell_boundaries_z"}
            data.write(destination)

        assert not Path(cache).exists()
        root.rename(tmp_path / "moved-input")
        saved = read_zarr(destination)
        labels, ambiguity = _label_arrays(saved)
        _assert_centroid_mapping(saved)
        assert_array_equal(labels.to_numpy(), expected)
        assert_array_equal(ambiguity.to_numpy(), conflicts)
        assert get_transformation(labels, "global") == transformation
        image = saved.images["mosaic_image"]
        assert isinstance(image, DataArray)
        assert image.dims == ("c", "z", "y", "x")
        assert image.shape == (1, 3, 3, 4)
        assert image.isel(c=0, z=0, y=0, x=0).compute().item() == 41

    @pytest.mark.parametrize(
        ("boundaries", "disk_staged"), [("both", False), ("footprints", False), ("footprints", True)]
    )
    def test_joint_read_uses_one_geometry_scan(
        self, tmp_path: Path, mocker: MockerFixture, boundaries: Literal["both", "footprints"], *, disk_staged: bool
    ) -> None:
        """Share a cold scan across products, retaining cells on planes outside the label grid."""
        root = write_export(tmp_path / "input")
        path = root / "segmentation_geometries_v1.parquet"
        planes = pq.read_table(path)
        # Only cell_10 has a plane wholly outside the selected mosaic depth.
        planes = planes.set_column(planes.schema.get_field_index("ZIndex"), "ZIndex", pa.array([-1, 1, 100, 1]))
        pq.write_table(planes, path, row_group_size=1)
        if disk_staged:
            mocker.patch("spatialdata_io.experimental.pyxa._geometry._IN_MEMORY_FOOTPRINT_ROWS", 0)
        expected_labels, expected_ambiguity = _finest_oracle(path)
        expected_shapes = pyxa(root, boundaries=boundaries).shapes

        scans = mocker.spy(pq.ParquetFile, "iter_batches")
        for _ in range(2):  # Cold build, then reuse the published index.
            scans.reset_mock()
            data = pyxa(root, label_level=0, boundaries=boundaries)
            assert scans.call_count == 1
            labels, ambiguity = _label_arrays(data)
            actual_labels, actual_ambiguity = dask.compute(labels.data, ambiguity.data)
            assert_array_equal(actual_labels, expected_labels)
            assert_array_equal(actual_ambiguity, expected_ambiguity)
            assert data.shapes.keys() == expected_shapes.keys()
            for name, expected in expected_shapes.items():
                pd.testing.assert_frame_equal(data.shapes[name], expected)
                assert_array_equal(shapely.to_wkb(data.shapes[name].geometry), shapely.to_wkb(expected.geometry))
                assert get_transformation(data.shapes[name], "global") == get_transformation(expected, "global")

        scans.reset_mock()
        pyxa(root, label_level=0)
        scans.assert_not_called()

    def test_invalid_plane_annotation_allows_label_only_retry(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """A field required for returned planes can be corrupt in otherwise usable label input."""
        root = write_export(tmp_path / "input")
        path = root / "segmentation_geometries_v1.parquet"
        planes = pq.read_table(path)
        planes = planes.set_column(planes.schema.get_field_index("ROI"), "ROI", pa.array(["R", "R", "R", ""]))
        pq.write_table(planes, path, row_group_size=1)
        mocker.patch("spatialdata_io.experimental.pyxa._geometry._BATCH_ROWS", 1)

        with pytest.raises(ReaderFormatError, match="invalid values in 'ROI'"):
            pyxa(root, label_level=0, boundaries="planes")

        expected_labels, expected_ambiguity = _finest_oracle(path)
        labels, ambiguity = _label_arrays(pyxa(root, label_level=0))
        assert_array_equal(labels.to_numpy(), expected_labels)
        assert_array_equal(ambiguity.to_numpy(), expected_ambiguity)

    def test_label_only_reads_grid_metadata_with_no_pixel_reads(self, tmp_path: Path, mocker: MockerFixture) -> None:
        root = write_export(tmp_path / "input", split=True)
        mosaic = root / "Region" / "mosaic" / "mosaic_3d.ome.zarr"
        write_mosaic(mosaic, dtype=np.float32)
        group_file = mosaic / "zarr.json"
        group_metadata = json.loads(group_file.read_text())
        del group_metadata["attributes"]["ome"]["omero"]
        group_file.write_text(json.dumps(group_metadata))
        pixels = [chunk for chunk in (mosaic / "scale0" / "image" / "c").rglob("*") if chunk.is_file()]
        assert pixels
        for chunk in pixels:
            chunk.write_bytes(b"corrupt image pixels")

        assert "label_id" not in pyxa(root).tables["table"].obs
        mocker.patch.object(_labels, "_CHUNKS", (2, 2, 3))
        data = pyxa(root, label_level=0)
        _assert_centroid_mapping(data)
        assert not data.images
        labels, ambiguity = _label_arrays(data)
        assert isinstance(labels.data, da.Array)
        assert isinstance(ambiguity.data, da.Array)
        neighbourhood = np.s_[:2, :2, :3]
        expected, conflicts = _finest_oracle(root / "ag_output" / "segmentation_geometries_v1.parquet")
        slabs = mocker.spy(_labels, "_sample_slab")
        label_block, ambiguity_block = dask.compute(
            labels.data[neighbourhood], ambiguity.data[neighbourhood], scheduler="synchronous"
        )
        assert_array_equal(label_block, expected[neighbourhood])
        assert_array_equal(ambiguity_block, conflicts[neighbourhood])
        assert slabs.call_count == 2

    @pytest.mark.parametrize("required", ["cell_by_gene", "cell_metadata"])
    def test_label_selection_still_requires_both_cell_files(self, tmp_path: Path, required: str) -> None:
        root = write_export(tmp_path / "input")
        (root / f"{required}_v1.csv").unlink()
        with pytest.raises(FileNotFoundError, match=required):
            pyxa(root, label_level=0)

    def test_empty_occupancy_keeps_the_complete_centroid_mapping(self, tmp_path: Path) -> None:
        root = write_export(tmp_path / "input")
        geometry = root / "segmentation_geometries_v1.parquet"
        table = pq.read_table(geometry)
        table = table.set_column(table.schema.get_field_index("ZIndex"), "ZIndex", pa.array([100, 101, 102, 103]))
        pq.write_table(table, geometry)
        data = pyxa(root, label_level=1)
        _assert_centroid_mapping(data)
        for array in _label_arrays(data):
            assert array.shape == (3, 3, 4)
            assert not array.to_numpy().any()

    @pytest.mark.parametrize("invalid_geometries", ["keep", "raise"])
    def test_label_selection_rejects_invalid_polygons_unless_dropped(
        self, tmp_path: Path, invalid_geometries: Literal["keep", "raise"]
    ) -> None:
        root = write_export(tmp_path / "input")
        geometry = root / "segmentation_geometries_v1.parquet"
        table = pq.read_table(geometry)
        values = [*table["geometry"].to_pylist()[:-1], shapely.to_wkb(_BOWTIE)]
        table = table.set_column(table.schema.get_field_index("geometry"), "geometry", pa.array(values))
        pq.write_table(table, geometry, row_group_size=1)
        with pytest.raises(ReaderFormatError, match="invalid"):
            pyxa(root, label_level=0, invalid_geometries=invalid_geometries)

    def test_duplicate_source_cell_plane_fails_before_voxel_tasks(self, tmp_path: Path) -> None:
        root = write_export(tmp_path / "input")
        geometry = root / "segmentation_geometries_v1.parquet"
        table = pq.read_table(geometry)
        pq.write_table(pa.concat_tables([table, table.slice(0, 1)]), geometry, row_group_size=1)
        with pytest.raises(ReaderFormatError, match="duplicate"):
            pyxa(root, label_level=0, invalid_geometries="drop")

    @pytest.mark.parametrize("boundaries", ["none", "both", "footprints"])
    def test_drop_excludes_the_whole_cell_and_resolves_rival_ownership(
        self, tmp_path: Path, mocker: MockerFixture, boundaries: Literal["none", "both", "footprints"]
    ) -> None:
        """A late invalid off-grid plane removes earlier slices of its cell from every product."""
        root = write_export(tmp_path / "input")
        geometry = root / "segmentation_geometries_v1.parquet"
        table = pq.read_table(geometry)
        last = table.slice(0, 1)
        last = last.set_column(last.schema.get_field_index("ZIndex"), "ZIndex", pa.array([100]))
        last = last.set_column(last.schema.get_field_index("geometry"), "geometry", pa.array([shapely.to_wkb(_BOWTIE)]))
        pq.write_table(pa.concat_tables([table, last]), geometry, row_group_size=1)
        mocker.patch("spatialdata_io.experimental.pyxa._geometry._BATCH_ROWS", 1)
        if boundaries == "footprints":
            mocker.patch("spatialdata_io.experimental.pyxa._geometry._IN_MEMORY_FOOTPRINT_ROWS", 0)

        data = pyxa(root, label_level=0, boundaries=boundaries, invalid_geometries="drop")
        _assert_centroid_mapping(data)
        if boundaries != "none":
            assert data.shapes["cell_footprints"].index.tolist() == ["cell_2", "cell_10"]
        if boundaries == "both":
            assert data.shapes["cell_boundaries_z"]["cell_id"].tolist() == ["cell_2", "cell_10"]

        labels, mask = _label_arrays(data)
        assert labels.isel(z=0, y=0, x=5).compute().item() == 0
        assert labels.isel(z=2, y=1, x=2).compute().item() == 3
        assert not mask.isel(z=2, y=1, x=2).compute().item()
        assert set(np.unique(labels.to_numpy())) == {0, 2, 3}

    @pytest.mark.data
    def test_manufacturer_crop_conflict_and_coarse_missing_cells(
        self, require_test_dataset: Callable[[str], Path]
    ) -> None:
        source = require_test_dataset("pyxa_xsmall")
        data = pyxa(source, label_level=0)
        labels, ambiguity = _label_arrays(data)
        finest, conflicts = dask.compute(labels.data, ambiguity.data)
        assert finest.shape == (200, 217, 218)
        assert conflicts[12, 35, 27]
        assert finest[12, 35, 27] == 0
        assert np.count_nonzero(conflicts) == 3_557
        assert _sha256(finest.astype("<u4")) == "21fb2aff60945709e353b25fd02a788bd8dcc294823767d1e6669d8cf675b42c"
        assert _sha256(conflicts) == "5050e6e7fbaa3fd81a56eae54b8e57f72456eec34d966609cb97e710a4f32373"

        data = pyxa(source, label_level=4)
        table = data.tables["table"]
        observations = table.obs
        assert isinstance(observations, pd.DataFrame)
        assert table.n_obs == 187
        assert observations["label_id"].dtype == np.dtype(np.uint32)
        assert_array_equal(observations.sort_index()["label_id"], np.arange(1, 188, dtype=np.uint32))
        assert set(data.tables) == {"table"}
        labels, ambiguity = _label_arrays(data)
        coarsest, conflicts = dask.compute(labels.data, ambiguity.data)
        assert coarsest.shape == (12, 14, 13)
        assert not conflicts.any()
        missing = observations.loc[~observations["label_id"].isin(np.unique(coarsest))]
        assert sorted(missing.index) == ["Region_4819", "Region_4841"]
        assert _sha256(coarsest.astype("<u4")) == "176211808fa51ed997e7fb3eb406d801cb60c21c36f2a8b79daf8451bd9b145b"
        assert _sha256(conflicts) == "adcf79dba3e6d9ac76c96b454a6a6ac3330831c154d506c0ad3ddf520a4a8538"
