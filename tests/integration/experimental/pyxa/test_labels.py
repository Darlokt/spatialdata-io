"""Verify lazily derived Pyxa label geometry through the public reader and Zarr."""

from __future__ import annotations

import json
import tempfile
from typing import TYPE_CHECKING, Literal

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
from tests._assertions import json_object
from tests.integration.experimental.pyxa._fixtures import (
    append_invalid_plane,
    set_mixed_mosaic_units,
    write_export,
    write_mosaic,
)

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray
    from pytest_mock import MockerFixture
    from spatialdata import SpatialData

    from spatialdata_io.experimental.pyxa._layout import Element

_AXES = ("z", "y", "x")
_LABEL_IDS = {"cell_007": 1, "cell_10": 2, "cell_2": 3}
_BOWTIE = shapely.Polygon([(0, 0), (1, 1), (0, 1), (1, 0), (0, 0)])


def _label_array(data: SpatialData) -> DataArray:
    """Check the public label element and return its native scale."""
    assert set(data.labels) == {"cell_labels"}
    labels = data.labels["cell_labels"]
    if isinstance(labels, DataTree):
        labels = labels["scale0"].to_dataset()["image"]
    assert labels.dims == _AXES
    assert labels.dtype == np.dtype(np.uint32)
    return labels


def _assert_centroid_mapping(data: SpatialData) -> None:
    assert set(data.tables) == {"table"}
    table = data.tables["table"]
    assert table.obs_names.tolist() == ["cell_007", "cell_2", "cell_10"]
    assert table.obs["label_id"].tolist() == [1, 3, 2]
    assert table.obs["label_id"].dtype == np.dtype(np.uint32)
    assert table.obs["cell_id"].tolist() == table.obs_names.tolist()
    assert table.uns["spatialdata_attrs"]["region"] == "cell_centroids"
    assert table.uns["spatialdata_attrs"]["instance_key"] == "cell_id"


def _finest_oracle(path: Path, *, shape: tuple[int, int, int] = (5, 5, 7)) -> NDArray[np.uint32]:
    """Score each synthetic voxel with independent scalar polygon predicates."""
    rows = pq.read_table(path, columns=["cell_id", "ZIndex", "geometry"]).to_pydict()
    polygons = [
        (_LABEL_IDS[cell_id], plane, shapely.from_wkb(wkb)) for cell_id, plane, wkb in zip(*rows.values(), strict=True)
    ]
    expected = np.zeros(shape, dtype=np.uint32)
    for z, y, x in np.ndindex(expected.shape):
        point = shapely.Point(x, y)
        native_slab = z - 1
        expected[z, y, x] = max(
            (label for label, plane, polygon in polygons if plane == native_slab and polygon.covers(point)),
            default=0,
        )
    return expected


def _pyramid_scale(element: DataArray | DataTree, index: int) -> DataArray:
    assert isinstance(element, DataTree)
    assert list(element.children) == ["scale0", "scale1"]
    scale = element.children[f"scale{index}"]
    return scale.to_dataset()[next(iter(scale.data_vars))]


def _assert_registered_coarse_scales(data: SpatialData, expected: NDArray[np.uint32]) -> None:
    image = _pyramid_scale(data.images["mosaic_image"], 1)
    labels = _pyramid_scale(data.labels["cell_labels"], 1)
    assert image.dims == ("c", *_AXES)
    assert labels.dims == _AXES
    assert image.dtype == np.dtype(np.uint16)
    assert labels.dtype == np.dtype(np.uint32)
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
    for array in (image, labels):
        transform = get_transformation(array, "global")
        assert isinstance(transform, BaseTransformation)
        affine = transform.to_affine_matrix(_AXES, _AXES)
        assert_allclose(affine @ [0, 0, 0, 1], [-1.5, -0.25, -0.25, 1])
        assert_allclose(affine @ [3, 2, 4, 1], [4.5, 1.75, 3.75, 1])
        assert_allclose(affine @ [0.5, 0.5, 0.5, 1], [-0.5, 0.25, 0.25, 1])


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
        expected = _finest_oracle(geometry, shape=finest_shape)
        assert expected[3, 1, 1] == 3
        assert expected[3, 1, 3] == 3

        mocker.patch.object(_labels, "_CHUNKS", (2, 2, 3))
        tasks = mocker.Mock()
        with Callback(pretask=tasks):
            data = pyxa(
                root, elements=("cells", "mosaic_image", "cell_labels"), scale_factors=(2,), chunks=(1, 2, 2, 3)
            )
        tasks.assert_not_called()
        _assert_centroid_mapping(data)
        image = _pyramid_scale(data.images["mosaic_image"], 0)
        labels = _pyramid_scale(data.labels["cell_labels"], 0)
        assert image.data.chunks == ((1, 1), *labels.data.chunks)
        assert labels.data.chunks == ((2, 2, 2), (2, 2), (3, 3, 2))
        assert_array_equal(image.to_numpy(), np.arange(384, dtype=np.uint16).reshape((2, *finest_shape)))
        assert_array_equal(labels.to_numpy(), expected)
        _assert_registered_coarse_scales(data, expected)

        destination = tmp_path / "pyramid.zarr"
        data.write(destination)
        root.rename(tmp_path / "moved-input")
        restored = read_zarr(destination)
        _assert_centroid_mapping(restored)
        _assert_registered_coarse_scales(restored, expected)

    @pytest.mark.parametrize("label_only", [True, False])
    def test_pyramid_requires_extent_on_z_before_reading_cells(
        self, tmp_path: Path, mocker: MockerFixture, *, label_only: bool
    ) -> None:
        root = write_export(tmp_path / "input", split=True)
        header = root / "Region" / "mosaic" / "mosaic_3d.ome.zarr" / "scale0" / "image" / "zarr.json"
        metadata = json.loads(header.read_text())
        metadata["shape"] = [1, 1, 1, 5, 7]
        header.write_text(json.dumps(metadata))
        read_metadata = mocker.patch("spatialdata_io.experimental.pyxa._tables.read_metadata")
        name = "cell_labels" if label_only else "mosaic_image"
        with pytest.raises(ValueError, match=name):
            pyxa(root, elements=("cells", name), scale_factors=[2])
        read_metadata.assert_not_called()

    def test_exact_occupancy_and_combined_round_trip(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
    ) -> None:
        root = write_export(tmp_path / "input", split=True)
        set_mixed_mosaic_units(root / "Region/mosaic/mosaic_3d.ome.zarr")
        expected = _finest_oracle(root / "ag_output/segmentation_geometries_v1.parquet")
        destination = tmp_path / "combined.zarr"
        mocker.patch.object(_labels, "_CHUNKS", (2, 2, 3))

        cache = tmp_path / "cache"
        work = tmp_path / "work"
        cache.mkdir()
        work.mkdir()
        monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
        monkeypatch.setattr(tempfile, "tempdir", str(work))

        tasks = mocker.Mock()
        with Callback(pretask=tasks):
            data = pyxa(
                root,
                label_level=0,
                image_level=1,
                chunks=(1, 2, 2, 3),
                scale_factors=(),
                elements=("cells", "transcripts", "cell_labels", "cell_boundaries", "mosaic_image"),
                analysis=True,
            )
        tasks.assert_not_called()
        assert not list(cache.iterdir())
        assert not list(work.iterdir())

        _assert_centroid_mapping(data)
        labels = _label_array(data)
        assert labels.shape == (5, 5, 7)
        assert isinstance(labels.data, da.Array)
        assert labels.data.chunks == ((2, 2, 1), (2, 2, 1), (3, 3, 1))
        transformation = get_transformation(labels, "global")
        assert isinstance(transformation, BaseTransformation)
        affine = transformation.to_affine_matrix(_AXES, _AXES)
        assert_array_equal(affine @ [0.5, 0.5, 0.5, 1], [-1, 0, 0, 1])
        assert_array_equal(affine @ [2.5, 4.5, 6.5, 1], [1, 2, 3, 1])
        assert_array_equal(labels.to_numpy(), expected)
        assert set(data.points) == {"cell_centroids", "transcripts"}
        assert set(data.shapes) == {"cell_boundaries"}
        data.write(destination)
        assert not list(cache.iterdir())
        assert not list(work.iterdir())

        root.rename(tmp_path / "moved-input")
        saved = read_zarr(destination)
        assert json_object(saved.attrs, "spatialdata_io", "dataset") == {"assumed_micrometre_axes": ["y"]}
        labels = _label_array(saved)
        _assert_centroid_mapping(saved)
        assert_array_equal(labels.to_numpy(), expected)
        assert get_transformation(labels, "global") == transformation
        image = saved.images["mosaic_image"]
        assert isinstance(image, DataArray)
        assert image.dims == ("c", "z", "y", "x")
        assert image.shape == (1, 3, 3, 4)
        registered = get_transformation(image, "global")
        assert isinstance(registered, BaseTransformation)
        matrix = registered.to_affine_matrix(_AXES, _AXES)
        assert_array_equal(matrix @ [0.5, 0.5, 0.5, 1], [-0.25, 0.25, 0.75, 1])
        assert_array_equal(matrix @ [2.5, 1.5, 3.5, 1], [3.75, 1.25, 3.75, 1])
        assert image.isel(c=0, z=0, y=0, x=0).compute().item() == 41

    @pytest.mark.parametrize(
        ("products", "disk_staged"), [(("cell_boundaries", "cell_footprints"), False), (("cell_footprints",), True)]
    )
    def test_joint_read_uses_one_geometry_scan(
        self, tmp_path: Path, mocker: MockerFixture, products: tuple[Element, ...], *, disk_staged: bool
    ) -> None:
        """Share one source scan across products, retaining cells on planes outside the label grid."""
        root = write_export(tmp_path / "input")
        path = root / "segmentation_geometries_v1.parquet"
        planes = pq.read_table(path)
        # Only cell_10 has a plane wholly outside the selected mosaic depth.
        planes = planes.set_column(planes.schema.get_field_index("ZIndex"), "ZIndex", pa.array([-1, 1, 100, 1]))
        pq.write_table(planes, path, row_group_size=1)
        if disk_staged:
            mocker.patch("spatialdata_io.experimental.pyxa._footprints._IN_MEMORY_FOOTPRINT_ROWS", 0)
        expected_labels = _finest_oracle(path)
        expected_shapes = pyxa(root, elements=products).shapes

        scans = mocker.spy(pq.ParquetFile, "iter_batches")
        data = pyxa(root, elements=("cell_labels", *products))
        assert scans.call_count == 1
        labels = _label_array(data)
        assert_array_equal(labels.to_numpy(), expected_labels)
        assert data.shapes.keys() == expected_shapes.keys()
        for name, expected in expected_shapes.items():
            pd.testing.assert_frame_equal(data.shapes[name], expected)
            assert_array_equal(shapely.to_wkb(data.shapes[name].geometry), shapely.to_wkb(expected.geometry))
            assert get_transformation(data.shapes[name], "global") == get_transformation(expected, "global")

        scans.reset_mock()
        labels = _label_array(pyxa(root, elements=("cell_labels",)))
        assert scans.call_count == 1
        path.unlink()
        assert_array_equal(labels.to_numpy(), expected_labels)

    def test_invalid_plane_annotation_allows_label_only_retry(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """A field required for returned planes can be corrupt in otherwise usable label input."""
        root = write_export(tmp_path / "input")
        path = root / "segmentation_geometries_v1.parquet"
        planes = pq.read_table(path)
        planes = planes.set_column(planes.schema.get_field_index("ROI"), "ROI", pa.array(["R", "R", "R", ""]))
        pq.write_table(planes, path, row_group_size=1)
        mocker.patch("spatialdata_io.experimental.pyxa._geometry._BATCH_ROWS", 1)

        with pytest.raises(ReaderFormatError, match="invalid values in 'ROI'"):
            pyxa(root, elements=("cell_labels", "cell_boundaries"))

        expected_labels = _finest_oracle(path)
        labels = _label_array(pyxa(root, elements=("cell_labels",)))
        assert_array_equal(labels.to_numpy(), expected_labels)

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
        data = pyxa(root, elements=("cell_labels",))
        assert {key for _, key, _ in data.gen_elements()} == {"cell_labels"}
        labels = _label_array(data)
        assert isinstance(labels.data, da.Array)
        neighbourhood = np.s_[:2, :2, :3]
        expected = _finest_oracle(root / "ag_output" / "segmentation_geometries_v1.parquet")
        # Computing labels must also work without any mosaic or polygon files.
        root.rename(tmp_path / "moved-input")
        assert_array_equal(labels.data[neighbourhood].compute(scheduler="synchronous"), expected[neighbourhood])

    def test_empty_occupancy_keeps_the_complete_centroid_mapping(self, tmp_path: Path) -> None:
        root = write_export(tmp_path / "input")
        geometry = root / "segmentation_geometries_v1.parquet"
        table = pq.read_table(geometry)
        table = table.set_column(table.schema.get_field_index("ZIndex"), "ZIndex", pa.array([100, 101, 102, 103]))
        pq.write_table(table, geometry)
        data = pyxa(root, elements=("cell_labels", "cells"), label_level=1)
        _assert_centroid_mapping(data)
        labels = _label_array(data)
        assert labels.shape == (3, 3, 4)
        assert not labels.to_numpy().any()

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
            pyxa(root, elements=("cell_labels",), invalid_geometries=invalid_geometries)

    def test_duplicate_source_cell_plane_fails_before_voxel_tasks(self, tmp_path: Path) -> None:
        root = write_export(tmp_path / "input")
        geometry = root / "segmentation_geometries_v1.parquet"
        table = pq.read_table(geometry)
        pq.write_table(pa.concat_tables([table, table.slice(0, 1)]), geometry, row_group_size=1)
        with pytest.raises(ReaderFormatError, match="duplicate"):
            pyxa(root, elements=("cell_labels",), invalid_geometries="drop")

    @pytest.mark.parametrize("shapes", [(), ("cell_boundaries", "cell_footprints"), ("cell_footprints",)])
    def test_drop_excludes_the_whole_cell_and_resolves_rival_ownership(
        self, tmp_path: Path, mocker: MockerFixture, shapes: tuple[Element, ...]
    ) -> None:
        """A late invalid off-grid plane removes earlier slices of its cell from every product."""
        root = write_export(tmp_path / "input")
        geometry = root / "segmentation_geometries_v1.parquet"
        append_invalid_plane(geometry)
        mocker.patch("spatialdata_io.experimental.pyxa._geometry._BATCH_ROWS", 1)
        if shapes == ("cell_footprints",):
            mocker.patch("spatialdata_io.experimental.pyxa._footprints._IN_MEMORY_FOOTPRINT_ROWS", 0)

        metadata = root / "cell_metadata_v1.csv"
        header, ten, seven, two = metadata.read_text().splitlines()
        metadata.write_text(f"{header}\n{ten}\n{two}\n{seven}\n")
        data = pyxa(root, elements=("cells", "cell_labels", *shapes), invalid_geometries="drop")
        _assert_centroid_mapping(data)
        if "cell_footprints" in shapes:
            assert data.shapes["cell_footprints"].index.tolist() == ["cell_2", "cell_10"]
        if "cell_boundaries" in shapes:
            assert data.shapes["cell_boundaries"]["cell_id"].tolist() == ["cell_2", "cell_10"]

        labels = _label_array(data)
        assert labels.isel(z=0, y=0, x=5).compute().item() == 0
        assert labels.isel(z=2, y=1, x=2).compute().item() == 3
        assert labels[2, 0, 0].compute().item() == 3
        assert labels[4, 1, 6].compute().item() == 2
        assert set(np.unique(labels.to_numpy())) == {0, 2, 3}

    @pytest.mark.parametrize("reverse", [False, True])
    def test_overlap_uses_published_ids_across_batches(
        self, tmp_path: Path, mocker: MockerFixture, *, reverse: bool
    ) -> None:
        """The higher label wins on an edge, inside a polygon, and across a tile seam."""
        root = write_export(tmp_path / "input")
        path = root / "segmentation_geometries_v1.parquet"
        planes = pq.read_table(path).take([2, 1])  # cell_10 has label 2, cell_2 has label 3.
        planes = planes.set_column(planes.schema.get_field_index("ZIndex"), "ZIndex", pa.array([1, 1]))
        polygons = [shapely.box(0, 0, 4, 4), shapely.box(2, 1, 5, 3)]
        planes = planes.set_column(
            planes.schema.get_field_index("geometry"), "geometry", pa.array(shapely.to_wkb(polygons))
        )
        if reverse:
            planes = planes.take([1, 0])
        batch_size = 1 if reverse else 2
        pq.write_table(planes, path, row_group_size=batch_size)
        mocker.patch("spatialdata_io.experimental.pyxa._geometry._BATCH_ROWS", batch_size)
        mocker.patch.object(_labels, "_CHUNKS", (2, 2, 3))

        result = _label_array(pyxa(root, elements=("cell_labels",))).to_numpy()
        assert_array_equal(result[2, 2], [2, 2, 3, 3, 3, 3, 0])
        assert_array_equal(result, _finest_oracle(path))

    def test_projected_transcripts_survive_off_grid_drop(self, tmp_path: Path) -> None:
        root = write_export(tmp_path)
        metadata = root / "cell_metadata_v1.csv"
        fields = ["cell_id", "X_pixels", "Y_pixels", "Z_pixels", "X_um", "Y_um", "Z_um"]
        pd.read_csv(metadata)[fields].to_csv(metadata, index=False)
        path = root / "segmentation_geometries_v1.parquet"
        append_invalid_plane(path)
        pq.write_table(pq.read_table(path, columns=["cell_id", "ZIndex", "geometry"]), path)
        selected = pyxa(root, elements=("transcripts", "cell_labels"), invalid_geometries="drop")
        assert {key for _, key, _ in selected.gen_elements()} == {"transcripts", "cell_labels"}
        assert selected.points["transcripts"].compute()["cell_id"].tolist() == ["cell_007"] * 3 + [
            "cell_10",
            "Region_-1",
        ]
        assert set(np.unique(_label_array(selected).to_numpy())) == {0, 2, 3}
        footprints = pyxa(root, elements=["cell_footprints"], invalid_geometries="drop")
        assert footprints.shapes["cell_footprints"].index.tolist() == ["cell_2", "cell_10"]
        with pytest.raises(ReaderFormatError, match="Border"):
            pyxa(root, elements=["cell_boundaries"])

    def test_pandas_footer_preserves_plane_ordinals(self, tmp_path: Path, mocker: MockerFixture) -> None:
        root = write_export(tmp_path / "input")
        path = root / "segmentation_geometries_v1.parquet"
        append_invalid_plane(path, row=1)
        source = pq.read_table(path)
        frame = source.to_pandas(types_mapper=pd.ArrowDtype).set_index("cell_id")
        indexed = pa.Table.from_pandas(frame, preserve_index=True)
        pq.write_table(
            source.replace_schema_metadata({**(indexed.schema.metadata or {}), **(source.schema.metadata or {})}),
            path,
            row_group_size=1,
        )
        mocker.patch("spatialdata_io.experimental.pyxa._geometry._BATCH_ROWS", 2)
        data = pyxa(root, elements=["cell_boundaries"], invalid_geometries="drop")
        data.write(tmp_path / "out.zarr")
        for result in (data, read_zarr(tmp_path / "out.zarr")):
            planes = result.shapes["cell_boundaries"]
            assert planes.index.tolist() == [0, 2, 3]
            assert planes["cell_id"].tolist() == ["cell_007", "cell_10", "cell_007"]
            assert planes["ZIndex"].tolist() == [-1, 3, 1]
            assert planes.geometry.to_wkb().tolist() == [source["geometry"][j].as_py() for j in (0, 2, 3)]
