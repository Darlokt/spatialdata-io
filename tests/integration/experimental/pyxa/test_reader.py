"""Public Pyxa import, native physical registration, cell queries and persistence."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import shapely
import spatialdata as sd
from dask.callbacks import Callback
from scipy import sparse
from spatialdata.models import get_table_keys
from spatialdata.transformations import get_transformation
from xarray import DataArray

from spatialdata_io import __version__
from spatialdata_io.experimental import pyxa
from spatialdata_io.readers._utils.errors import ReaderFormatError
from tests._assertions import json_object
from tests.integration._coordinates import before_and_after, check_grid, check_mapping
from tests.integration._elements import check_all_products
from tests.integration.experimental.pyxa._fixtures import write_export, write_mosaic, write_planes

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata_io.experimental.pyxa._layout import Element
    from tests.integration._docstrings import RunDocstring


class TestPyxa:
    def test_missing_shard_target_raises_on_selected_pixels(self, tmp_path: Path) -> None:
        source = write_export(tmp_path, split=True)
        shard = source / "Region/mosaic/mosaic_3d.ome.zarr/scale0/image/c/0/0/0/0/0"
        shard.unlink()
        shard.symlink_to("missing")
        data = pyxa(source, elements=("mosaic_image",))
        image = data.images["mosaic_image"]
        assert isinstance(image, DataArray)
        with pytest.raises(ReaderFormatError, match="Zarr member"):
            image.isel(z=0, y=0, x=1).to_numpy()

    def test_duplicate_plane_identifies_geometry_once(self, tmp_path: Path) -> None:
        root = write_export(tmp_path)
        path = root / "segmentation_geometries_v1.parquet"
        plane = ("cell_007", 1, shapely.box(0, 0, 4, 4))
        write_planes(path, [plane, plane])
        with pytest.raises(ReaderFormatError, match="duplicate") as caught:
            pyxa(root, elements=("cell_footprints",))
        assert sum(str(path) in note for note in caught.value.__notes__) == 1
        assert any("v1" in note for note in caught.value.__notes__)

    def test_incomplete_label_calibration_identifies_metadata(self, tmp_path: Path) -> None:
        root = write_export(tmp_path)
        path = root / "cell_metadata_v1.csv"
        # A constant X axis cannot establish an independent pixel scale.
        path.write_text(path.read_text().replace("6,2,3,7,3,1,3", "2,2,3,7,1,1,3"))
        with pytest.raises(ReaderFormatError, match="incomplete centroid calibration") as caught:
            pyxa(root, elements=("cell_labels",))
        assert any(str(path) in note for note in caught.value.__notes__)
        assert all("segmentation_geometries" not in note for note in caught.value.__notes__)

    def test_minimal_export(self, tmp_path: Path) -> None:
        root = write_export(tmp_path, complete=False)
        metadata = root / "cell_metadata_v1.csv"
        header, ten, seven, two = metadata.read_text().splitlines()
        metadata.write_text(f"{header}\n{seven}\n{two}\n{ten}\n")
        data = pyxa(root)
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
        np.testing.assert_array_equal(table.obsm["spatial"], [[1, 1], [1, 2], [3, 1]])
        assert data.points["cell_centroids"].compute().index.tolist() == table.obs_names.tolist()
        np.testing.assert_array_equal(table.X.indptr, [0, 2, 2, 3])
        np.testing.assert_array_equal(table.X.indices, [0, 2, 1])
        np.testing.assert_array_equal(table.X.data, [2, 1, 1])

    def test_registered_query_and_round_trip(self, tmp_path: Path) -> None:
        root = write_export(tmp_path / "source")
        # Expression and the transcript vocabulary share the panel, including unobserved features.
        counts = root / "cell_by_gene_v1.csv"
        counts.write_text("GeneB,cell_id,Blank1,GeneA,unused\n2,cell_007,0,1,0\n0,cell_2,0,0,0\n0,cell_10,1,0,0\n")
        executed = []
        with Callback(pretask=lambda key, *_: executed.append(key)):
            data = pyxa(
                root,
                elements=("cells", "transcripts", "cell_boundaries", "cell_footprints", "mosaic_image"),
                analysis=True,
                image_level=1,
            )
        assert executed == []
        for obj in before_and_after(data, tmp_path / "region.zarr"):
            assert obj.attrs == {
                "spatialdata_io": {
                    "reader": "pyxa",
                    "package_version": __version__,
                    "format_version": "v1",
                    "dataset": {"assumed_micrometre_axes": ["z", "y", "x"]},
                }
            }
            table = obj.tables["table"]
            assert table.obs_names.tolist() == ["cell_007", "cell_2", "cell_10"]
            assert table.var_names.tolist() == ["GeneB", "Blank1", "GeneA", "unused"]
            assert isinstance(table.X, sparse.csr_array | sparse.csr_matrix)
            np.testing.assert_array_equal(table.X.indices, [0, 2, 1])
            assert table.obs["Cluster"].cat.categories.tolist() == ["007", "7"]
            assert isinstance(table.obs, pd.DataFrame)
            assert pd.isna(table.obs.loc["cell_2", "Cluster"])
            np.testing.assert_array_equal(table.obsm["spatial"], [[1, 1], [1, 2], [3, 1]])
            np.testing.assert_array_equal(table.obsm["X_umap"], [[4, 5, 6], [np.nan] * 3, [1, 2, 3]])
            np.testing.assert_array_equal(table.obs["Z_um"], [-1, 1, 3])
            assert set(obj.shapes) == {"cell_footprints", "cell_boundaries"}
            planes = obj.shapes["cell_boundaries"]
            assert planes["ZIndex"].tolist() == [-1, 1, 3, 1]
            assert planes["Z_um"].tolist() == [-0.5, 1.5, 3.5, 1.5]
            multipart = planes.geometry.iloc[0]
            assert isinstance(multipart, shapely.MultiPolygon)
            assert len(multipart.geoms) == 2
            assert len(multipart.geoms[0].interiors) == 1
            points = obj.points["transcripts"].compute()
            assert points["Gene"].cat.categories.tolist() == table.var_names.tolist()
            assert points["assigned"].tolist() == [True, True, True, True, False]
            assert points["cell_id"].tolist() == ["cell_007", "cell_007", "cell_007", "cell_10", "Region_-1"]
            image = obj.images["mosaic_image"]
            assert isinstance(image, DataArray)
            assert image.dims == ("c", "z", "y", "x")
            assert image.dtype == np.uint8
            np.testing.assert_array_equal(image.to_numpy().ravel(), np.arange(41, 77, dtype=np.uint8))
            # Level 1 declares its own ZYX centre (-0.25, 0.25, 0.75) and pitch (2, 1, 1).
            check_grid(image, "global", first=(0.75, 0.25, -0.25), spacing=(1, 1, 2))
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

    def test_complete_export_defaults_to_the_pair(self, tmp_path: Path) -> None:
        data = pyxa(write_export(tmp_path))
        assert {key for _, key, _ in data.gen_elements()} == {"table", "cell_centroids"}
        assert "Cluster" not in data.tables["table"].obs

    @pytest.mark.parametrize("element", ["cell_boundaries", "cell_footprints", "cell_labels"])
    def test_segmentation_without_counts(self, tmp_path: Path, element: Element) -> None:
        root = write_export(tmp_path)
        (root / "cell_by_gene_v1.csv").unlink()
        if element != "cell_labels":
            (root / "mosaic_3d.ome.zarr.zip").unlink()
        data = pyxa(root, elements=[element])
        assert {key for _, key, _ in data.gen_elements()} == {element}
        (root / "cell_metadata_v1.csv").unlink()
        with pytest.raises(FileNotFoundError) as caught:
            pyxa(root, elements=[element])
        assert caught.value.filename == str(root / "cell_metadata_v1.csv")

    def test_image_without_rna_and_instrument_revision(self, tmp_path: Path) -> None:
        root = write_export(tmp_path, split=True)
        for path in (root / "ag_output").glob("*_v1.*"):
            path.rename(path.with_name(path.name.replace("_v1.", "_v12.")))
        result = pyxa(root, elements=["cells", "mosaic_image"])
        assert json_object(result.attrs, "spatialdata_io")["format_version"] == "v12"
        (root / "ag_output").rename(tmp_path / "offline")
        data = pyxa(root, elements=["mosaic_image"])
        assert {key for _, key, _ in data.gen_elements()} == {"mosaic_image"}
        provenance = json_object(data.attrs, "spatialdata_io")
        assert "format_version" not in provenance
        assert provenance["reader"] == "pyxa"
        assert data.images["mosaic_image"].isel(c=0, z=0, y=0, x=1).compute().item() == 1

    def test_transcripts_use_only_population_ids_and_panel(self, tmp_path: Path) -> None:
        root = write_export(tmp_path)
        counts = root / "cell_by_gene_v1.csv"
        metadata = root / "cell_metadata_v1.csv"
        metadata.write_text("cell_id\nNA\n007\n")
        counts.write_text("GeneB,cell_id,Blank1,GeneA,unused\nbad,007,0,1,0\n0,NA,1,0,0\n")
        molecules = root / "cell_assigned_gene_v1.csv"
        molecules.write_text(molecules.read_text().replace("cell_007", "007").replace("cell_10", "NA"))
        data = pyxa(root, elements=["transcripts"])
        assert {key for _, key, _ in data.gen_elements()} == {"transcripts"}
        frame = data.points["transcripts"].compute()
        assert frame["Gene"].cat.categories.tolist() == ["GeneB", "Blank1", "GeneA", "unused"]
        assert frame["cell_id"].tolist() == ["007", "007", "007", "NA", "Region_-1"]
        metadata.write_text("cell_id\nNA\n008\n")
        with pytest.raises(ReaderFormatError, match="different count") as caught:
            pyxa(root, elements=["transcripts"])
        for path in (counts, metadata):
            assert sum(str(path) in note for note in caught.value.__notes__) == 1
        metadata.write_text("cell_id\n")
        with pytest.raises(ReaderFormatError, match="no cell metadata"):
            pyxa(root, elements=["transcripts"])

    def test_reserved_transcript_vocabulary(self, tmp_path: Path) -> None:
        root = write_export(tmp_path)
        counts = root / "cell_by_gene_v1.csv"
        header, *rows = counts.read_text().splitlines()
        counts.write_text(header + ",__UNKNOWN_CATEGORIES__\n" + "".join(row + ",0\n" for row in rows))
        tasks: list[object] = []
        with (
            Callback(pretask=lambda *args: tasks.append(args)),
            pytest.raises(ReaderFormatError, match="__UNKNOWN_CATEGORIES__") as error,
        ):
            pyxa(root, elements=("transcripts",))
        assert not tasks
        assert any(str(counts) in note for note in error.value.__notes__)

    def test_malformed_parquet_carries_selected_revision(self, tmp_path: Path) -> None:
        root = write_export(tmp_path)
        path = root / "segmentation_geometries_v1.parquet"
        path.write_bytes(b"truncated")
        with pytest.raises(pa.ArrowInvalid) as error:
            pyxa(root, elements=("cell_boundaries",))
        notes = "\n".join(error.value.__notes__)
        assert "segmentation geometries" in notes
        assert "v1" in notes
        assert str(path) in notes


def test_all_available_products(tmp_path: Path) -> None:
    root = tmp_path / "input"
    root.mkdir()
    write_export(root)
    expected = pyxa(
        root, elements=("cells", "transcripts", "cell_boundaries", "cell_footprints", "mosaic_image", "cell_labels")
    )
    stored = check_all_products("pyxa", root, tmp_path / "available.zarr", expected, format_version="v1")
    for result in (expected, stored):
        for raster in (result.images["mosaic_image"], result.labels["cell_labels"]):
            check_grid(raster, "global", first=(0, 0, -1), spacing=(0.5, 0.5, 1))
        # Cell 10 occupies plane 3 at (6, 2) in segmentation pixels and (3, 1, 3) in µm.
        table = result.tables["table"]
        assert isinstance(table.obs, pd.DataFrame)
        label = table.obs.loc["cell_10", "label_id"]
        assert result.labels["cell_labels"].data[4, 2, 6].compute() == label
        points = result.points["cell_centroids"]
        xyz = points.compute().loc[["cell_10"], ["x", "y", "z"]].to_numpy()
        check_mapping(get_transformation(points, "global"), xyz, [[3, 1, 3]])


def test_all_segmentation_without_mosaic(tmp_path: Path) -> None:
    write_export(tmp_path)
    (tmp_path / "mosaic_3d.ome.zarr.zip").unlink()
    result = pyxa(tmp_path, elements="all")
    for data in before_and_after(result, tmp_path / "segmentation.zarr"):
        assert not data.labels
        assert not data.images
        assert "dataset" not in json_object(data.attrs, "spatialdata_io")
        # Paired centroid columns give 0.5 µm per XY pixel and 1 µm per Z plane.
        for shapes in data.shapes.values():
            check_mapping(get_transformation(shapes, "global"), [[2, 4], [6, 2]], [[1, 2], [3, 1]])
        planes = data.shapes["cell_boundaries"]
        np.testing.assert_array_equal(planes["Z_um"], [-0.5, 1.5, 3.5, 1.5])
        np.testing.assert_array_equal(data.tables["table"].obsm["spatial"], [[1, 1], [1, 2], [3, 1]])
    with pytest.raises(ValueError, match="label_level"):
        pyxa(tmp_path, elements="all", label_level=0)
    (tmp_path / "cell_by_gene_v1.csv").rename(tmp_path / "cell_by_gene_v2.csv")
    with pytest.raises(ReaderFormatError, match="mixed versions"):
        pyxa(tmp_path, elements="all")


@pytest.mark.filterwarnings("error:pyxa.*missing mosaic units:UserWarning")
def test_all_image_only_with_declared_units(tmp_path: Path) -> None:
    mosaic = tmp_path / "mosaic_3d.ome.zarr"
    write_mosaic(mosaic, channels=("DAPI", "Cy3"), dtype=np.uint16)
    header = mosaic / "zarr.json"
    group = json.loads(header.read_text())
    for axis in group["attributes"]["ome"]["multiscales"][0]["axes"][2:]:
        axis["unit"] = "micrometer"
    header.write_text(json.dumps(group))
    with pytest.raises(ValueError, match="label_level"):
        pyxa(tmp_path, elements="all", label_level=0)
    result = pyxa(tmp_path, elements="all")
    for data in before_and_after(result, tmp_path / "image.zarr"):
        assert [key for _, key, _ in data.gen_elements()] == ["mosaic_image"]
        assert data.attrs == {"spatialdata_io": {"reader": "pyxa", "package_version": __version__}}
        image = data.images["mosaic_image"]
        assert isinstance(image, DataArray)
        assert image.c.to_numpy().tolist() == ["DAPI", "Cy3"]
        np.testing.assert_array_equal(image[:, 4, 1, 3].to_numpy(), [150, 325])


def test_all_segmentation_only(tmp_path: Path) -> None:
    write_export(tmp_path)
    for name in ("cell_assigned_gene_v1.csv", "cell_by_gene_v1.csv", "mosaic_3d.ome.zarr.zip"):
        (tmp_path / name).unlink()

    result = pyxa(tmp_path, elements="all")
    assert {key for _, key, _ in result.gen_elements()} == {"cell_boundaries", "cell_footprints"}


def test_docstring_pyxa(tmp_path: Path, run_docstring: RunDocstring) -> None:
    write_export(tmp_path / "region")
    with pytest.warns(UserWarning, match="missing mosaic units"):
        run_docstring(pyxa)


def test_all_requires_products_for_explicit_options(tmp_path: Path) -> None:
    root = write_export(tmp_path, complete=False)
    with pytest.raises(ValueError, match="mosaic"):
        pyxa(root, elements="all", image_level=0)
    with pytest.raises(ValueError, match="mosaic"):
        pyxa(root, elements="all", chunks=2)
    with pytest.raises(ValueError, match="mosaic"):
        pyxa(root, elements="all", scale_factors=())
    with pytest.raises(ValueError, match="segmentation"):
        pyxa(root, elements="all", invalid_geometries="drop")
    with pytest.raises(FileNotFoundError) as caught:
        pyxa(root, elements="all", analysis=True)
    assert caught.value.filename == str(root / "pyxa_studio_v1.csv")


def test_all_requires_count_panel_for_present_transcripts(tmp_path: Path) -> None:
    root = write_export(tmp_path)
    counts = root / "cell_by_gene_v1.csv"
    counts.unlink()
    with pytest.raises(FileNotFoundError) as caught:
        pyxa(root, elements="all")
    assert caught.value.filename == str(counts)


def test_all_metadata_alone_has_no_product(tmp_path: Path) -> None:
    (tmp_path / "cell_metadata_v1.csv").touch()
    with pytest.raises(ReaderFormatError, match="no available elements"):
        pyxa(tmp_path, elements="all")
