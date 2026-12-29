"""Public seqFISH selections, registration, independent ROI identity and real conversions."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import pytest
import shapely
import tifffile
from dask.callbacks import Callback
from numpy.testing import assert_array_equal
from scipy import sparse
from spatialdata import read_zarr
from spatialdata.models import get_table_keys
from spatialdata.transformations import Identity, get_transformation
from xarray import DataArray, DataTree

from spatialdata_io import seqfish
from spatialdata_io._cli.commands.seqfish import seqfish_command
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.image.tiff import read as tiff_dask
from spatialdata_io.readers.seqfish._layout import DEFAULT_ELEMENTS, Element
from tests._assertions import json_object
from tests.integration._coordinates import check_grid, check_mapping
from tests.integration._elements import check_all_products
from tests.integration.readers.seqfish._fixtures import invalidate_first_cell, write_dataset

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner
    from pytest_mock import MockerFixture
    from spatialdata import SpatialData

    from tests.integration._docstrings import RunDocstring

_ALL: tuple[Element, ...] = (*DEFAULT_ELEMENTS, "cell_circles")


def _check_roi(data: SpatialData, name: str, frame: str, index: int) -> None:
    # DAPI declares 500 nm per column and 0.25 µm per row. GeoJSON uses integer pixel centres.
    for raster in (data.images[f"dapi_image_{name}"], data.labels[f"cell_labels_{name}"]):
        check_grid(raster, frame, first=(0, 0), spacing=(0.5, 0.25))
    boundaries = data.shapes[f"cell_boundaries_{name}"]
    corners = np.asarray(boundaries.geometry.loc[9].bounds).reshape(2, 2)
    assert_array_equal(corners, [[2, 1], [4, 3]])
    boundary_transform = get_transformation(boundaries, to_coordinate_system=frame)
    assert not isinstance(boundary_transform, dict)
    check_mapping(boundary_transform, corners, [[1, 0.25], [2, 0.75]])
    table = data.tables[f"table_{name}"]
    assert table.uns["spatialdata_io_positions"]["coordinates"]["spatial"]["frame"] == frame
    assert_array_equal(table.obsm["spatial"], [[1.5, 0.5], [4.5, 1.25]])
    points = data.points[f"transcripts_{name}"]
    events = points.compute()
    assert events["cell"].tolist() == [9] * (3 + index) + [2 + index] * 5 + [0]
    xy = events[["x", "y"]].to_numpy()
    point_transform = get_transformation(points, to_coordinate_system=frame)
    assert not isinstance(point_transform, dict)
    check_mapping(point_transform, xy[[0, -2, -1]], [[0.9, 0.5], [4.5, 1.25], [0, 0]])
    labels = data.labels[f"cell_labels_{name}"]
    transform = get_transformation(labels, to_coordinate_system=frame)
    assert not isinstance(transform, dict)
    matrix = transform.inverse().to_affine_matrix(("x", "y"), ("x", "y"))
    x, y = np.floor(xy @ matrix[:2, :2].T + matrix[:2, 2]).astype(np.intp).T
    assert_array_equal(labels.data.compute()[y, x], events["cell"])
    assert events["name"].cat.categories.tolist() == table.var_names.tolist() == ["GeneB", "GeneA", "Zero"]


class TestSeqfish:
    def test_independent_rois(self, tmp_path: Path, mocker: MockerFixture) -> None:
        root = write_dataset(tmp_path, ("global", "Roi 1"))
        tasks = mocker.Mock()
        with pytest.warns(UserWarning, match="ROI file prefix"), Callback(pretask=tasks):
            result = seqfish(root)
        tasks.assert_not_called()
        provenance = json_object(result.attrs, "spatialdata_io")
        assert provenance["reader"] == "seqfish"
        assert "format_version" not in provenance
        assert list(result.tables) == ["table_Roi_1", "table_global"]
        assert list(result.shapes) == ["cell_boundaries_Roi_1", "cell_boundaries_global"]
        store = tmp_path / "regions.zarr"
        result.write(store)
        stored = read_zarr(store)
        assert stored.attrs == result.attrs
        for n, name in enumerate(("global", "Roi_1")):
            frame = f"roi_{name}"
            table = result.tables[f"table_{name}"]
            image = result.images[f"dapi_image_{name}"]
            labels = result.labels[f"cell_labels_{name}"]
            shapes = result.shapes[f"cell_boundaries_{name}"]
            for data in (result, stored):
                _check_roi(data, name, frame, n)
            assert isinstance(image, DataArray)
            assert isinstance(labels, DataArray)
            assert image.dims == ("c", "y", "x")
            assert labels.dims == ("y", "x")
            assert image.coords["c"].to_numpy().tolist() == ["DAPI"]
            assert_array_equal(image.data.compute(), np.arange(96, dtype=np.uint16).reshape(1, 8, 12) + n)
            assert image.dtype == labels.dtype == np.dtype(np.uint16)
            assert get_table_keys(table) == (f"cell_labels_{name}", "region", "instance_id")
            assert table.obs["instance_id"].tolist() == shapes.index.tolist() == [9, 2 + n]
            assert isinstance(table.X, sparse.csr_array)
            assert_array_equal(table.X.data, [3 + n, 5])
            assert_array_equal(table.X.indices, [0, 1])
            assert_array_equal(table.X.indptr, [0, 1, 2])
        with pytest.warns(UserWarning, match="ROI file prefix"):
            ordered = seqfish(root, elements=("cell_circles",), rois=("global", "Roi 1"))
        assert json_object(ordered.attrs, "spatialdata_io", "dataset", "source")["rois"] == [
            {"prefix": "global", "discriminator": "global", "frame": "roi_global"},
            {"prefix": "Roi 1", "discriminator": "Roi_1", "frame": "roi_Roi_1"},
        ]
        single = seqfish(root, rois=("global",), elements=("cell_circles",))
        assert get_transformation(single.shapes["cell_circles_global"], to_coordinate_system="global") == Identity()

    @pytest.mark.parametrize("target", ["cell_labels", "cell_boundaries", "cell_circles", None])
    def test_drop_preserves_original_assignments(
        self, tmp_path: Path, target: Literal["cell_labels", "cell_boundaries", "cell_circles"] | None
    ) -> None:
        root = write_dataset(tmp_path / "dataset")
        invalidate_first_cell(root)
        (root / "Roi1_CellxGene.csv").write_text(f",GeneB,GeneA,Zero\n9,{2**24 + 1},0,0\n2,0,5,0\n")
        result = seqfish(root, elements=_ALL, invalid_geometries="drop", table_target=target)
        table = result.tables["table_Roi1"]
        assert isinstance(table.X, sparse.csr_array)
        assert table.X.dtype == np.dtype(np.float32)
        assert_array_equal(table.X.data, [5])
        assert_array_equal(table.X.indices, [1])
        assert_array_equal(table.X.indptr, [0, 1])
        assert table.obs_names.tolist() == ["1"]
        assert_array_equal(table.obsm["spatial"], [[4.5, 1.25]])
        assert table.obs["area"].tolist() == [1.125]
        output = tmp_path / "cells.zarr"
        result.write(output)
        root.rename(tmp_path / "moved")
        restored = read_zarr(output)
        for data in (result, restored):
            saved = data.tables["table_Roi1"]
            assert saved.obs["instance_id"].tolist() == [2]
            if target is None:
                assert "region" not in saved.obs
                assert "spatialdata_attrs" not in saved.uns
            else:
                assert get_table_keys(saved) == (f"{target}_Roi1", "region", "instance_id")
            circles = data.shapes["cell_circles_Roi1"]
            shapes = data.shapes["cell_boundaries_Roi1"]
            assert circles.index.tolist() == shapes.index.tolist() == [2]
            assert shapes["id"].tolist() == [8]
            assert shapes["large"].tolist() == [2**64 - 1]
            assert shapes["signed"].tolist() == [-4]
            assert shapes["active"].tolist() == [True]
            assert shapes["empty"].isna().all()
            assert_array_equal(circles.geometry.x, [4.5])
            np.testing.assert_allclose(circles["radius"], [np.sqrt(1.125 / np.pi)])
        assert restored.points["transcripts_Roi1"].compute()["cell"].tolist() == [9] * 3 + [2] * 5 + [0]
        assert np.unique(restored.labels["cell_labels_Roi1"].data.compute()).tolist() == [0, 2, 9]

    def test_standalone_shapes_and_owner_projection(self, tmp_path: Path) -> None:
        root = write_dataset(tmp_path)
        (root / "Roi1_CellxGene.csv").write_text(",GeneB,GeneA,Zero\n9,x,y,z\n2,x,y,z\n")
        products: tuple[Element, ...] = ("transcripts", "cell_boundaries")
        result = seqfish(root, elements=products)
        assert result.shapes["cell_boundaries_Roi1"].index.tolist() == [2, 9]
        assert not result.tables
        assert not result.images
        assert not result.labels
        # Reverse just the boundary order. With circles the coordinates set shape order.
        polygons = root / "Roi1_Boundaries.geojson"
        source = polygons.read_text()
        doc = json.loads(source)
        doc["features"].reverse()
        polygons.write_text(json.dumps(doc))
        paired = seqfish(root, elements=("cell_circles", "cell_boundaries"))
        assert (
            paired.shapes["cell_boundaries_Roi1"].index.tolist()
            == paired.shapes["cell_circles_Roi1"].index.tolist()
            == [2, 9]
        )
        polygons.write_text(source)
        invalidate_first_cell(root)
        filtered = seqfish(root, elements=(*products, "cell_circles"), invalid_geometries="drop")
        assert [s.index.tolist() for s in filtered.shapes.values()] == [[2], [2]]
        assert filtered.points["transcripts_Roi1"].compute()["cell"].iloc[0] == 9
        invalidate_first_cell(root, identifier=12)
        with pytest.raises(ReaderFormatError, match="ID disagreement"):
            seqfish(root, elements=products, invalid_geometries="drop")

    @pytest.mark.parametrize("body", ["", "\n", "A,1,2\n"])
    def test_event_vocabulary_survives_write(self, tmp_path: Path, body: str) -> None:
        root = tmp_path / "events"
        root.mkdir()
        (root / "Roi1_TranscriptList.csv").write_text("name,x,y\n" + body)
        (root / "Roi1_CellxGene.csv").write_bytes(b",B,A,Unused\n\xff")
        points = seqfish(root, elements=("transcripts",))
        assert not points.tables
        assert list(points.points) == ["transcripts_Roi1"]
        assert points.points["transcripts_Roi1"]["name"].cat.known
        path = tmp_path / "points.zarr"
        points.write(path)
        root.rename(tmp_path / "moved")
        saved = read_zarr(path)
        assert json_object(saved.attrs, "spatialdata_io", "dataset", "source")["rois"] == [
            {"prefix": "Roi1", "discriminator": "Roi1", "frame": "global", "features": ["B", "A", "Unused"]}
        ]
        assert saved.points["transcripts_Roi1"].compute()["name"].tolist() == (["A"] if body.strip() else [])

    def test_reserved_vocabulary_never_triggers_a_scan(self, tmp_path: Path, mocker: MockerFixture) -> None:
        root = write_dataset(tmp_path)
        path = root / "Roi1_CellxGene.csv"
        path.write_text(path.read_text().replace("Zero", "__UNKNOWN_CATEGORIES__"))
        table = seqfish(root, elements=("table",), table_target=None).tables["table_Roi1"]
        assert table.var_names[-1] == "__UNKNOWN_CATEGORIES__"
        tasks = mocker.Mock()
        with Callback(pretask=tasks), pytest.raises(ReaderFormatError, match="__UNKNOWN_CATEGORIES__") as caught:
            seqfish(root, elements=("transcripts",))
        tasks.assert_not_called()
        assert any(str(path) in note for note in caught.value.__notes__)

    @pytest.mark.parametrize("encoding", [None, "WKB"])
    def test_exact_unsigned_ids_and_polygon_parts(self, tmp_path: Path, encoding: Literal["WKB"] | None) -> None:
        ids = (2**64 - 1, 2**64 - 2)
        root = write_dataset(tmp_path / "dataset", ids=ids)
        path = root / "Roi1_Boundaries.geojson"
        doc = json.loads(path.read_text())
        geometry = doc["features"][0]["geometry"]
        geometry["type"] = "MultiPolygon"
        geometry["coordinates"] = [geometry["coordinates"], [[[0, 0], [1, 0], [1, 1], [0, 0]]]]
        path.write_text(json.dumps(doc))
        result = seqfish(root, elements=_ALL, table_target="cell_boundaries")
        shapes = result.shapes["cell_boundaries_Roi1"]
        assert shapes.geom_type.tolist() == ["Polygon", "MultiPolygon"]
        assert pd.isna(shapes["large"].iloc[0])
        assert shapes["large"].iloc[1] == 2**64 - 1
        output = tmp_path / "out.zarr"
        result.write(output, shapes_geometry_encoding=encoding)
        root.rename(tmp_path / "moved")
        saved = read_zarr(output)
        assert saved.tables["table_Roi1"].obs["instance_id"].tolist() == list(ids)
        assert saved.points["transcripts_Roi1"].compute()["cell"].tolist() == [ids[0]] * 3 + [ids[1]] * 5 + [0]
        assert np.unique(saved.labels["cell_labels_Roi1"].data.compute()).tolist() == [0, ids[1], ids[0]]
        for layer in saved.shapes.values():
            assert layer.index.tolist() == list(ids)
        restored = saved.shapes["cell_boundaries_Roi1"]
        assert restored["id"].tolist() == [2, 8]
        assert pd.isna(restored["large"].iloc[0])
        assert restored["large"].iloc[1] == 2**64 - 1
        for before, after in zip(shapes.geometry, restored.geometry, strict=True):
            assert shapely.equals_exact(shapely.get_parts(before), shapely.get_parts(after), 0).all()

    @pytest.mark.cli
    def test_staged_cli_matches_python(
        self, tmp_path: Path, runner: CliRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = write_dataset(tmp_path / "dataset")
        cells = seqfish(root, elements=("table", "cell_circles"), rois=("Roi1",), table_target="cell_circles")
        path = root / "Roi1_CellCoordinates.csv"
        staged = path.rename(tmp_path / "staged.gz")
        path.symlink_to(staged)
        work = tmp_path / "task"
        work.mkdir()
        monkeypatch.chdir(work)
        args = [
            "-i",
            "../dataset",
            "-o",
            "cells.zarr",
            "--elements",
            "table",
            "--elements",
            "cell_circles",
            "--rois",
            "Roi1",
            "--table-target",
            "cell_circles",
        ]
        failure = runner.invoke(seqfish_command, args)
        assert failure.exit_code != 0
        assert isinstance(failure.exception, ReaderFormatError)
        assert not (work / "cells.zarr").exists()
        success = runner.invoke(seqfish_command, [*args, "--path-policy", "relaxed"])
        assert success.exit_code == 0, success.exception
        for data in (cells, read_zarr(work / "cells.zarr")):
            assert list(data.tables) == ["table_Roi1"]
            assert list(data.shapes) == ["cell_circles_Roi1"]
            assert not data.points
            assert not data.images
            assert not data.labels
            table = data.tables["table_Roi1"]
            circles = data.shapes["cell_circles_Roi1"]
            assert get_table_keys(table) == ("cell_circles_Roi1", "region", "instance_id")
            assert circles.index.tolist() == table.obs["instance_id"].tolist() == [9, 2]
            assert get_transformation(circles, to_coordinate_system="global") == Identity()
            assert_array_equal(table.obsm["spatial"], [[1.5, 0.5], [4.5, 1.25]])

    @pytest.mark.cli
    @pytest.mark.parametrize("mode", ["default", "table", "cell_circles"])
    def test_conversion(self, tmp_path: Path, runner: CliRunner, mode: str) -> None:
        root = write_dataset(tmp_path / "dataset")
        output = tmp_path / "out.zarr"
        args = ["-i", str(root), "-o", str(output)]
        if mode != "default":
            args.extend(["--elements", mode, "--table-target", "none"])
        status = runner.invoke(seqfish_command, args)
        assert status.exit_code == 0, status.exception
        result = read_zarr(output)
        assert set(result.images) | set(result.labels) | set(result.shapes) | set(result.tables) | set(
            result.points
        ) == {f"{product}_Roi1" for product in (DEFAULT_ELEMENTS if mode == "default" else [mode])}
        if mode == "table":
            assert "region" not in result.tables["table_Roi1"].obs
        elif mode == "default":
            assert get_table_keys(result.tables["table_Roi1"]) == ("cell_labels_Roi1", "region", "instance_id")

    @pytest.mark.cli
    def test_early_and_late_errors(self, tmp_path: Path, runner: CliRunner) -> None:
        root = write_dataset(tmp_path / "dataset", ("Roi1", "Roi2"))
        output = tmp_path / "out.zarr"
        path = root / "Roi1_TranscriptList.csv"
        path.unlink()
        args = ["-i", str(root), "-o", str(output), "--elements", "transcripts"]
        missing = runner.invoke(seqfish_command, [*args, "--rois", "Roi1"])
        assert missing.exit_code != 0
        assert isinstance(missing.exception, FileNotFoundError)
        assert missing.exception.filename == str(path)
        assert not output.exists()
        # The second partition references a cell that exists only in Roi2.
        path.write_text("name,x,y,cell,extra\n" + "GeneB,1,2,9," + "x" * (16 * 1024 * 1024) + "\nGeneA,1,2,3,\n")
        points = seqfish(root, elements=("transcripts",)).points["transcripts_Roi1"]
        assert points.get_partition(0).compute()["cell"].tolist() == [9]
        late = subprocess.run(  # noqa: S603 - Run the module on the synthetic dataset.
            [sys.executable, "-m", "spatialdata_io", "seqfish", *args],
            cwd=tmp_path,
            check=False,
            capture_output=True,
            text=True,
        )
        assert late.returncode == 1
        assert "unknown transcript cell 3" in late.stderr
        assert str(path) in late.stderr
        assert "already exists" not in late.stderr
        assert "Traceback" not in late.stderr
        assert not late.stdout


def test_default_chunks_bound_native_reads(tmp_path: Path, mocker: MockerFixture) -> None:
    """A native crop above the band and chunk limits must not decode a whole grid."""
    source = np.arange(4096 * 2304, dtype=np.uint16).reshape(4096, 2304)
    tifffile.imwrite(
        tmp_path / "Roi1_DAPI.tiff",
        source,
        ome=True,
        metadata={"PhysicalSizeX": 0.1, "PhysicalSizeY": 0.2},
        tile=(256, 256),
        compression="deflate",
    )
    tifffile.imwrite(tmp_path / "Roi1_Segmentation.tiff", source, rowsperstrip=16)
    spy = mocker.spy(tiff_dask, "_read_tiff_selection")
    result = seqfish(tmp_path, elements=("dapi_image", "cell_labels"))
    spy.assert_not_called()
    for model in (result.images["dapi_image_Roi1"], result.labels["cell_labels_Roi1"]):
        assert isinstance(model, DataTree)
        native = model["scale0"]["image"]
        assert native.data.chunksize[-2:] == (1024, 1024)
        crop = native.isel(y=slice(1050, 1066), x=slice(1200, 1216)).data.compute(scheduler="synchronous")
        assert_array_equal(crop.squeeze(), source[1050:1066, 1200:1216])
        decoded = sum(
            (rows.stop - rows.start) * (cols.stop - cols.start)
            for call in spy.call_args_list
            for rows, cols in [call.args[1]]
        )
        assert 0 < decoded < source.size
        spy.reset_mock()


def test_mask_capacity_uses_ids_before_drop(tmp_path: Path) -> None:
    root = write_dataset(tmp_path, ids=(70000, 2))
    invalidate_first_cell(root, identifier=70000)
    tifffile.imwrite(root / "Roi1_Segmentation.tiff", np.zeros((8, 12), dtype=np.uint16))
    with pytest.raises(ReaderFormatError, match="exceeding the label dtype"):
        seqfish(root, elements=("cell_labels", "cell_boundaries"), invalid_geometries="drop")


def test_wide_sparse_counts_preserve_order(tmp_path: Path, mocker: MockerFixture) -> None:
    rows, features = 4096, 256
    with (tmp_path / "A_CellxGene.csv").open("w") as counts, (tmp_path / "A_CellCoordinates.csv").open("w") as cells:
        counts.write("label," + ",".join(f"Gene{i}" for i in range(features)) + "\n")
        cells.write("label,area,center_x,center_y\n")
        for i in range(rows):
            j = i % features
            counts.write(f"{i + 1}," + "0," * j + "3" + ",0" * (features - j - 1) + "\n")
            cells.write(f"{rows - i},0,{rows - i},1\n")
    mocker.patch.object(sparse.csr_array, "toarray", side_effect=AssertionError("dense conversion"))
    result = seqfish(tmp_path, elements=("table",), table_target=None)
    table = result.tables["table_A"]
    assert isinstance(table.X, sparse.csr_array)
    assert table.X.shape == (rows, features)
    assert table.X.nnz == rows
    assert_array_equal(table.X.indices, np.arange(rows) % features)
    assert_array_equal(table.obsm["spatial"][:, 0], np.arange(1, rows + 1))


def test_grid_validation_precedes_expression(tmp_path: Path) -> None:
    root = write_dataset(tmp_path)
    (root / "Roi1_CellxGene.csv").write_bytes(b"invalid")
    tifffile.imwrite(root / "Roi1_Segmentation.tiff", np.zeros((4, 4), dtype=np.uint16))
    with pytest.raises(ReaderFormatError, match="segmentation YX shape"):
        seqfish(root)


def test_all_available_products(tmp_path: Path) -> None:
    root = tmp_path / "input"
    root.mkdir()
    write_dataset(root)
    expected = seqfish(
        root, elements=("table", "cell_labels", "dapi_image", "cell_boundaries", "cell_circles", "transcripts")
    )
    stored = check_all_products("seqfish", root, tmp_path / "available.zarr", expected)
    for result in (expected, stored):
        _check_roi(result, "Roi1", "global", 0)


def test_all_per_roi(tmp_path: Path) -> None:
    write_dataset(tmp_path, rois=("A", "B"))
    (tmp_path / "C_CellxGene.csv").write_bytes(b"unused")
    with pytest.raises(ReaderFormatError, match="no available elements"):
        seqfish(tmp_path, elements="all", rois=("C",))

    (tmp_path / "B_Segmentation.tiff").unlink()
    with pytest.raises(ValueError, match=r"ROI 'B'.*table target"):
        seqfish(tmp_path, elements="all")
    (tmp_path / "B_CellCoordinates.csv").rename(tmp_path / "D_CellCoordinates.csv")
    matrix = tmp_path / "B_CellxGene.csv"
    matrix.write_text(matrix.read_text().replace("Zero", "Unused"))
    result = seqfish(tmp_path, elements="all")
    assert list(result.tables) == ["table_A"]
    assert list(result.labels) == ["cell_labels_A"]
    assert list(result.points) == ["transcripts_A", "transcripts_B"]
    assert "cell_circles_A" in result.shapes
    assert "cell_circles_B" not in result.shapes
    store = tmp_path / "partial.zarr"
    result.write(store)
    assert json_object(read_zarr(store).attrs, "spatialdata_io", "dataset", "source")["rois"] == [
        {"prefix": "A", "discriminator": "A", "frame": "roi_A", "features": ["GeneB", "GeneA", "Zero"]},
        {"prefix": "B", "discriminator": "B", "frame": "roi_B", "features": ["GeneB", "GeneA", "Unused"]},
        {"prefix": "D", "discriminator": "D", "frame": "roi_D"},
    ]
    (tmp_path / "A_Segmentation.tiff").unlink()
    with pytest.raises(ValueError, match="table_target"):
        seqfish(tmp_path, elements="all")


def test_docstring_seqfish(tmp_path: Path, run_docstring: RunDocstring) -> None:
    write_dataset(tmp_path / "dataset")
    run_docstring(seqfish)
