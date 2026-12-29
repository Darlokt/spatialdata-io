"""Verify acquisition identity, native grids and persisted Steinbock workflows."""

from __future__ import annotations

from typing import TYPE_CHECKING

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import tifffile
from scipy import sparse
from spatialdata import read_zarr
from spatialdata.models import get_table_keys
from spatialdata.transformations import get_transformation

from spatialdata_io import steinbock
from spatialdata_io._cli import cli
from spatialdata_io.readers._utils.errors import ReaderFormatError
from tests._assertions import json_object, numeric_array
from tests.integration._coordinates import before_and_after, check_grid
from tests.integration._elements import check_all_products
from tests.integration._guides import run_guide
from tests.integration.readers.steinbock._fixtures import write_project

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner
    from pytest_mock import MockerFixture

    from tests.integration._docstrings import RunDocstring


def test_guide_checks_measurements_against_one_mask(tmp_path: Path) -> None:
    root = write_project(tmp_path, staged=True)
    mask_path = root / "masks_deepcell/b.tiff"
    mask = tifffile.imread(mask_path)
    mask[0, 0] = 9  # An unmeasured object is allowed.
    tifffile.imwrite(mask_path, mask)

    def check(directory: str) -> None:
        data = steinbock(
            root, elements=("table",), mask_directory=directory, table_file="cells.h5ad", scale_factors=(2,)
        )
        run_guide("readers/steinbock.md", {"sdata": data}, heading="Check a mask against the measurements")

    check("masks_deepcell")
    # The other segmentation has the same IDs and areas but shifted centroids.
    with pytest.raises(AssertionError, match="Centroids differ in cell_labels_b"):
        check("masks")
    mask[mask == 7] = 0
    tifffile.imwrite(mask_path, mask)
    with pytest.raises(ValueError, match="cell_labels_b is missing 1 measured IDs, including 7"):
        check("masks_deepcell")


def test_full_project(tmp_path: Path) -> None:
    root = write_project(tmp_path)
    result = steinbock(root)
    assert list(result.images) == ["fullres_image_a", "fullres_image_b"]
    assert list(result.labels) == ["cell_labels_a", "cell_labels_b"]
    table = result.tables["table"]
    np.testing.assert_array_equal(table.obsm["spatial_pixels"], [[2, 1.5], [2, 1.5], [6.5, 4], [6.5, 4]])
    np.testing.assert_array_equal(table.obsm["spatial"], [[2.5, 6], [1.25, 5], [7, 13.5], [3.5, 11.25]])
    assert isinstance(table.X, sparse.csr_array)
    np.testing.assert_array_equal(table.X.data, [316, 220, 116, 20, 350.5, 254.5, 150.5, 54.5])
    assert not isinstance(table.X, sparse.spmatrix)
    assert table.X.dtype == np.dtype("float32")
    np.testing.assert_array_equal(table.X.indices, [0, 1] * 4)
    np.testing.assert_array_equal(table.X.indptr, [0, 2, 4, 6, 8])
    assert table.var_names.tolist() == ["CD4", "CD_3"]
    assert table.obs["Image"].tolist() == ["b.tiff", "a.tiff"] * 2
    assert "image" not in table.obs
    assert table.obs["spatial_pixel_frame"].tolist() == ["regionprops_b", "regionprops_a"] * 2
    assert table.obs["spatial_frame"].tolist() == ["um_b", "um_a"] * 2
    assert table.obs["cell_id"].dtype == np.dtype("uint16")
    assert table.obs["region"].tolist() == ["cell_labels_b", "cell_labels_a"] * 2
    assert table.uns["spatialdata_io_positions"]["coordinates"]["spatial"]["frame_key"] == "spatial_frame"
    metadata = json_object(result.attrs, "spatialdata_io")
    assert set(metadata) == {"reader", "package_version", "acquisitions", "elements"}
    assert metadata["reader"] == "steinbock"
    assert "steinbock" not in result.attrs
    assert json_object(metadata, "elements", "table")["pairing"] == "default"
    for index, name in enumerate(("a", "b")):
        image = result.images[f"fullres_image_{name}"]
        labels = result.labels[f"cell_labels_{name}"]
        assert image.dims == ("c", "y", "x")
        assert image.c.to_numpy().tolist() == ["Y89_CD_3", "Nd_CD4"]
        assert labels.dims == ("y", "x")
        np.testing.assert_array_equal(image.data[:, 3, 7].compute(), np.array([43, 139]) + 200 * index)
        np.testing.assert_array_equal(image.x, labels.x)
        np.testing.assert_array_equal(image.y, labels.y)
        assert get_transformation(image, get_all=True) == get_transformation(labels, get_all=True)


@pytest.mark.cli
def test_staged_cli_matches_python(tmp_path: Path, runner: CliRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    root = write_project(tmp_path / "project", staged=True)
    cwd = tmp_path / "work"
    cwd.mkdir()
    (cwd / "cells.h5ad").mkdir()
    (cwd / "masks_deepcell").touch()
    monkeypatch.chdir(cwd)
    steinbock(root, elements=("table",), mask_directory="masks_deepcell", table_file="cells.h5ad").write("python.zarr")
    args = [
        "steinbock",
        "-i",
        str(root),
        "-o",
        "result.zarr",
        "--elements",
        "table",
        "--mask-directory",
        "masks_deepcell",
        "--table-file",
        "cells.h5ad",
    ]
    result = runner.invoke(cli, args)
    assert result.exit_code == 0, (result.output, result.exception)
    root.rename(tmp_path / "unstaged")
    for store in ("python.zarr", "result.zarr"):
        reopened = read_zarr(cwd / store)
        assert not reopened.images
        assert set(reopened.labels) == {"cell_labels_a", "cell_labels_b"}
        assert list(reopened.tables) == ["table"]
        table = reopened.tables["table"]
        assert get_table_keys(table) == (["cell_labels_b", "cell_labels_a"], "region", "cell_id")
        assert table.obs_names.tolist() == [f"Object {label} in {name}.tiff" for label in (7, 1) for name in ("b", "a")]
        assert table.obs["region"].tolist() == ["cell_labels_b", "cell_labels_a"] * 2
        np.testing.assert_array_equal(table.obs["cell_id"], [7, 7, 1, 1])
        np.testing.assert_array_equal(table.obsm["spatial"], [[3.5, 6], [1.75, 5], [8, 13.5], [4, 11.25]])
        metadata = json_object(reopened.attrs, "spatialdata_io")
        elements = json_object(metadata, "elements")
        assert set(elements) == {*reopened.labels, "table"}
        assert elements["table"] == {
            "source": {"mask_directory": "masks_deepcell", "table_file": "cells.h5ad"},
            "pairing": "explicit",
            "pixel_membership_checked": False,
        }
        expected = np.zeros((8, 12), dtype=np.uint16)
        expected[1:3, 3] = 7
        expected[4, 7:9] = 1
        for name, spacing in [("a", [0.5, 2.5]), ("b", [1.0, 3.0])]:
            key = f"cell_labels_{name}"
            np.testing.assert_array_equal(reopened.labels[key].data.compute(), expected)
            assert elements[key] == {"acquisition_id": f"{name}.tiff"}
            assert json_object(metadata, "acquisitions", f"{name}.tiff") == {
                "calibration_source": "images_csv",
                "spacing_xy_um": spacing,
                "frame": f"um_{name}",
                "units": "micrometer",
            }
            transform = get_transformation(reopened.labels[key], to_coordinate_system=f"um_{name}")
            assert not isinstance(transform, dict)
            np.testing.assert_array_equal(transform.to_affine_matrix(("x", "y"), ("x", "y")), np.diag([*spacing, 1]))


@pytest.mark.cli
def test_invalid_cli_selections(tmp_path: Path, runner: CliRunner) -> None:
    root = write_project(tmp_path / "project", ("a",), staged=True)
    (root / "a.tiff").symlink_to(root / "masks_deepcell/a.tiff")
    output = tmp_path / "out.zarr"
    args = [
        "steinbock",
        "-i",
        str(root),
        "-o",
        str(output),
        "--elements",
        "table",
        "--mask-directory",
        "masks_deepcell",
        "--table-file",
        "cells.h5ad",
    ]
    for values, match in [
        ([*args, "--elements", "fullres_image"], "ome"),
        ([*args, "--elements", "table"], "distinct"),
        ([*args[:-1], ""], "table_file"),
        ([*args[:-3], "", *args[-2:]], "mask_directory"),
    ]:
        result = runner.invoke(cli, values)
        assert result.exit_code != 0
        assert match in result.output + str(result.exception)
        assert not output.exists()


@pytest.mark.cli
def test_complete_conversion(tmp_path: Path, runner: CliRunner) -> None:
    root = write_project(tmp_path / "project", ("a",))
    output = tmp_path / "out.zarr"
    result = runner.invoke(cli, ["steinbock", "-i", str(root), "-o", str(output)])
    assert result.exit_code == 0, (result.output, result.exception)
    restored = read_zarr(output)
    example: dict[str, object] = {"sdata": restored}
    run_guide("readers/steinbock.md", example, heading="Import metadata")
    assert example["acquisition_id"] == "a.tiff"
    elements = json_object(restored.attrs, "spatialdata_io", "elements")
    assert elements["fullres_image"] == elements["cell_labels"] == {"acquisition_id": "a.tiff"}
    assert json_object(elements, "table")["acquisition_id"] == "a.tiff"

    np.testing.assert_array_equal(restored.images["fullres_image"].data.compute(), np.arange(192).reshape(2, 8, 12))
    assert restored.images["fullres_image"].c.to_numpy().tolist() == ["Y89_CD_3", "Nd_CD4"]
    assert restored.labels["cell_labels"].data[1, 2].compute() == 7
    a = restored.tables["table"]
    assert a.obs["region"].tolist() == ["cell_labels"] * 2
    assert a.var_names.tolist() == ["CD4", "CD_3"]
    # AnnData may reopen persisted CSR as a matrix depending on its settings.
    assert isinstance(a.X, sparse.csr_array | sparse.csr_matrix)
    np.testing.assert_array_equal(a.X.data, [116, 20, 150.5, 54.5])
    np.testing.assert_array_equal(a.X.indices, [0, 1, 0, 1])
    np.testing.assert_array_equal(a.X.indptr, [0, 2, 4])
    np.testing.assert_array_equal(a.obsm["spatial_pixels"], [[2, 1.5], [6.5, 4]])
    np.testing.assert_array_equal(a.obsm["spatial"], [[1.25, 5], [3.5, 11.25]])
    coords = a.uns["spatialdata_io_positions"]["coordinates"]
    assert coords["spatial"]["frame"] == "global"
    assert coords["spatial_pixels"]["frame"] == "regionprops_a"


def test_selected_dependencies_and_calibration(tmp_path: Path) -> None:
    root = write_project(tmp_path, ("a",))
    (root / "images.csv").unlink()
    image = root / "ome/a.ome.tiff"
    image.write_bytes(b"broken")
    table = steinbock(root, elements=("table", "cell_labels"))
    assert not table.images
    assert json_object(table.attrs, "spatialdata_io", "acquisitions", "a.tiff")["calibration_source"] == "h5ad"
    (root / "cells.h5ad").write_bytes(b"broken")
    with pytest.warns(UserWarning, match="steinbock.*XY calibration.*pixels_a"):
        masks = steinbock(root, elements=["cell_labels"])
    assert not masks.images
    assert not masks.tables
    assert json_object(masks.attrs, "spatialdata_io", "elements") == {"cell_labels": {"acquisition_id": "a.tiff"}}
    frames = get_transformation(masks.labels["cell_labels"], get_all=True)
    assert isinstance(frames, dict)
    assert set(frames) == {"pixels_a"}
    with pytest.raises(OSError, match="steinbock") as caught:
        steinbock(root, elements=["table"])
    assert any(str(root / "cells.h5ad") in note for note in caught.value.__notes__)


def test_renamed_sources_and_mixed_calibration(tmp_path: Path) -> None:
    root = write_project(tmp_path, ("a b", "a_pixels"))
    (root / "images.csv").unlink()
    path = root / "cells.h5ad"
    table = ad.read_h5ad(path)
    assert isinstance(table.obs, pd.DataFrame)
    for field in ("image_acquisition_width_um", "image_acquisition_height_um"):
        table.obs[field] = table.obs[field].astype(float)
        table.obs.loc[table.obs["Image"] == "a_pixels.tiff", field] = np.nan
    table.write_h5ad(path)
    with pytest.warns(UserWarning, match=r"a b"):
        result = steinbock(root, elements=["fullres_image", "table"])
    a = result.tables["table"]
    assert a.obs["region"].tolist() == ["cell_labels_a_pixels", "cell_labels_a_b"] * 2
    assert a.obs["spatial_pixel_frame"].tolist() == ["regionprops_a_pixels", "regionprops_a_b"] * 2
    assert "spatial_frame" not in a.obs
    assert set(a.obsm) == {"spatial_pixels"}
    for data in before_and_after(result, tmp_path / "mixed.zarr"):
        metadata = json_object(data.attrs, "spatialdata_io")
        assert json_object(metadata, "acquisitions", "a_pixels.tiff") == {"frame": "pixels_a_pixels", "units": "pixel"}
        for key in ("fullres_image_a_b", "cell_labels_a_b"):
            assert json_object(metadata, "elements", key)["acquisition_id"] == "a b.tiff"
        for raster in (data.images["fullres_image_a_b"], data.labels["cell_labels_a_b"]):
            frames = get_transformation(raster, get_all=True)
            assert isinstance(frames, dict)
            assert set(frames) == {"um_a_b"}
            check_grid(raster, "um_a_b", first=(0.25, 1.25), spacing=(0.5, 2.5))
        for raster in (data.images["fullres_image_a_pixels"], data.labels["cell_labels_a_pixels"]):
            frames = get_transformation(raster, get_all=True)
            assert isinstance(frames, dict)
            assert set(frames) == {"pixels_a_pixels"}
            check_grid(raster, "pixels_a_pixels", first=(0.5, 0.5), spacing=(1, 1))
        assert set(data.tables["table"].obsm) == {"spatial_pixels"}


@pytest.mark.parametrize(
    ("field", "values", "match"),
    [
        ("image_acquisition_width_um", [12, 6, 12, 60], "varies"),
        ("image_acquisition_width_um", [12, 6, 12, np.nan], "a.tiff varies.*image_acquisition_width_um"),
        ("image_num_channels", [3, 2**53, 3, 2**53 + 1], "a.tiff varies.*image_num_channels"),
        ("image_acquisition_width_um", [12, 60, 12, 60], "H5AD and images.csv"),
        ("image_num_channels", [3, 2, 3, 2], "num_channels"),
        ("image_height_px", [7, 8, 7, 8], "raster YX"),
    ],
)
def test_conflicting_declarations(tmp_path: Path, field: str, values: list[float], match: str) -> None:
    root = write_project(tmp_path)
    path = root / "cells.h5ad"
    table = ad.read_h5ad(path)
    table.obs[field] = values
    table.write_h5ad(path)
    with pytest.raises(ReaderFormatError, match=match):
        steinbock(root)


def test_stale_sidecar_precedes_payload(tmp_path: Path) -> None:
    root = write_project(tmp_path, ("a",))
    (root / "cells.h5ad").write_bytes(b"broken")
    (root / "images.csv").write_text("image,width_px,height_px,num_channels\na.tiff,12,9,3\n", encoding="utf-8")
    with pytest.raises(ReaderFormatError, match=r"raster YX"):
        steinbock(root)


def test_ownership_and_duplicate_numeric_id(tmp_path: Path) -> None:
    root = write_project(tmp_path, ("a",))
    path = root / "cells.h5ad"
    table = ad.read_h5ad(path)
    assert isinstance(table.obs, pd.DataFrame)
    del table.obs["image"]
    table.obs["Image"] = ["b.tiff"] * 2
    table.write_h5ad(path)
    with pytest.raises(ReaderFormatError, match=r"missing.*a.tiff.*unexpected.*b.tiff"):
        steinbock(root)
    table.obs["Image"] = ["a.tiff"] * 2
    table.obs_names = ["Object 07 in a.tiff", "Object 7 in a.tiff"]
    table.write_h5ad(path)
    with pytest.raises(ReaderFormatError, match=r"unique|duplicate"):
        steinbock(root)


def test_panel_evidence_per_acquisition(tmp_path: Path) -> None:
    root = write_project(tmp_path)
    for name, channels in [("a", ["dup", "dup"]), ("b", ["wrong", "different"])]:
        tifffile.imwrite(
            root / f"ome/{name}.ome.tiff",
            np.zeros((2, 8, 12), dtype=np.uint16),
            photometric="minisblack",
            metadata={"axes": "CYX", "Channel": {"Name": channels}},
        )
    with pytest.raises(ReaderFormatError, match=r"b.tiff missing"):
        steinbock(root)
    path = root / "cells.h5ad"
    table = ad.read_h5ad(path)
    table.var = pd.DataFrame(index=["0", "1"])
    table.X = sparse.csr_array((4, 2), dtype=np.float32)
    table.write_h5ad(path)
    result = steinbock(root)
    assert result.images["fullres_image_a"].c.to_numpy().tolist() == ["Channel:0:0", "Channel:0:1"]
    assert result.tables["table"].var_names.tolist() == ["0", "1"]
    assert isinstance(result.tables["table"].X, sparse.csr_array)
    assert result.tables["table"].X.nnz == 0


def test_filtered_panel(tmp_path: Path) -> None:
    root = write_project(tmp_path, ("a",))
    path = root / "cells.h5ad"
    table = ad.read_h5ad(path)[:, [0]].copy()
    table.write_h5ad(path)
    result = steinbock(root)
    assert result.images["fullres_image"].shape == (2, 8, 12)
    assert isinstance(result.tables["table"].X, sparse.csr_array)
    np.testing.assert_array_equal(result.tables["table"].X.data, [116, 150.5])
    table.var["channel"] = ["other"]
    table.write_h5ad(path)
    with pytest.raises(ReaderFormatError, match=r"other_CD4"):
        steinbock(root)


def test_centroid_free_persistence(tmp_path: Path) -> None:
    root = write_project(tmp_path)
    path = root / "cells.h5ad"
    table = ad.read_h5ad(path)
    table.obs = pd.DataFrame(
        {"Image": table.obs["Image"], "spatial_frame": ["old"] * 4, "spatial_pixel_frame": ["custom"] * 4},
        index=table.obs_names,
    )
    table.obs_names.name = "objects"
    table.var_names.name = "markers"
    table.obsm["spatial_source"] = np.arange(8).reshape(4, 2)
    table.obsp["neighbors"] = sparse.eye_array(4, format="csr")
    table.raw = table
    table.write_h5ad(path)
    result = steinbock(root)
    result.tables["table"].write_h5ad(root / "copy.h5ad")
    result.write(root / "store.zarr")
    for a in (ad.read_h5ad(root / "copy.h5ad"), read_zarr(root / "store.zarr").tables["table"]):
        assert a.obs_names.name == "objects"
        assert a.var_names.name == "markers"
        assert "spatialdata_io_positions" not in a.uns
        assert set(a.obsm) == {"spatial_source"}
        np.testing.assert_array_equal(a.obsm["spatial_source"], np.arange(8).reshape(4, 2))
        assert a.obs["spatial_frame"].tolist() == ["old"] * 4
        assert a.obs["spatial_pixel_frame"].tolist() == ["custom"] * 4
        assert a.raw is not None
        np.testing.assert_array_equal(a.raw.X, table.X)
        neighbors = a.obsp["neighbors"]
        assert isinstance(neighbors, sparse.csr_array | sparse.csr_matrix)
        assert neighbors.nnz == 4


def test_float16_grid_bound(tmp_path: Path) -> None:
    root = write_project(tmp_path, ("a",))
    (root / "images.csv").unlink()
    path = root / "cells.h5ad"
    table = ad.read_h5ad(path)
    mask = np.zeros((8, 2052), dtype=np.uint16)
    mask[1:3, 2050] = 7
    mask[4, 0] = 1
    tifffile.imwrite(root / "masks/a.tiff", mask)
    table.obs["image_width_px"] = 2052
    table.obs["centroid-1"] = np.array([2052, 0], dtype=np.float16)
    table.write_h5ad(path)
    with pytest.raises(ReaderFormatError, match=r"centroids outside"):
        steinbock(root, elements=["table"])
    table.obs["centroid-1"] = np.array([2050, 0], dtype=np.float16)
    table.write_h5ad(path)
    a = steinbock(root, elements=["table"]).tables["table"]
    assert numeric_array(a.obsm["spatial_pixels"]).dtype == np.dtype("float64")
    assert a.obsm["spatial_pixels"][0, 0] == 2050


@pytest.mark.parametrize(("dtype", "value"), [("uint32", 2**32 - 1), ("uint64", 2**64 - 1)])
def test_exact_wide_identifiers(tmp_path: Path, dtype: str, value: int) -> None:
    root = write_project(tmp_path, ("a",))
    path = root / "cells.h5ad"
    table = ad.read_h5ad(path)
    table.obs_names = [f"Object {value} in a.tiff", "Object 1 in a.tiff"]
    table.write_h5ad(path)
    mask = root / "masks/a.tiff"
    data = tifffile.imread(mask).astype(dtype)
    data[data == 7] = value
    tifffile.imwrite(mask, data)
    result = steinbock(root)
    result.write(root / "store.zarr")
    restored = read_zarr(root / "store.zarr")
    ids = restored.tables["table"].obs["cell_id"]
    assert ids.dtype == np.dtype(dtype)
    assert ids.tolist() == [value, 1]
    assert restored.labels["cell_labels"].data[1, 2].compute() == value


def test_sparse_duplicates(tmp_path: Path) -> None:
    root = write_project(tmp_path, ("a",))
    path = root / "cells.h5ad"
    table = ad.read_h5ad(path)
    table.X = sparse.csr_array((np.array([150, 150, 7], dtype=np.uint8), [0, 0, 1], [0, 2, 3]), shape=(2, 2))
    table.layers["counts"] = sparse.csr_array((np.array([1, 2, 7], dtype=np.uint8), [0, 0, 1], [0, 2, 3]), shape=(2, 2))
    table.layers["metadata"] = np.eye(2)
    table.write_h5ad(path)
    original = path.read_bytes()
    with pytest.warns(UserWarning, match=r"combined.*promoted") as warnings:
        actual = steinbock(root).tables["table"]
    (warning,) = [str(w.message) for w in warnings if "combined" in str(w.message)]
    assert "X" in warning
    assert "counts" in warning
    for data, dtype, value in [(actual.X, "float32", 300), (actual.layers["counts"], "uint8", 3)]:
        assert isinstance(data, sparse.csr_array)
        assert data.dtype == np.dtype(dtype)
        assert data.has_canonical_format
        np.testing.assert_array_equal(data.data, [value, 7])
        np.testing.assert_array_equal(data.indices, [0, 1])
        np.testing.assert_array_equal(data.indptr, [0, 1, 2])
    np.testing.assert_array_equal(actual.layers["metadata"], np.eye(2))
    assert path.read_bytes() == original


def test_imported_palette_ownership(tmp_path: Path) -> None:
    root = write_project(tmp_path)
    path = root / "cells.h5ad"
    table = ad.read_h5ad(path)
    table.obs["cell type"] = pd.Categorical(["B", "T"] * 2)
    table.uns["cell type_colors"] = ["red", "blue"]
    table.write_h5ad(path)
    with pytest.warns(UserWarning, match=r"cell type"):
        result = steinbock(root, elements=["table"]).tables["table"]
    np.testing.assert_array_equal(result.uns["cell_type_colors"], ["red", "blue"])
    assert result.obs["cell_type"].cat.categories.tolist() == ["B", "T"]

    table.obs["cell_type"] = pd.Categorical(["x", "y"] * 2)
    table.write_h5ad(path)
    with pytest.warns(UserWarning, match=r"cell type"), pytest.raises(ReaderFormatError, match=r"cell_type_colors"):
        steinbock(root, elements=["table"])


def test_generated_frame_palette(tmp_path: Path) -> None:
    root = write_project(tmp_path)
    path = root / "cells.h5ad"
    table = ad.read_h5ad(path)
    table.uns["spatial_frame_colors"] = ["red", "blue"]
    table.write_h5ad(path)
    with pytest.raises(ReaderFormatError, match=r"spatial_frame_colors"):
        steinbock(root, elements=["table"])


def test_sparse_expression_layers_and_owned_metadata(tmp_path: Path, mocker: MockerFixture) -> None:
    (tmp_path / "masks").mkdir()
    path = tmp_path / "cells.h5ad"
    rows, columns = 1000, 20_000
    tifffile.imwrite(tmp_path / "masks/sample.tiff", np.arange(1, rows + 1, dtype=np.uint16).reshape(25, 40))
    expression = sparse.csr_array(
        (np.ones(rows, dtype=np.float32), (np.arange(rows), np.arange(rows))), shape=(rows, columns)
    )
    source = ad.AnnData(
        X=expression,
        obs=pd.DataFrame(
            {"Image": ["sample.tiff"] * rows},
            index=[f"Object {index + 1} in sample.tiff" for index in range(rows)],
        ),
        var=pd.DataFrame(index=[f"marker-{index}" for index in range(columns)]),
    )
    source.layers["counts"] = expression
    metadata = np.zeros((rows, columns), dtype=np.uint8)
    source.layers["metadata"] = metadata
    source.obsp["neighbors"] = sparse.eye_array(rows, format="csr")
    source.write_h5ad(path)
    mocker.patch.object(sparse.csr_array, "toarray", side_effect=AssertionError("expression densified"))
    mocker.patch.object(sparse.csr_matrix, "toarray", side_effect=AssertionError("expression densified"))
    before = path.read_bytes()

    result = steinbock(tmp_path, elements=["table"])

    table = result.tables["table"]
    assert isinstance(table.X, sparse.csr_array)
    assert table.X.shape == (rows, columns)
    assert table.X.nnz == rows
    assert table.X.has_canonical_format
    assert table.X.dtype == np.dtype(np.float32)
    assert isinstance(table.layers["counts"], sparse.csr_array)
    assert isinstance(table.layers["metadata"], np.ndarray)
    np.testing.assert_array_equal(table.layers["metadata"], metadata)
    assert "neighbors" in table.obsp
    assert path.read_bytes() == before


def test_staged_table_path_and_logical_names(tmp_path: Path) -> None:
    root = write_project(tmp_path / "project", ("a",))
    external = tmp_path / "measurements.h5ad"
    local = root / "cells.h5ad"
    local.rename(external)
    local.symlink_to(external)
    with pytest.raises(ReaderFormatError):
        steinbock(root, elements=["table"], mask_directory="masks", table_file="cells.h5ad")
    result = steinbock(root, elements=["table"], mask_directory="masks", table_file="cells.h5ad", path_policy="relaxed")
    assert json_object(result.attrs, "spatialdata_io", "elements", "table", "source")["table_file"] == "cells.h5ad"
    absolute = steinbock(root, elements=["table"], mask_directory=root / "masks", table_file=external)
    assert (
        json_object(absolute.attrs, "spatialdata_io", "elements", "table", "source")["table_file"]
        == "measurements.h5ad"
    )
    assert str(tmp_path) not in str(absolute.attrs)
    assert absolute.tables["table"].obs_names.equals(result.tables["table"].obs_names)

    local.unlink()
    local.symlink_to(external.rename(root / "payload"))
    discovered = steinbock(root, elements="all")
    record = json_object(discovered.attrs, "spatialdata_io", "elements", "table")
    assert record["pairing"] == "default"
    assert record["source"] == {"mask_directory": "masks", "table_file": "cells.h5ad"}


def test_centroid_free_ome_validation(tmp_path: Path) -> None:
    root = write_project(tmp_path, ("a",))
    path = root / "cells.h5ad"
    a = ad.read_h5ad(path)
    assert isinstance(a.obs, pd.DataFrame)
    a.obs = a.obs.drop(
        columns=["centroid-0", "centroid-1", "image_acquisition_width_um", "image_acquisition_height_um"]
    )
    a.write_h5ad(path)
    (root / "images.csv").unlink()
    image = root / "ome/a.ome.tiff"
    tifffile.imwrite(image, np.zeros((8, 12), dtype=np.uint16), metadata={"PhysicalSizeX": 1e308, "PhysicalSizeY": 1.0})
    with pytest.raises(ReaderFormatError, match=r"X size"):
        steinbock(root)
    result = steinbock(root, elements=["table"])
    assert "spatialdata_io_positions" not in result.tables["table"].uns
    assert json_object(result.attrs, "spatialdata_io", "acquisitions", "a.tiff")["units"] == "pixel"


def test_ome_reconciled_with_table_before_scaling(tmp_path: Path) -> None:
    root = write_project(tmp_path, ("a",))
    (root / "images.csv").unlink()
    image = root / "ome/a.ome.tiff"
    data = tifffile.imread(image)
    tifffile.imwrite(
        image,
        data,
        photometric="minisblack",
        metadata={"axes": "CYX", "PhysicalSizeX": 0.50000000000001, "PhysicalSizeY": 2.5},
    )
    result = steinbock(root)
    attrs = json_object(result.attrs, "spatialdata_io", "acquisitions", "a.tiff")
    assert attrs["calibration_source"] == "h5ad"
    assert attrs["spacing_xy_um"] == [0.5, 2.5]
    tifffile.imwrite(image, data, photometric="minisblack", metadata={"axes": "CYX", "PhysicalSizeX": 0.51})
    with pytest.raises(ReaderFormatError, match=r"H5AD and image OME"):
        steinbock(root)


def test_all_available_products(tmp_path: Path) -> None:
    root = write_project(tmp_path / "input")
    expected = steinbock(root, elements=("table", "cell_labels", "fullres_image"))
    stored = check_all_products("steinbock", root, tmp_path / "available.zarr", expected)

    images = steinbock(root, elements=["fullres_image"])
    metadata = json_object(images.attrs, "spatialdata_io")
    image_records = json_object(metadata, "elements")
    assert set(image_records) == set(images.images)

    for result in (expected, stored):
        assert json_object(result.attrs, "spatialdata_io", "acquisitions") == metadata["acquisitions"]
        elements = json_object(result.attrs, "spatialdata_io", "elements")
        for name, first, pitch in (("a", (0.25, 1.25), (0.5, 2.5)), ("b", (0.5, 1.5), (1, 3))):
            image_key = f"fullres_image_{name}"
            assert elements[image_key] == image_records[image_key] == elements[f"cell_labels_{name}"]
            for raster in (result.images[image_key], result.labels[f"cell_labels_{name}"]):
                check_grid(raster, f"um_{name}", first=first, spacing=pitch)


def test_all_complete_families(tmp_path: Path) -> None:
    write_project(tmp_path)
    (tmp_path / "ome").rename(tmp_path / "hidden")
    result = steinbock(tmp_path, elements="all")
    assert not result.images
    assert len(result.labels) == 2
    assert result.tables

    (tmp_path / "masks").rename(tmp_path / "alternate")
    with pytest.raises(FileNotFoundError) as caught:
        steinbock(tmp_path, elements="all")
    assert caught.value.filename == str(tmp_path / "masks")
    with pytest.raises(ValueError, match="both mask_directory and table_file"):
        steinbock(tmp_path, elements="all", mask_directory="alternate")

    (tmp_path / "cells.h5ad").unlink()
    masks = steinbock(tmp_path, elements="all", mask_directory="alternate")
    assert set(json_object(masks.attrs, "spatialdata_io", "elements")) == {"cell_labels_a", "cell_labels_b"}


def test_docstring_steinbock(tmp_path: Path, run_docstring: RunDocstring) -> None:
    write_project(tmp_path / "project", staged=True)
    run_docstring(steinbock)


def test_exported_planes_cannot_exceed_input_channels(tmp_path: Path) -> None:
    root = write_project(tmp_path, ("a",))
    sidecar = root / "images.csv"
    sidecar.write_text("image,width_px,height_px,num_channels\na.tiff,12,8,1\n", encoding="utf-8")
    with pytest.raises(ReaderFormatError, match=r"num_channels.*a.tiff") as caught:
        steinbock(root, elements=["fullres_image"])
    assert any(str(sidecar) in note for note in caught.value.__notes__)


@pytest.mark.parametrize("source", ["H5AD", "OME"])
def test_measurements_must_fit_even_without_marker_names(tmp_path: Path, source: str) -> None:
    root = write_project(tmp_path, ("a",))
    path = root / "cells.h5ad"
    table = ad.read_h5ad(path)
    table.var = pd.DataFrame(index=["0", "1"])
    if source == "H5AD":
        (root / "images.csv").unlink()
        table.obs["image_num_channels"] = 1
    else:
        tifffile.imwrite(root / "ome/a.ome.tiff", np.zeros((8, 12), dtype=np.float32))
    table.write_h5ad(path)
    with pytest.raises(ReaderFormatError, match=r"2 measured.*a.tiff") as caught:
        steinbock(root, elements=["table"] if source == "H5AD" else None)
    assert any(str(path) in note for note in caught.value.__notes__)
