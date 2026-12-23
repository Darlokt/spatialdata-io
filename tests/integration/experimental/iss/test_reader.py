"""Composition of lazy ISS rasters and the linked, possibly filtered H5AD population."""

from __future__ import annotations

from typing import TYPE_CHECKING

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import tifffile
from anndata.tests.helpers import assert_equal
from dask.callbacks import Callback
from scipy import sparse
from spatialdata import read_zarr
from spatialdata.models import get_table_keys
from xarray import DataTree

from spatialdata_io import __version__
from spatialdata_io.experimental import iss
from spatialdata_io.readers._utils.errors import ReaderFormatError
from tests.integration._coordinates import before_and_after, check_grid
from tests.integration._elements import check_all_products
from tests.integration.experimental.iss._fixtures import write_iss_dataset

if TYPE_CHECKING:
    from pathlib import Path

    from tests.integration._docstrings import RunDocstring
    from tests.integration.experimental.iss._fixtures import IssDataset


def test_selected_products_and_calibration(iss_dataset: IssDataset, tmp_path: Path) -> None:
    root = iss_dataset.root
    (root / "iss.h5ad").write_bytes(b"broken")
    pair = iss(root, elements=("cell_labels", "fullres_image"))
    assert not pair.tables
    for raster in (pair.images["fullres_image"], pair.labels["cell_labels"]):
        check_grid(raster, "global", first=(0.15, 0.35), spacing=(0.3, 0.7))
    (root / "label.ome.tif").unlink()
    with pytest.warns(UserWarning, match="iss.*OME XY.*image_pixels"):
        image = iss(root, elements=("fullres_image",))
    assert not image.labels
    assert not image.tables
    for data in before_and_after(image, tmp_path / "pixels.zarr"):
        assert data.coordinate_systems == ["image_pixels"]
        check_grid(data.images["fullres_image"], "image_pixels", first=(0.5, 0.5), spacing=(1, 1))
    np.testing.assert_array_equal(image.images["fullres_image"].data.compute(), iss_dataset.raw, strict=True)


def test_lazy_pyramid_and_source_order(iss_dataset: IssDataset, tmp_path: Path) -> None:
    tasks = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        result = iss(iss_dataset.root, chunks=(1, 16, 16), scale_factors=(2,))
    assert tasks == []
    assert result.attrs == {"spatialdata_io_reader": "iss", "spatialdata_io_software_version": __version__}
    store = tmp_path / "pyramid.zarr"
    result.write(store)
    for source in (result, read_zarr(store)):
        for model, expected in [
            (source.images["fullres_image"], iss_dataset.raw),
            (source.labels["cell_labels"], iss_dataset.labels),
        ]:
            assert isinstance(model, DataTree)
            assert list(model.children) == ["scale0", "scale1"]
            check_grid(model, "global", first=(0.15, 0.35), spacing=(0.3, 0.7))
            native = model["scale0"]["image"]
            assert native.data.chunksize[-2:] == (16, 16)
            np.testing.assert_array_equal(native.data.compute(), expected, strict=True)
        assert source.images["fullres_image"]["scale0"]["image"].c.to_numpy().tolist() == ["DAPI", "CD3", "CD4"]
        table = source.tables["table"]
        assert table.obs_names.tolist() == ["7", "2"]
        assert table.var_names.tolist() == ["GeneB", "GeneA", "GeneC"]
        np.testing.assert_array_equal(table.obs["label_id"], np.array([7, 2], dtype="u2"), strict=True)
        assert get_table_keys(table) == ("cell_labels", "region", "label_id")


def test_annotation_and_embedding_roundtrip(iss_dataset: IssDataset, tmp_path: Path) -> None:
    path = iss_dataset.root / "iss.h5ad"
    table = ad.read_h5ad(path)
    assert isinstance(table.obs, pd.DataFrame)
    table.obs.insert(0, "Segmentation ID", np.array([2, 7], dtype=np.int8))
    table.obs["qc"] = pd.array([True, None], dtype="boolean")
    table.var["score"] = pd.array([None, -3, 1], dtype="Int16")
    table.layers["dense"] = np.arange(6).reshape(2, 3)
    table.obsp["pairs"] = sparse.eye_array(2, format="csr")
    table.varp["pairs"] = sparse.eye_array(3, format="csr")
    table.raw = ad.AnnData(
        sparse.csr_array(np.ones((2, 1))), obs=table.obs.copy(), var=pd.DataFrame(index=["raw_gene"])
    )
    table.write_h5ad(path)
    original = path.read_bytes()
    with pytest.warns(UserWarning, match="Segmentation ID"):
        result = iss(iss_dataset.root, label_id_column="Segmentation ID")
    store = tmp_path / "linked.zarr"
    result.write(store)
    reopened = read_zarr(store).tables["table"]
    assert path.read_bytes() == original
    assert next(iter(reopened.obs)) == "Segmentation_ID"
    np.testing.assert_array_equal(reopened.obs["Segmentation_ID"], np.array([2, 7], dtype="i1"), strict=True)
    np.testing.assert_array_equal(reopened.obs["label_id"], np.array([2, 7], dtype="u2"), strict=True)
    assert reopened.obs["region"].tolist() == ["cell_labels"] * 2
    for actual, original in ((reopened.obs["qc"], table.obs["qc"]), (reopened.var["score"], table.var["score"])):
        assert isinstance(actual, pd.Series)
        assert isinstance(original, pd.Series)
        pd.testing.assert_series_equal(actual, original)
    for saved in (result.tables["table"], reopened):
        assert "spatial" not in saved.obsm
        assert "spatialdata_io_positions" not in saved.uns
        np.testing.assert_array_equal(saved.obsm["spatial_source"], table.obsm["spatial"], strict=True)
    np.testing.assert_array_equal(reopened.layers["dense"], table.layers["dense"], strict=True)
    assert reopened.raw is not None
    assert reopened.raw.var_names.tolist() == ["raw_gene"]
    assert_equal(reopened.obsp["pairs"], table.obsp["pairs"])
    assert_equal(reopened.varp["pairs"], table.varp["pairs"])


def test_disambiguation_detects_varm_storage_collision(iss_dataset: IssDataset, tmp_path: Path) -> None:
    path = iss_dataset.root / "iss.h5ad"
    table = ad.read_h5ad(path)
    table.var.index = pd.Index(["g", "h", "g"], name="target")
    table.varm["annotation"] = pd.DataFrame({"target": table.var_names, "score": [1, 2, 3]}, index=table.var_names)
    table.write_h5ad(path, convert_strings_to_categoricals=False)
    with pytest.raises(ReaderFormatError, match=r"varm.*annotation.*target"):
        iss(iss_dataset.root)
    with pytest.warns(UserWarning, match="Variable names are not unique"):
        result = iss(iss_dataset.root, make_var_names_unique=False)
    store = tmp_path / "original.zarr"
    second = tmp_path / "original.h5ad"
    result.tables["table"].write_h5ad(second, convert_strings_to_categoricals=False)
    result.write(store)
    with pytest.warns(UserWarning, match="Variable names are not unique"):
        reopened = (ad.read_h5ad(second), read_zarr(store).tables["table"])
    for restored in reopened:
        assert restored.var_names.tolist() == ["g", "h", "g"]
        assert_equal(restored.varm["annotation"], table.varm["annotation"])


@pytest.mark.parametrize("column", [None, "id"])
def test_unsigned_extremes(iss_dataset: IssDataset, tmp_path: Path, column: str | None) -> None:
    root = iss_dataset.root
    values = np.array([2**64 - 1, 2**53 + 1], dtype=np.uint64)
    tifffile.imwrite(root / "mask.tif", values.reshape(2, 1))
    table = ad.read_h5ad(root / "iss.h5ad")
    if column:
        table.obs[column] = values
    else:
        table.obs_names = [str(n) for n in values]
    table.write_h5ad(root / "iss.h5ad")
    result = iss(root, elements=("table", "cell_labels"), cell_labels_file="mask.tif", label_id_column=column)
    store = tmp_path / "wide.zarr"
    result.write(store)
    restored = read_zarr(store)
    np.testing.assert_array_equal(restored.tables["table"].obs["label_id"], values, strict=True)
    np.testing.assert_array_equal(restored.labels["cell_labels"].data.compute(), values[:, None], strict=True)


def test_membership_is_not_inferred(iss_dataset: IssDataset) -> None:
    path = iss_dataset.root / "iss.h5ad"
    source = ad.read_h5ad(path)
    source.obs_names = ["007", "42"]
    source.write_h5ad(path)
    result = iss(iss_dataset.root)
    assert result.tables["table"].obs["label_id"].tolist() == [7, 42]
    source.obs_names = ["7", "007"]
    source.write_h5ad(path)
    with pytest.raises(ValueError, match=r"unique|duplicate"):
        iss(iss_dataset.root)


@pytest.mark.parametrize("overflow", [False, True])
def test_duplicate_report_only_after_both_slots_succeed(
    iss_dataset: IssDataset, recwarn: pytest.WarningsRecorder, *, overflow: bool
) -> None:
    path = iss_dataset.root / "iss.h5ad"
    source = ad.read_h5ad(path)
    source.X = sparse.csr_array((np.array([100, 100, 7], dtype=np.int8), [0, 0, 2], [0, 2, 3]), shape=source.shape)
    data = np.array([2**64 - 1, 1, 7], dtype=np.uint64) if overflow else np.array([150, 150, 7], dtype=np.uint8)
    source.layers["counts"] = sparse.csc_array((data, [0, 0, 1], [0, 2, 2, 3]), shape=source.shape)
    source.write_h5ad(path)
    if overflow:
        with pytest.raises(ValueError, match="uint64 arithmetic"):
            iss(iss_dataset.root)
        assert not any("combined" in str(w.message) for w in recwarn)
        return
    table = iss(iss_dataset.root).tables["table"]
    messages = [str(w.message) for w in recwarn if "combined" in str(w.message)]
    assert len(messages) == 1
    assert "in X" in messages[0]
    assert "layers['counts']" in messages[0]
    for slot, total in [(table.X, 200), (table.layers["counts"], 300)]:
        assert isinstance(slot, sparse.csr_array)
        assert slot.has_canonical_format
        assert slot.dtype == np.dtype("float32")
        np.testing.assert_array_equal(slot.data, [total, 7])


def test_all_available_products(tmp_path: Path) -> None:
    root = tmp_path / "input"
    write_iss_dataset(root)
    expected = iss(root, elements=("fullres_image", "cell_labels", "table"))
    check_all_products("iss", root, tmp_path / "available.zarr", expected)


def test_all_requires_the_table_target(tmp_path: Path) -> None:
    root = write_iss_dataset(tmp_path / "field").root
    (root / "label.ome.tif").unlink()
    with pytest.raises(ReaderFormatError, match="cell_labels"):
        iss(root, elements="all")
    (root / "iss.h5ad").unlink()
    assert list(iss(root, elements="all").images) == ["fullres_image"]
    with pytest.raises(FileNotFoundError):
        iss(root)
    with pytest.raises(FileNotFoundError):
        iss(root, elements="all", table_file="missing.h5ad")
    (root / "raw.ome.tif").unlink()
    with pytest.raises(ReaderFormatError, match="no available"):
        iss(root, elements="all")


def test_docstring_iss(tmp_path: Path, run_docstring: RunDocstring) -> None:
    write_iss_dataset(tmp_path / "field")
    with pytest.warns(UserWarning, match="no complete OME XY calibration"):
        run_docstring(iss)
