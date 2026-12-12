"""Tong Li's Cartana ISS v1 example, https://zenodo.org/records/10887810."""

from __future__ import annotations

from typing import TYPE_CHECKING

import h5py
import numpy as np
import tifffile
from scipy import sparse
from spatialdata.models import get_table_keys

from spatialdata_io.experimental import iss

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pytest_mock import MockerFixture


def test_cartana_field(require_test_dataset: Callable[[str], Path]) -> None:
    root = require_test_dataset("iss_cartana")
    result = iss(root)
    assert result.coordinate_systems == ["image_pixels"]
    image = result.images["fullres_image"]
    assert image.shape == (5, 856, 888)
    assert image.c.values.tolist() == [f"C:{i}" for i in range(5)]
    raw = tifffile.imread(root / "raw.ome.tif")
    labels = tifffile.imread(root / "label.ome.tif")
    np.testing.assert_array_equal(image.data.compute(), raw, strict=True)
    np.testing.assert_array_equal(raw[0], raw[4])
    np.testing.assert_array_equal(result.labels["cell_labels"].data.compute(), labels, strict=True)
    table = result.tables["table"]
    assert get_table_keys(table) == ("cell_labels", "region", "label_id")
    ids = set(table.obs["label_id"])
    segmented = set(np.unique(labels)) - {0}
    assert ids < segmented
    assert len(segmented) == 215
    assert len(segmented - ids) == 91
    assert labels[100, 10] == 43494
    assert 43494 in ids
    assert labels[400, 500] == 39002
    assert 39002 not in ids
    np.testing.assert_array_equal(raw[:, 100, 10], [1097, 6016, 129, 123, 1097])
    np.testing.assert_array_equal(raw[:, 400, 500], [434, 553, 134, 131, 434])
    assert table.shape == (124, 12963)
    assert table.uns["X_name"] == "imputed"
    assert table.var["is_celltype"].sum() == 60
    assert isinstance(table.X, sparse.csr_array)
    assert table.X.has_canonical_format
    assert table.X.nnz == 682893
    assert table.X.dtype == np.dtype("float32")
    with h5py.File(root / "iss.h5ad", "r") as source:
        for key, names in [("obs", table.obs_names), ("var", table.var_names)]:
            group = source[key]
            assert names.tolist() == group[group.attrs["_index"]].asstr()[:].tolist()
        np.testing.assert_array_equal(table.obs["label_id"], table.obs_names.astype(int))
        for flag in ("is_gene", "is_celltype"):
            np.testing.assert_array_equal(table.var[flag], source[f"var/{flag}"][:])
        np.testing.assert_array_equal(table.obsm["spatial_source"], source["obsm/spatial"][:], strict=True)
        for i, row in enumerate(source["X"]):
            indices = np.flatnonzero(row)
            span = slice(table.X.indptr[i], table.X.indptr[i + 1])
            np.testing.assert_array_equal(table.X.indices[span], indices)
            np.testing.assert_array_equal(table.X.data[span], row[indices], strict=True)


def test_mask_crop(require_test_dataset: Callable[[str], Path], mocker: MockerFixture) -> None:
    root = require_test_dataset("iss_cartana")
    path = root / "label.ome.tif"
    with tifffile.TiffFile(path) as file:
        page = file.pages.first
        assert page.compression == 8
        strips = [(start, start + size) for start, size in zip(page.dataoffsets, page.databytecounts, strict=True)]
    assert len(strips) == 24
    expected = tifffile.imread(path)[100:104, 10:14]
    read = tifffile.FileHandle.read
    touched = set()

    def track(handle: tifffile.FileHandle, size: int = -1, /) -> bytes:
        start = handle.tell()
        data = read(handle, size)
        touched.update(i for i, (lo, hi) in enumerate(strips) if max(lo, start) < min(hi, start + len(data)))
        return data

    mocker.patch.object(tifffile.FileHandle, "read", new=track)
    mask = iss(root, elements=("cell_labels",), chunks=(1, 128, 128), scale_factors=()).labels["cell_labels"]
    assert not touched
    np.testing.assert_array_equal(mask.data[100:104, 10:14].compute(scheduler="synchronous"), expected, strict=True)
    assert 100 // 36 in touched
    assert len(touched) < len(strips)
