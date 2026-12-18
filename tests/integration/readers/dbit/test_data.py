"""Validate experimental DBiT-seq counts with the authors' actual barcode map."""

from __future__ import annotations

from typing import TYPE_CHECKING

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from spatialdata import read_zarr
from spatialdata.models import get_table_keys

from spatialdata_io.readers.dbit import dbit
from tests._assertions import numeric_array

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def _prepare_layout(source_root: Path, destination: Path) -> ad.AnnData:
    """Restore nucleotide identifiers in the published coordinate-indexed H5AD."""
    table = ad.read_h5ad(source_root / "source.h5ad")
    barcode_map = pd.read_csv(
        source_root / "barcode_coordinates.tsv",
        sep="\t",
        header=None,
        names=["barcode", "B", "A"],
        dtype={"barcode": str, "B": np.int64, "A": np.int64},
    )
    assert barcode_map.shape == (2500, 3)
    assert barcode_map["barcode"].str.fullmatch("[ACGT]{16}").all()

    barcode_map["source_id"] = barcode_map["B"].astype(str) + "x" + barcode_map["A"].astype(str)
    lookup = barcode_map.set_index("source_id")["barcode"]
    assert lookup.index.is_unique
    assert lookup.is_unique
    assert table.obs_names.isin(lookup.index).all()

    coordinates = np.asarray([name.split("x") for name in table.obs_names], dtype=np.int64)
    np.testing.assert_array_equal(table.obsm["spatial"], coordinates)

    # The published mapping's first coordinate indexes the first eight bases
    # (B), and its second indexes the last eight (A). Retain that source frame.
    table.obs["source_coordinate_id"] = table.obs_names
    table.obs_names = lookup.loc[table.obs_names].tolist()

    # Preserve the archived raw counts and all features. The reader owns the
    # conversion from the source's dense expression to canonical sparse output.
    counts = table.X
    assert isinstance(counts, np.ndarray)
    assert counts.shape == (936, 22802)
    assert counts.dtype == np.float32

    destination.mkdir()
    table.write_h5ad(destination / "mouse_e10.h5ad")

    # Collapse the full 50-by-50 pairing map into its two original barcode axes.
    axis_lines: list[str] = []
    for axis, selection in (("A", slice(8, 16)), ("B", slice(0, 8))):
        axis_map = barcode_map[[axis, "barcode"]].copy()
        axis_map["barcode"] = axis_map["barcode"].str.slice(selection.start, selection.stop)
        axis_map = axis_map.drop_duplicates().sort_values(axis)
        assert axis_map[axis].tolist() == list(range(1, 51))
        axis_lines.extend(f"{axis}{position}\t{sequence}\n" for position, sequence in axis_map.itertuples(index=False))

    (destination / "barcode_list.txt").write_text("".join(axis_lines), encoding="utf-8")
    return table


def test_prepared_mouse_e10(require_test_dataset: Callable[[str], Path], tmp_path: Path) -> None:
    """Check all paired positions and expression against unmodified source axes."""
    root = require_test_dataset("dbit_mouse_e10")
    with pytest.raises(FileNotFoundError) as caught:
        dbit(root)
    assert caught.value.filename == str(root.resolve() / "barcode_list.txt")
    prepared = tmp_path / "prepared"
    source = _prepare_layout(root, prepared)
    result = dbit(prepared)
    assert not result.images
    source_counts = numeric_array(source.X)
    counts = sparse.csr_array(source_counts)
    assert counts.nnz == 3_903_498
    xy = numeric_array(source.obsm["spatial"])
    assert (xy[:, 0] != xy[:, 1]).sum() == 920
    assert isinstance(result.tables["table"].X, sparse.csr_array)
    result.write(tmp_path / "out.zarr")
    for data in (result, read_zarr(tmp_path / "out.zarr")):
        table = data.tables["table"]
        assert table.shape == (936, 22802)
        assert table.obs_names.equals(source.obs_names)
        assert get_table_keys(table) == ("spot_squares", "region", "spot_id")
        assert table.obs["spot_id"].tolist() == source.obs_names.tolist()
        assert isinstance(table.obs, pd.DataFrame)
        np.testing.assert_array_equal(table.obs[["array_B", "array_A"]], xy)
        np.testing.assert_array_equal(table.obsm["spatial_source"], xy)
        np.testing.assert_array_equal(table.obsm["spatial_grid"], xy - 0.5)
        squares = data.shapes["spot_squares"].loc[source.obs_names]
        np.testing.assert_array_equal(squares.centroid.get_coordinates(), xy - 0.5)
        assert isinstance(table.X, sparse.csr_array | sparse.csr_matrix)
        assert table.X.has_canonical_format
        np.testing.assert_array_equal(table.X.data, counts.data, strict=True)
        np.testing.assert_array_equal(table.X.indices, counts.indices)
        np.testing.assert_array_equal(table.X.indptr, counts.indptr)
        assert isinstance(table.var, pd.DataFrame)
        assert isinstance(source.var, pd.DataFrame)
        pd.testing.assert_frame_equal(table.var, source.var)
        assert isinstance(source.obs, pd.DataFrame)
        pd.testing.assert_series_equal(table.obs["leiden"], source.obs["leiden"])
        assert table.uns["hvg"] == source.uns["hvg"] == {"flavor": "seurat"}
        pd.testing.assert_frame_equal(table.uns["moranI"], source.uns["moranI"])
        np.testing.assert_array_equal(table.obsm["X_pca"], source.obsm["X_pca"])
        np.testing.assert_array_equal(table.varm["PCs"], source.varm["PCs"])
        for key in ("distances", "connectivities"):
            graph = table.obsp[key]
            reference = source.obsp[key]
            assert isinstance(graph, sparse.csr_array | sparse.csr_matrix)
            assert isinstance(reference, sparse.csr_array | sparse.csr_matrix)
            np.testing.assert_array_equal(graph.indptr, reference.indptr)
            np.testing.assert_array_equal(graph.indices, reference.indices)
            np.testing.assert_array_equal(graph.data, reference.data, strict=True)
