"""Atera writer validation independent of reader discovery and parsing."""

from __future__ import annotations

from errno import ENOSPC
from typing import TYPE_CHECKING
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
import zarr
from anndata import AnnData
from scipy.sparse import csr_array
from spatialdata import SpatialData
from zarr.storage import ZipStore

from spatialdata_io.writers import write_atera_cell_feature_matrix
from spatialdata_io.writers.atera import _cell_feature_matrix

if TYPE_CHECKING:
    from pathlib import Path

    from zarr.core.buffer import Buffer

pytestmark = pytest.mark.atera


@pytest.fixture
def table() -> AnnData:
    obs = pd.DataFrame(
        {
            "barcode": ["a", "b"],
            "cell_id": [2**53 + 1, 4],
            "cluster": pd.Categorical(["A", "B"]),
            "centroid_column": [1.5, 2.0],
            "centroid_row": [3.0, 4.0],
        },
        index=["a", "b"],
    )
    var = pd.DataFrame(
        {
            "feature_id": ["id1", "id2"],
            "feature_name": ["G", "G"],
            "feature_type": ["Gene Expression", "Negative Control Probe"],
        },
        index=["id1", "id2"],
    )
    return AnnData(X=csr_array(np.array([[0, 1], [2, 0]], dtype=np.int32)), obs=obs, var=var)


@pytest.mark.parametrize(
    ("dtype", "bad"),
    [
        ("float32", 1.5),
        ("float32", 2**31),
        ("float64", np.nan),
        ("float64", np.inf),
        ("int64", -1),
        ("int64", -(2**31) - 1),
        ("int64", 2**31),
        ("uint64", 2**64 - 1),
    ],
)
def test_bad_count(tmp_path: Path, table: AnnData, dtype: str, bad: float) -> None:
    assert isinstance(table.X, csr_array)
    counts = table.X.astype(np.dtype(dtype))
    counts.data[-1] = bad
    table.X = counts
    output = tmp_path / "invalid.zip"
    with pytest.raises(ValueError, match=r"int32|finite"):
        write_atera_cell_feature_matrix(table, output)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("nnz", [0, 4, 5])
def test_count_batches(tmp_path: Path, table: AnnData, monkeypatch: pytest.MonkeyPatch, nnz: int) -> None:
    monkeypatch.setattr(_cell_feature_matrix, "_CHUNK_SIZE", 1)
    matrix = csr_array(
        (
            np.array([0, 2**31 - 1, 0, 0, 7][:nnz], np.int64),
            np.array([0, 1, 0, 1, 0][:nnz], np.int32),
            np.minimum([0, 2, 4, 5], nnz),
        ),
        shape=(3, 2),
    )
    obs = pd.DataFrame({"barcode": ["a", "b", "c"], "cell_id": [1, 2, 3]}, index=["a", "b", "c"])
    data = AnnData(X=matrix, obs=obs, var=table.var)
    path = write_atera_cell_feature_matrix(data, tmp_path / "out.zip")
    with ZipFile(path) as archive:
        assert len(archive.namelist()) == len(set(archive.namelist()))
    with ZipStore(path, mode="r") as store:
        group = zarr.open_group(store, mode="r")
        for name in ("data", "indices", "indptr"):
            node = group[f"X/{name}"]
            assert isinstance(node, zarr.Array)
            assert node.chunks == (1,)
            np.testing.assert_array_equal(node[:], getattr(matrix, name))
    if nnz == 5:
        matrix.data[-1] = -1
        with pytest.raises(ValueError, match="nonnegative"):
            write_atera_cell_feature_matrix(data, tmp_path / "bad.zip")
        assert list(tmp_path.iterdir()) == [path]


def test_borrowed_layer_and_annotations(tmp_path: Path, table: AnnData) -> None:
    counts = csr_array((np.array([3, 4, 5]), [1, 0, 1], [0, 3, 3]), shape=(2, 2))
    table.layers["raw"] = counts
    table.uns["cluster_colors"] = ["#000000", "#FF0000"]
    table.obsm["embedding"] = np.array([[1], [2]])
    original = table.copy()
    path = write_atera_cell_feature_matrix(table, tmp_path / "out.zip", x_layer="raw", major_axis="feature")
    with ZipStore(path, mode="r") as store:
        node = zarr.open_group(store, mode="r")["X/data"]
        assert isinstance(node, zarr.Array)
        np.testing.assert_array_equal(node[:], [4, 8])
    counts.data[-1] = -10
    with pytest.raises(ValueError, match="nonnegative"):
        write_atera_cell_feature_matrix(table, tmp_path / "bad.zip", x_layer="raw")
    np.testing.assert_array_equal(counts.data, [3, 4, -10])
    np.testing.assert_array_equal(counts.indices, [1, 0, 1])
    np.testing.assert_array_equal(counts.indptr, [0, 3, 3])
    assert table.layers["raw"] is counts
    assert isinstance(table.X, csr_array)
    np.testing.assert_array_equal(table.X.data, [1, 2])
    assert isinstance(table.obs, pd.DataFrame)
    assert isinstance(original.obs, pd.DataFrame)
    assert isinstance(table.var, pd.DataFrame)
    assert isinstance(original.var, pd.DataFrame)
    pd.testing.assert_frame_equal(table.obs, original.obs)
    pd.testing.assert_frame_equal(table.var, original.var)
    assert table.uns == original.uns
    np.testing.assert_array_equal(table.obsm["embedding"], original.obsm["embedding"])


def test_chunk_failure(tmp_path: Path, table: AnnData, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "out.zip"
    write = ZipStore.set

    async def fail(store: ZipStore, key: str, value: Buffer) -> None:
        if key == "X/indices/0":
            assert not path.exists()
            raise OSError(ENOSPC, "No space left")
        await write(store, key, value)

    monkeypatch.setattr(ZipStore, "set", fail)
    with pytest.raises(OSError, check=lambda error: error.errno == ENOSPC):
        write_atera_cell_feature_matrix(table, path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("race", [False, True])
def test_publication_after_close(
    tmp_path: Path, table: AnnData, monkeypatch: pytest.MonkeyPatch, *, race: bool
) -> None:
    path = tmp_path / "out.zip"
    close = ZipStore.close

    def finish(store: ZipStore) -> None:
        close(store)
        assert not path.exists()
        if race:
            path.write_bytes(b"other writer")
        else:
            raise OSError(ENOSPC, "No space left")

    monkeypatch.setattr(ZipStore, "close", finish)
    with pytest.raises(FileExistsError if race else OSError) as exc:
        write_atera_cell_feature_matrix(table, path)
    if race:
        assert path.read_bytes() == b"other writer"
        assert list(tmp_path.iterdir()) == [path]
    else:
        assert exc.value.errno == ENOSPC
        assert not list(tmp_path.iterdir())


def test_dangling_output_link(tmp_path: Path, table: AnnData) -> None:
    path = tmp_path / "out.zip"
    path.symlink_to(tmp_path / "absent")
    with pytest.raises(FileExistsError):
        write_atera_cell_feature_matrix(table, path)
    assert path.is_symlink()
    assert not path.exists()


def test_matrix_selection_and_missing_data(tmp_path: Path, table: AnnData) -> None:
    data = SpatialData(tables={"table": table})
    path = tmp_path / "proposed.zip"
    with pytest.raises(ValueError, match="Missing Atera table"):
        write_atera_cell_feature_matrix(data, path, table_name="absent")
    with pytest.raises(ValueError, match="table_name"):
        write_atera_cell_feature_matrix(table, path, table_name="absent")
    with pytest.raises(ValueError, match="Missing raw count layer"):
        write_atera_cell_feature_matrix(data, path, x_layer="raw")
    table.X = None
    with pytest.raises(TypeError, match="in-memory"):
        write_atera_cell_feature_matrix(table, path)
    assert not path.exists()


@pytest.mark.parametrize(
    ("column", "values", "reason"),
    [
        ("cell_id", [1, 1], "cell_id"),
        ("cell_id", [1, -1], "cell_id"),
        ("barcode", ["b", "a"], "barcode"),
        ("centroid_row", [1.0, np.inf], "centroid_row"),
        ("../invalid", ["run", "control"], "Zarr array name"),
        ("batch", ["run", None], "batch"),
        ("qc", pd.array([None, 2**60 + 1], dtype="UInt64"), "missing integer"),
    ],
)
def test_invalid_observations(
    tmp_path: Path,
    table: AnnData,
    column: str,
    values: list[int] | list[float] | list[str | None] | pd.api.extensions.ExtensionArray,
    reason: str,
) -> None:
    assert isinstance(table.obs, pd.DataFrame)
    table.obs[column] = values
    path = tmp_path / "out.zip"
    with pytest.raises(ValueError, match=reason):
        write_atera_cell_feature_matrix(table, path)
    assert not path.exists()


def test_feature_identity(tmp_path: Path, table: AnnData) -> None:
    path = tmp_path / "out.zip"
    assert isinstance(table.var, pd.DataFrame)
    table.var_names = ["id2", "id1"]
    with pytest.raises(ValueError, match="feature_id"):
        write_atera_cell_feature_matrix(table, path)
    table.var_names = ["id1", "id2"]
    table.var["feature_name"] = ["", "A"]
    with pytest.raises(ValueError, match="feature_name"):
        write_atera_cell_feature_matrix(table, path)
    del table.var["feature_id"]
    with pytest.raises(ValueError, match="feature_id"):
        write_atera_cell_feature_matrix(table, path)


def test_analysis_metadata(tmp_path: Path, table: AnnData) -> None:
    path = tmp_path / "out.zip"
    table.uns["atera"] = {"clusterings": '{"name":"incomplete"}'}
    with pytest.raises(ValueError, match="clusterings"):
        write_atera_cell_feature_matrix(table, path)
    del table.uns["atera"]
    table.obsm["invalid"] = np.zeros((2, 1, 1))
    with pytest.raises(ValueError, match="invalid"):
        write_atera_cell_feature_matrix(table, path)
    del table.obsm["invalid"]
    table.uns["cluster_colors"] = ["#eee"]
    with pytest.raises(ValueError, match="color"):
        write_atera_cell_feature_matrix(table, path)
    assert not path.exists()
