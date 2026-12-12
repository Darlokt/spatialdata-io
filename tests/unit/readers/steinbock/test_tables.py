"""Names, ownership, sparse normalization and exact table destinations."""

from __future__ import annotations

from typing import TYPE_CHECKING

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.steinbock._tables import _prepare_names, link_table, read_table

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


def test_missing_h5ad_column(tmp_path: Path, mocker: MockerFixture) -> None:
    path = ArtifactFile(tmp_path / "cells.h5ad")
    ad.AnnData(obs=pd.DataFrame({"Image": ["a.tiff"]}, index=["a"])).write_h5ad(path)
    with h5py.File(path, "a") as source:
        del source["obs/Image"]
    opened = mocker.spy(h5py, "File")
    with pytest.raises(KeyError) as exc:
        read_table(path, {})
    assert not opened.spy_return.id.valid
    assert any("steinbock" in note and str(path) in note for note in exc.value.__notes__)


def test_read_failure(tmp_path: Path) -> None:
    path = ArtifactFile(tmp_path / "broken.h5ad")
    path.write_bytes(b"not HDF5")
    with pytest.raises(OSError, match=r"signature|open") as exc:
        read_table(path, {})
    assert any("steinbock" in note and str(path) in note for note in exc.value.__notes__)
    path.unlink()


@pytest.mark.parametrize("name", ["cell_id", "region", "spatial_frame", "spatial_pixel_frame"])
def test_occupied_names(tmp_path: Path, name: str) -> None:
    obs = pd.DataFrame({name: ["original"]}, index=["a"])
    var = pd.DataFrame(index=["b"])
    with pytest.raises(ReaderFormatError, match=name):
        _prepare_names(ad.AnnData(obs=obs, var=var), obs, var, ArtifactFile(tmp_path / "cells.h5ad"), [name])


@pytest.mark.parametrize("axis", ["obs", "var"])
def test_sanitized_name_conflicts_with_index(tmp_path: Path, axis: str) -> None:
    obs = pd.DataFrame(index=["a"])
    var = pd.DataFrame(index=["b"])
    frame = obs if axis == "obs" else var
    frame["note a"] = "original"
    frame.index.name = "note_a"
    with pytest.warns(UserWarning, match=r"note a"), pytest.raises(ReaderFormatError, match=rf"{axis}.*note a.*note_a"):
        _prepare_names(
            ad.AnnData(obs=obs, var=var), obs, var, ArtifactFile(tmp_path / "cells.h5ad"), ["region", "cell_id"]
        )
    assert list(frame.columns) == ["note a"]


@pytest.mark.parametrize("name", ["region", "cell_id"])
def test_generated_name_conflicts_with_index(tmp_path: Path, name: str) -> None:
    obs = pd.DataFrame(index=pd.Index(["a"], name=name))
    var = pd.DataFrame(index=["b"])
    with pytest.raises(ReaderFormatError, match=rf"index.*{name}"):
        _prepare_names(
            ad.AnnData(obs=obs, var=var), obs, var, ArtifactFile(tmp_path / "cells.h5ad"), ["region", "cell_id"]
        )


def test_reserved_names_and_source_embedding(tmp_path: Path) -> None:
    obs = pd.DataFrame({"IMAGE": ["note"], "Image": ["a.tiff"], "image": ["a.tiff"]}, index=["object"])
    var = pd.DataFrame({"Final Concentration / Dilution": ["value"]}, index=["marker"])
    table = ad.AnnData(obs=obs, var=var, uns={"my note": {"nested key": 2}})
    table.obsm["spatial"] = np.array([[2, 5]])
    with pytest.warns(UserWarning, match=r"Steinbock"):
        _prepare_names(table, obs, var, ArtifactFile(tmp_path / "cells.h5ad"), ["region", "cell_id"])
    assert obs["Image"].tolist() == ["a.tiff"]
    assert obs.iloc[0, 0] == "note"
    assert "image" not in obs
    assert var.columns.tolist() == ["Final_Concentration___Dilution"]
    assert table.uns["my_note"] == {"nested key": 2}
    assert "spatial" not in table.obsm
    np.testing.assert_array_equal(table.obsm["spatial_source"], [[2, 5]])


@pytest.mark.parametrize("slot", ["X", "counts"])
def test_nonfinite_expression(tmp_path: Path, slot: str) -> None:
    table = ad.AnnData(sparse.csr_array([[1.0]]))
    bad = sparse.csr_array([[np.inf]])
    if slot == "X":
        table.X = bad
    else:
        table.layers[slot] = bad
    with pytest.raises(ValueError, match=r"finite"):
        link_table(table, ArtifactFile(tmp_path / "cells.h5ad"))
