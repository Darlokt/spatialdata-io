"""Public options, successful assembly and warning ownership."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import anndata as ad
import numpy as np
import pytest
from scipy import sparse

from spatialdata_io import curio
from spatialdata_io.readers._utils.errors import ReaderFormatError

if TYPE_CHECKING:
    from pathlib import Path


def test_invalid_options_precede_io(tmp_path: Path) -> None:
    absent = tmp_path / "absent"
    with pytest.raises(TypeError, match="analysis"):
        curio(absent, analysis=1)  # pyrefly: ignore[bad-argument-type]  # Deliberately pass a truthy non-bool.
    with pytest.raises(ValueError, match="path_policy"):
        curio(absent, path_policy="invalid")  # pyrefly: ignore[bad-argument-type]  # Runtime validation of untyped callers.


def test_duplicate_warning_only_after_success(tmp_path: Path) -> None:
    path = tmp_path / "run_anndata.h5ad"
    table = ad.AnnData(
        sparse.csc_array((np.array([100, 100], dtype=np.int8), np.array([0, 0]), np.array([0, 2])), shape=(1, 1))
    )
    table.write_h5ad(path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ReaderFormatError, match="X_spatial"):
            curio(tmp_path)
    table.obsm["X_spatial"] = np.array([[1, 2]])
    table.write_h5ad(path)
    with pytest.warns(UserWarning, match="run_anndata.h5ad.*combined.*X.*promoted") as caught:
        result = curio(tmp_path).tables["table"]
    assert len(caught) == 1
    assert caught[0].filename == __file__
    assert isinstance(result.X, sparse.csr_array)
    assert result.X.dtype == np.dtype(np.float32)
    assert result.X[0, 0] == 200
    source = ad.read_h5ad(path).X
    assert isinstance(source, (sparse.csc_matrix, sparse.csc_array))
    np.testing.assert_array_equal(source.data, [100, 100])
