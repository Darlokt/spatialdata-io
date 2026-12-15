"""ISS exact label parsing, reserved fields and H5AD storage keys."""

from __future__ import annotations

from typing import TYPE_CHECKING

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from spatialdata.models import TableModel

from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.experimental.iss._schemas import label_ids, validate_table
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    "name",
    ["0", "-7", "7.0", " 7", "\u0667", "128", "9" * 5000],
    ids=["background", "negative", "float", "space", "unicode", "signed-overflow", "overlong"],
)
def test_name_grammar(tmp_path: Path, name: str) -> None:
    path = ArtifactFile(tmp_path / "table.h5ad")
    with pytest.raises(ReaderFormatError, match="observation name") as caught:
        label_ids(pd.DataFrame(index=[name]), column=None, label_dtype=np.dtype("int8"), path=path)
    assert caught.value.context == ReaderErrorContext("iss", "table")
    assert caught.value.path == path


@pytest.mark.parametrize(
    "values", [[True], ["7"], [7.0], pd.Categorical([7]), pd.array([pd.NA], dtype="UInt32"), [-1], [0], [128]]
)
def test_invalid_literal_source(tmp_path: Path, values: object) -> None:
    with pytest.raises(ReaderFormatError, match="obs"):
        label_ids(
            pd.DataFrame({"source": values}),
            column="source",
            label_dtype=np.dtype("int8"),
            path=ArtifactFile(tmp_path / "table.h5ad"),
        )


def test_decimal_range_and_literal_name(tmp_path: Path) -> None:
    obs = pd.DataFrame({"ID": pd.array([255], dtype="UInt8")}, index=["0" * 5000 + "1"])
    path = ArtifactFile(tmp_path / "table.h5ad")
    assert label_ids(obs, column=None, label_dtype=np.dtype("uint8"), path=path).tolist() == [1]
    assert label_ids(obs, column="ID", label_dtype=np.dtype("uint8"), path=path).tolist() == [255]
    with pytest.raises(ReaderFormatError, match="missing obs column"):
        label_ids(obs, column="id", label_dtype=np.dtype("uint8"), path=path)


@pytest.mark.parametrize(
    "invalid",
    [
        "no X",
        "empty",
        "duplicate columns",
        "duplicate obs",
        "empty obs",
        "empty var",
        "region",
        "label_id",
        "index",
        POSITIONS_KEY,
        TableModel.ATTRS_KEY,
        "embedding",
    ],
)
def test_invalid_table(tmp_path: Path, invalid: str) -> None:
    table = ad.AnnData(np.ones((2, 2)), obs=pd.DataFrame(index=["7", "2"]))
    if invalid == "no X":
        table.X = None
    elif invalid == "empty":
        table = table[:0].copy()
    elif invalid == "duplicate columns":
        table.var = pd.DataFrame([[1, 2], [3, 4]], index=table.var_names, columns=["a", "a"])
    elif invalid == "duplicate obs":
        table.obs_names = ["7", "7"]
    elif invalid == "empty obs":
        table.obs_names = ["", "2"]
    elif invalid == "empty var":
        table.var_names = ["a", ""]
    elif invalid in ("region", "label_id"):
        table.obs[invalid] = [7, 2]
    elif invalid == "index":
        table.obs_names.name = "region"
    elif invalid == "embedding":
        table.obsm["spatial"] = table.obsm["Spatial_Source"] = np.ones((2, 2))
    else:
        table.uns[invalid] = {}
    with pytest.raises(ReaderFormatError, match=r"table\.h5ad"):
        validate_table(table, path=ArtifactFile(tmp_path / "table.h5ad"), label_id_column=None)
