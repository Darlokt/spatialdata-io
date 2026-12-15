"""Check eager H5AD ownership, decoding diagnostics and palette associations."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
from anndata._io.specs.registry import IORegistryError

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers._utils.table.h5ad import CategoricalPalettes, read_owned_h5ad

if TYPE_CHECKING:
    from pytest_mock import MockerFixture

_CONTEXT = ReaderErrorContext("example", "input")


def test_owned_read_keeps_dense_expression_until_normalization(tmp_path: Path) -> None:
    path = ArtifactFile(tmp_path / "table.h5ad")
    ad.AnnData(np.eye(2)).write_h5ad(path)
    table = read_owned_h5ad(path, context=_CONTEXT)
    assert not table.isbacked
    assert not table.is_view
    np.testing.assert_array_equal(table.X, np.eye(2))


@pytest.mark.parametrize("error", [IORegistryError, KeyError])
def test_h5ad_decode_error_preserves_context_and_closes(
    tmp_path: Path, mocker: MockerFixture, error: type[Exception]
) -> None:
    path = ArtifactFile(tmp_path / "sample.h5ad")
    table = ad.AnnData(np.eye(2))
    table.obs["column"] = 1
    table.write_h5ad(path)
    with h5py.File(path, "a") as handle:
        if error is IORegistryError:
            handle["X"].attrs["encoding-type"] = "invalid"
        else:
            del handle["obs/column"]
    opened = mocker.spy(h5py, "File")
    with pytest.raises(error) as caught:
        read_owned_h5ad(path, context=_CONTEXT)
    assert not opened.spy_return.id.valid
    assert any("example" in note and "input" in note and str(path) in note for note in caught.value.__notes__)


class TestCategoricalPalettes:
    def test_paired_rename_and_appended_fields(self) -> None:
        table = ad.AnnData(
            obs=pd.DataFrame({"cell type": pd.Categorical(["B"])}, index=["cell"]),
            var=pd.DataFrame({"gene class": pd.Categorical(["marker"])}, index=["gene"]),
            uns={"cell type_colors": ["red"], "gene class_colors": ["blue"]},
        )
        palettes = CategoricalPalettes.capture(table)
        table.obs.columns = ["cell_type"]
        table.var.columns = ["gene_class"]
        table.uns = {"cell_type_colors": ["red"], "gene_class_colors": ["blue"], "metadata": {}}
        table.obs["region"] = pd.Categorical(["cells"])
        palettes.validate(table, context=_CONTEXT, path=Path("cells.h5ad"))

    def test_changed_palette_with_same_owner(self) -> None:
        table = ad.AnnData(
            var=pd.DataFrame({"gene class": pd.Categorical(["marker"])}, index=["gene"]),
            uns={"gene class_colors": ["red"], "gene_class_colors": ["blue"]},
        )
        palettes = CategoricalPalettes.capture(table)
        table.var.columns = ["gene_class"]
        with pytest.raises(ReaderFormatError, match=r"cells.h5ad.*gene class_colors.*gene_class_colors"):
            palettes.validate(table, context=_CONTEXT, path=Path("cells.h5ad"))

    def test_lost_palette(self) -> None:
        table = ad.AnnData(
            obs=pd.DataFrame({"cell type": pd.Categorical(["B"])}, index=["cell"]),
            uns={"cell type_colors": ["red"]},
        )
        palettes = CategoricalPalettes.capture(table)
        table.obs.columns = ["cell_type"]
        with pytest.raises(ReaderFormatError, match=r"cells.h5ad.*cell type_colors"):
            palettes.validate(table, context=_CONTEXT, path=Path("cells.h5ad"))

    def test_new_owner_of_orphan_palette(self) -> None:
        table = ad.AnnData(obs=pd.DataFrame(index=["cell"]), uns={"region_colors": ["red"]})
        palettes = CategoricalPalettes.capture(table)
        table.obs["region"] = pd.Categorical(["cells"])
        with pytest.raises(ReaderFormatError, match=r"cells.h5ad.*region_colors"):
            palettes.validate(table, context=_CONTEXT, path=Path("cells.h5ad"))
