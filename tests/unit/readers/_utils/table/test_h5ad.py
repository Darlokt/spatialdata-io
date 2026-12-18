"""Check categorical palette associations during H5AD column renames."""

from __future__ import annotations

import anndata as ad
import pandas as pd
import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.table.h5ad import CategoricalPalettes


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
        palettes.validate(table)

    def test_changed_palette_with_same_owner(self) -> None:
        table = ad.AnnData(
            var=pd.DataFrame({"gene class": pd.Categorical(["marker"])}, index=["gene"]),
            uns={"gene class_colors": ["red"], "gene_class_colors": ["blue"]},
        )
        palettes = CategoricalPalettes.capture(table)
        table.var.columns = ["gene_class"]
        with pytest.raises(ReaderFormatError, match=r"gene class_colors.*gene_class_colors"):
            palettes.validate(table)

    def test_lost_palette(self) -> None:
        table = ad.AnnData(
            obs=pd.DataFrame({"cell type": pd.Categorical(["B"])}, index=["cell"]),
            uns={"cell type_colors": ["red"]},
        )
        palettes = CategoricalPalettes.capture(table)
        table.obs.columns = ["cell_type"]
        with pytest.raises(ReaderFormatError, match=r"cell type_colors"):
            palettes.validate(table)

    def test_new_owner_of_orphan_palette(self) -> None:
        table = ad.AnnData(obs=pd.DataFrame(index=["cell"]), uns={"region_colors": ["red"]})
        palettes = CategoricalPalettes.capture(table)
        table.obs["region"] = pd.Categorical(["cells"])
        with pytest.raises(ReaderFormatError, match=r"region_colors"):
            palettes.validate(table)
