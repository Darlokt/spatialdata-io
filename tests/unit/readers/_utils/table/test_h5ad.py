"""Check categorical palette associations during H5AD column renames."""

from __future__ import annotations

import anndata as ad
import pandas as pd
import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.table.h5ad import CategoricalPalettes, sanitize_h5ad_names, validate_storage_key


class TestCategoricalPalettes:
    def test_paired_rename_and_appended_fields(self) -> None:
        table = ad.AnnData(
            obs=pd.DataFrame({"cell type": pd.Categorical(["B"])}, index=["cell"]),
            var=pd.DataFrame({"gene class": pd.Categorical(["marker"])}, index=["gene"]),
            uns={"cell type_colors": ["red"], "gene class_colors": ["blue"]},
        )
        with pytest.warns(UserWarning, match="sample"):
            palettes = sanitize_h5ad_names(table, source="sample", reserved_obs=("region",), reserved_uns=("metadata",))
        assert list(table.obs) == ["cell_type"]
        assert list(table.var) == ["gene_class"]
        assert list(table.uns) == ["cell_type_colors", "gene_class_colors"]
        table.uns["metadata"] = {"sample": "example"}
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


def test_reserved_names_on_both_axes_and_uns() -> None:
    table = ad.AnnData(
        obs=pd.DataFrame({"Region": [2]}, index=["cell"]),
        var=pd.DataFrame({"Channel": [3]}, index=["gene"]),
        uns={"Source": 4},
    )
    with pytest.warns(UserWarning, match="sample"):
        sanitize_h5ad_names(
            table, source="sample", reserved_obs=("region",), reserved_var=("channel",), reserved_uns=("source",)
        )
    assert list(table.obs) == ["Region_1"]
    assert list(table.var) == ["Channel_1"]
    assert list(table.uns) == ["Source_1"]


def test_index_protection_distinguishes_existing_and_repaired_names() -> None:
    table = ad.AnnData(
        obs=pd.DataFrame({"cell": ["a"]}, index=pd.Index(["a"], name="cell")),
        var=pd.DataFrame({"gene id": ["g"]}, index=pd.Index(["g"], name="gene_id")),
    )
    with pytest.warns(UserWarning, match="gene id"), pytest.raises(ReaderFormatError, match=r"var.*gene id.*gene_id"):
        sanitize_h5ad_names(table, source="sample", reserved_obs=(), reserved_uns=(), protect_index=True)


def test_shared_storage_key_requires_matching_values_and_dtype() -> None:
    frame = pd.DataFrame(index=pd.Index([1, 2], name="id"))
    frame["id"] = frame.index
    validate_storage_key(frame, slot="obs")
    for different in ([2, 1], [1.0, 2.0]):
        frame["id"] = different
        with pytest.raises(ReaderFormatError, match=r"obs.*id"):
            validate_storage_key(frame, slot="obs")
