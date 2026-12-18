"""Link the eager ISS expression table to the selected cell segmentation.

Resolve mask IDs before sanitizing imported annotations. Preserve row order
and normalize ``X`` and optional ``layers["counts"]`` to CSR arrays. Move
``obsm["spatial"]`` to ``obsm["spatial_source"]`` because its axes and units
are unknown. Feature renaming also affects aligned data frames, whose storage
keys must remain unambiguous.

References
----------
AnnData on-disk format, https://anndata.scverse.org/en/stable/fileformat-prose.html
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, cast

import anndata as ad
import pandas as pd

from spatialdata_io.experimental.iss._schemas import (
    LABEL_KEY,
    REGION_KEY,
    RESERVED_UNS,
    TABLE_CONTEXT,
    label_ids,
    validate_storage_key,
    validate_table,
)
from spatialdata_io.readers._utils.errors import reading
from spatialdata_io.readers._utils.names import sanitize_column_names, sanitize_uns_keys
from spatialdata_io.readers._utils.table.annotations import constant_categorical, prepare_anndata_dataframe
from spatialdata_io.readers._utils.table.h5ad import CategoricalPalettes
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.membership import TableLinkage
from spatialdata_io.readers._utils.table.owned import normalize_owned_anndata

if TYPE_CHECKING:
    import numpy as np

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers._utils.table.owned import SparseDuplicateSummary


def read_table(
    path: ArtifactFile,
    *,
    region: str,
    label_id_column: str | None,
    label_dtype: np.dtype[np.integer],
    make_var_names_unique: bool,
) -> tuple[ad.AnnData, list[SparseDuplicateSummary]]:
    """Prepare an owned H5AD and link its observations to the supplied region.

    Resolve IDs before sanitizing column names. A source spatial embedding
    has unknown units and remains available under a separate key. Return
    sparse duplicate summaries for reporting after successful assembly.
    """
    with reading(TABLE_CONTEXT, path):
        with warnings.catch_warnings():
            if make_var_names_unique:
                warnings.filterwarnings(
                    "ignore",
                    message=r"Variable names are not unique\. To make them unique, call `\.var_names_make_unique`\.\Z",
                    category=UserWarning,
                )
            table = ad.read_h5ad(path)

        validate_table(table, label_id_column=label_id_column)
        # Unbacked read_h5ad returns eager DataFrames. AnnData also types backed Dataset2D.
        obs, var = cast("pd.DataFrame", table.obs), cast("pd.DataFrame", table.var)
        ids = label_ids(obs, column=label_id_column, label_dtype=label_dtype)

        palettes = CategoricalPalettes.capture(table)
        obs.columns = sanitize_column_names(
            list(obs.columns), source="iss: the H5AD obs", reserved=(REGION_KEY, LABEL_KEY)
        )
        var.columns = sanitize_column_names(list(var.columns), source="iss: the H5AD var")
        sanitize_uns_keys(table, source="iss: the H5AD uns", reserved=RESERVED_UNS)
        obs[LABEL_KEY] = ids
        obs[REGION_KEY] = constant_categorical(region, len(obs))
        if "spatial" in table.obsm:
            table.obsm["spatial_source"] = table.obsm.pop("spatial")

        if make_var_names_unique and not table.var_names.is_unique:
            if isinstance(table.var_names, pd.CategoricalIndex):
                # Suffixes are outside the closed vocabulary of a categorical index.
                # var_names_make_unique propagates the final index to aligned frames.
                var.index = pd.Index(table.var_names.tolist(), name=table.var_names.name)
            table.var_names_make_unique()
            for key, annotation in table.varm.items():
                if isinstance(annotation, pd.DataFrame):
                    validate_storage_key(annotation, slot=f"varm[{key!r}]")

        palettes.validate(table)
        for slot, frame in (("obs", obs), ("var", var)):
            prepare_anndata_dataframe(frame)
            validate_storage_key(frame, slot=slot)

        duplicates: list[SparseDuplicateSummary] = []
        normalize_owned_anndata(
            table,
            duplicate_sums=duplicates,
            expression_layers=("counts",) if "counts" in table.layers else (),
        )
        linked = parse_linked_table(table, TableLinkage((region,), REGION_KEY, LABEL_KEY))
    return linked, duplicates
