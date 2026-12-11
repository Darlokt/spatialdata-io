"""Validated linkage of reader-owned tables to SpatialData elements."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from spatialdata.models import TableModel

from spatialdata_io.readers._utils.errors import add_reader_context
from spatialdata_io.readers._utils.table.membership import validate_instances
from spatialdata_io.readers._utils.table.owned import require_owned_in_memory_anndata

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    import pandas as pd
    from anndata import AnnData

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.table.membership import TableLinkage


def parse_linked_table(
    adata: AnnData,
    linkage: TableLinkage,
    /,
    *,
    context: ReaderErrorContext,
    path: Path | None = None,
    expected_instance_ids: Mapping[str, pd.Index] | None = None,
) -> AnnData:
    """Link a reader-owned table after its expression and annotations are final.

    Parameters
    ----------
    adata
        Owned in-memory table. Its producer supplies finite canonical CSR expression.
    linkage
        Region and instance columns and the ordered target regions.
    context
        Reader and artifact identity for validation and parser failures.
    path
        Source artifact for diagnostics.
    expected_instance_ids
        Independently materialized target indexes for any subset of regions.
        Each supplied index must match the unique instances in its region.

    Returns
    -------
    anndata.AnnData
        The same table with SpatialData linkage metadata.
    """
    require_owned_in_memory_anndata(adata)
    if TableModel.ATTRS_KEY in adata.uns:
        # Imported tables can carry stale linkage metadata from their source.
        error = ValueError(f"adata.uns[{TableModel.ATTRS_KEY!r}] must be absent before linkage.")
        add_reader_context(error, context=context, path=path)
        raise error
    if expected_instance_ids is not None:
        unexpected_regions = tuple(region for region in expected_instance_ids if region not in linkage.regions)
        if unexpected_regions:
            message = f"expected_instance_ids contains regions outside TableLinkage.regions: {unexpected_regions!r}."
            raise ValueError(message)

    # The ownership check excludes the backed Dataset2D alternative.
    obs = cast("pd.DataFrame", adata.obs)
    validate_instances(obs, linkage, expected_instance_ids or {}, context=context, path=path)

    region: str | list[str] = linkage.regions[0] if len(linkage.regions) == 1 else list(linkage.regions)
    try:
        return TableModel.parse(
            adata,
            region=region,
            region_key=linkage.region_key,
            instance_key=linkage.instance_key,
        )
    except Exception as error:
        add_reader_context(error, context=context, path=path)
        raise
