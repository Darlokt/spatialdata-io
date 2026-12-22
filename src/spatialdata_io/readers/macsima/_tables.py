"""Build independent, unlinked AnnData variable annotations in image channel order.

Each eager var row describes the corresponding CYX channel. Marker text
stays separate from its display label. Preserve unsigned IDs through
storage normalization and encode missing exposure in milliseconds as NaN.
The zero-observation table has no spatial target or expression matrix.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import pyarrow as pa
from anndata import AnnData
from spatialdata.models import TableModel

from spatialdata_io.readers._utils.errors import SourceIdentity, reading
from spatialdata_io.readers._utils.table.annotations import prepare_anndata_dataframe
from spatialdata_io.readers.macsima._schemas import CHANNEL_SCHEMA

if TYPE_CHECKING:
    from collections.abc import Sequence

    from spatialdata_io.readers.macsima._layout import Region
    from spatialdata_io.readers.macsima._schemas import ChannelMetadata


def make_channel_table(names: Sequence[str], rows: Sequence[ChannelMetadata]) -> AnnData:
    """Build an independent AnnData with one variable per channel and no observations.

    The display names index the rows in image order. Keep the unsuffixed
    marker in its own column and preserve missing ROI identifiers separately
    from zero, even when a subset has no missing values.
    """
    columns: dict[str, pd.api.extensions.ExtensionArray] = {}
    for field in CHANNEL_SCHEMA:
        values = [getattr(row, field.name) for row in rows]
        # Preserve nullable IDs even when this particular subset has no missing values.
        if field.nullable and pa.types.is_uint64(field.type):
            columns[field.name] = pd.array(values, dtype="UInt64")
        else:
            columns[field.name] = pd.arrays.ArrowExtensionArray(pa.array(values, type=field.type))

    var = pd.DataFrame(columns, index=pd.Index(names))
    with reading(SourceIdentity("macsima", "channel table")):
        prepare_anndata_dataframe(var, allow_float_nulls=True)
    return TableModel.parse(AnnData(var=var))


def make_tables(region: Region) -> dict[str, AnnData]:
    """Interpret shared annotations once, only for rows that enter a table."""
    rows: dict[int, ChannelMetadata] = {}
    tables = {}
    for product in region.products:
        if product.is_image:
            continue
        for i in product.indices:
            if i not in rows:
                channel = region.channels[i]
                rows[i] = channel.source.table_row(channel.marker, channel.image_type)
        tables[product.key] = make_channel_table(
            [region.channels[i].name for i in product.indices], [rows[i] for i in product.indices]
        )
    return tables
