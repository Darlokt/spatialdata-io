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

    from spatialdata_io.readers.macsima._schemas import ChannelMetadata


def make_channel_table(names: Sequence[str], rows: Sequence[ChannelMetadata]) -> AnnData:
    """Build an independent AnnData with one variable per channel and no observations.

    The display names index the rows in image order. Keep the unsuffixed
    marker in its own column and preserve missing ROI identifiers separately
    from zero, even when a subset has no missing values.
    """
    # Keep ROI nullable even if all rows in this selection happen to have an ID.
    columns = {
        field.name: pd.array([row.roi_id for row in rows], dtype="UInt64")
        if field.name == "roi_id"
        else pd.arrays.ArrowExtensionArray(pa.array([getattr(row, field.name) for row in rows], type=field.type))
        for field in CHANNEL_SCHEMA
    }

    var = pd.DataFrame(columns, index=pd.Index(names))
    with reading(SourceIdentity("macsima", "channel table")):
        prepare_anndata_dataframe(var, allow_float_nulls=True)
    return TableModel.parse(AnnData(var=var))
