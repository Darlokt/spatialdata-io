"""Build lazy XYZ transcript points from ``cell_assigned_gene_v<N>.csv``.

The plain CSV contains one transcript record per physical line. The same
gene and XYZ can occur under different cell IDs where polygons overlap.
The shared CSV reader gives each record its own file-order index. Only
the header is read during discovery. Each computed partition parses the
declared projection with Arrow and validates finite coordinates and nonempty
identifiers. The count header supplies the complete categorical ``Gene`` panel,
including features absent from the points.

Map ``X_um``, ``Y_um`` and ``Z_um`` to NumPy float64 ``x``, ``y`` and ``z``
in the identity ``global`` frame. Keep native pixel coordinates, ROI, FOV and
the original ``cell_id``. IDs ending in ``_-1`` mark unassigned molecules (``assigned=False``).
Every other assignment must identify a cell in the paired metadata. A late
unknown gene or cell therefore fails when its partition is read.

References
----------
https://huggingface.co/datasets/Stellaromics/demo
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
from spatialdata.models import PointsModel
from spatialdata.transformations import Identity

from spatialdata_io.experimental.pyxa._schemas import (
    CELL_ID,
    MICRON_COLUMNS,
    UNASSIGNED_SUFFIX,
    validate_transcript_rows,
)
from spatialdata_io.readers._utils.csv.blocks import read_csv_blocks
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.points import (
    categorize_features,
    require_known_categories,
    suppress_points_index_warning,
)

if TYPE_CHECKING:
    import dask.dataframe as dd

    from spatialdata_io.experimental.pyxa._schemas import TabularSource

_AXES = ("x", "y", "z")
_COORDINATE_NAMES = dict(zip(MICRON_COLUMNS, _AXES, strict=True))
_COORDINATE_DTYPES = dict.fromkeys(_AXES, np.float64)


def _normalize_partition(
    frame: pd.DataFrame,
    *,
    features: pd.Index,
    cell_ids: pd.Index,
    source: TabularSource,
) -> pd.DataFrame:
    """Check each gene and assigned cell ID while preserving all coincident transcript rows."""
    validate_transcript_rows(frame, source.path, source.context)
    genes = categorize_features(frame["Gene"], features)

    if genes is None:
        raise ReaderFormatError(
            context=source.context,
            path=source.path,
            found="unknown transcript features",
            expected="gene names from the complete count feature vocabulary",
        )

    assigned = ~frame[CELL_ID].str.endswith(UNASSIGNED_SUFFIX)
    # Look up only the distinct assigned identities, reusing the cell index
    # rather than rebuilding an index of the entire population per block.
    unique = pd.Index(frame.loc[assigned, CELL_ID].unique())
    if len(unique) and (cell_ids.get_indexer(unique) < 0).any():
        raise ReaderFormatError(
            context=source.context,
            path=source.path,
            found="unknown assigned cell IDs",
            expected="cell population IDs or an unassigned ID ending in '_-1'",
        )

    # PointsModel requires native numeric coordinate columns. Keep the vendor
    # pixel coordinates and textual annotations Arrow-backed.
    frame = frame.rename(columns=_COORDINATE_NAMES).astype(_COORDINATE_DTYPES)
    frame["Gene"] = genes
    frame["assigned"] = assigned
    return frame


def read_transcripts(source: TabularSource, *, counts: TabularSource, cell_ids: pd.Index) -> dd.DataFrame:
    """Return one lazy point per source record, with known feature categories."""
    frame = read_csv_blocks(source.path, header=source.header, schema=source.schema, context=source.context)
    vocabulary = pd.Index(counts.schema.names[1:])

    meta = source.schema.empty_table().to_pandas(types_mapper=pd.ArrowDtype)
    meta = meta.rename(columns=_COORDINATE_NAMES).astype(_COORDINATE_DTYPES)
    meta["Gene"] = pd.Categorical([], categories=vocabulary)
    meta["assigned"] = pd.Series(dtype=pd.ArrowDtype(pa.bool_()))

    normalized = frame.map_partitions(
        _normalize_partition, features=vocabulary, cell_ids=cell_ids, source=source, meta=meta
    )
    require_known_categories(normalized["Gene"], context=counts.context, path=counts.path)
    with suppress_points_index_warning():
        return PointsModel.parse(
            normalized,
            coordinates={axis: axis for axis in _AXES},
            feature_key="Gene",
            instance_key=CELL_ID,
            transformations={"global": Identity()},
            sort=False,
        )
