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

from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from dask.dataframe.utils import make_meta
from spatialdata.transformations import Identity

from spatialdata_io.experimental.pyxa._schemas import (
    CELL_ID,
    MICRON_COLUMNS,
    UNASSIGNED_SUFFIX,
    validate_transcript_rows,
)
from spatialdata_io.readers._utils.csv.blocks import read_csv_blocks
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, reading
from spatialdata_io.readers._utils.points import categorize_features, parse_transcript_points

if TYPE_CHECKING:
    import dask.dataframe as dd

    from spatialdata_io.experimental.pyxa._schemas import TabularSource
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_AXES = "xyz"
_COORDINATE_NAMES = dict(zip(MICRON_COLUMNS, _AXES, strict=True))
_COORDINATE_DTYPES = dict.fromkeys(_AXES, np.float64)


def _normalize_partition(
    frame: pd.DataFrame,
    *,
    features: pd.Index,
    cell_ids: pd.Index,
    path: ArtifactFile,
    identity: SourceIdentity,
) -> pd.DataFrame:
    """Check each gene and assigned cell ID while preserving all coincident transcript rows."""
    with reading(identity, path):
        validate_transcript_rows(frame)
        genes = categorize_features(frame["Gene"], features)

        assigned = ~frame[CELL_ID].str.endswith(UNASSIGNED_SUFFIX)
        # Look up only the distinct assigned identities, reusing the cell index
        # rather than rebuilding an index of the entire population per block.
        unique = pd.Index(frame.loc[assigned, CELL_ID].unique())
        if len(unique) and (cell_ids.get_indexer(unique) < 0).any():
            message = (
                "Expected cell population IDs or an unassigned ID ending in '_-1'. Found unknown assigned cell IDs."
            )
            raise ReaderFormatError(message)

    # PointsModel requires native numeric coordinate columns. Keep the vendor
    # pixel coordinates and textual annotations Arrow-backed.
    frame = frame.rename(columns=_COORDINATE_NAMES).astype(_COORDINATE_DTYPES)
    frame["Gene"] = genes
    frame["assigned"] = assigned
    return frame


def read_transcripts(source: TabularSource, *, features: pd.Index, cell_ids: pd.Index, version: str) -> dd.DataFrame:
    """Return one lazy point per source record, with known feature categories."""
    identity = SourceIdentity("pyxa", "transcripts", version)
    frame = read_csv_blocks(source.path, header=source.header, schema=source.schema, identity=identity)

    normalize = partial(_normalize_partition, features=features, cell_ids=cell_ids, path=source.path, identity=identity)
    normalized = frame.map_partitions(normalize, meta=normalize(make_meta(frame)))
    return parse_transcript_points(
        normalized, axes=_AXES, feature_key="Gene", instance_key=CELL_ID, transformations={"global": Identity()}
    )
