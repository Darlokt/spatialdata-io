"""Read ``<ROI>_TranscriptList.csv`` lazily into SpatialData points.

Each record is one decoded transcript (see :mod:`._schemas`):

.. code-block:: text

    name,x,y,z,cell
    GeneA,4.5,1.25,1,2
    GeneB,1.5,0.5,2,9

``x`` and ``y`` are µm in the ROI frame, so the points use the identity. ``z``
is an image-plane index without a physical calibration; it is kept as the
integer annotation ``z_raw`` and the points stay two-dimensional. ``cell`` is
the assigned cell ID or ``0`` and is stored as ``uint64[pyarrow]`` in every
partition, so IDs up to ``2**64 - 1`` stay exact however partitions differ.
``name`` is categorical with the CellxGene features as categories, in header
order, including features without counts.

Only the header is read when the points are built; every record must occupy
one physical line. Arrow parses each newline-aligned block with the declared
types when its partition is computed, so a malformed record, a line with an odd
number of double quotes, an unknown feature or a nonfinite coordinate fails then.

Nonzero assignments must occur in the original CellxGene ID projection.
The optional assignment convention is reader policy. The reference export
has no cell field.

References
----------
Example export, https://exampledata.scverse.org/spatialdata/raw_data/seqfish-2-test-dataset.zip
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
from spatialdata.models import PointsModel
from spatialdata.transformations import Identity

from spatialdata_io.readers._utils.csv.blocks import read_csv_blocks
from spatialdata_io.readers._utils.csv.header import csv_header
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.points import categorize_features, suppress_points_index_warning
from spatialdata_io.readers.seqfish._schemas import (
    COUNTS_CONTEXT,
    TRANSCRIPTS_CONTEXT,
    transcript_types,
)

if TYPE_CHECKING:
    import dask.dataframe as dd

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


def normalize_transcript_partition(
    frame: pd.DataFrame, *, features: pd.Index, path: ArtifactFile, owners: pd.Index | None
) -> pd.DataFrame:
    """Validate one owned typed partition without scanning any other source rows.

    ``name`` becomes categorical with ``features`` as categories, and ``x`` and
    ``y`` become NumPy float64, as :class:`~spatialdata.models.PointsModel`
    requires; ``cell`` keeps its Arrow type and ``z`` becomes ``z_raw``.
    """
    categories = categorize_features(frame["name"], features)
    if categories is None:
        raise ReaderFormatError(
            context=TRANSCRIPTS_CONTEXT,
            path=path,
            found="unknown transcript names",
            expected="names in the expression vocabulary",
        )
    frame["name"] = categories

    for axis in ("x", "y"):
        values = frame[axis].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ReaderFormatError(
                context=TRANSCRIPTS_CONTEXT,
                path=path,
                found=f"nonfinite {axis!r} values",
                expected="finite coordinates",
            )
        frame[axis] = values

    if owners is not None:
        cells = frame["cell"]
        unknown = (cells != 0) & (owners.get_indexer(pd.Index(cells)) < 0)
        if unknown.any():
            raise ReaderFormatError(
                context=TRANSCRIPTS_CONTEXT,
                path=path,
                found=f"unknown transcript cell {cells[unknown].iloc[0]}",
                expected="zero or an original CellxGene ID in this ROI",
            )
    if "z" in frame:
        # Vendor z is a nonnegative image-plane index, not physical distance.
        frame["z_raw"] = frame.pop("z")
    return frame


@dataclass(frozen=True, slots=True)
class TranscriptSource:
    """The projected event schema determines whether to read owner IDs."""

    path: ArtifactFile
    header: tuple[str, ...]
    schema: pa.Schema


def inspect_transcripts(path: ArtifactFile) -> TranscriptSource:
    """Validate the event header without reading any partitions."""
    header = csv_header(path, context=TRANSCRIPTS_CONTEXT)
    return TranscriptSource(path, header, pa.schema(transcript_types(header, path)))


def read_transcripts(
    source: TranscriptSource, *, features: tuple[str, ...], ids: pd.Index | None, counts: ArtifactFile, frame: str
) -> dd.DataFrame:
    """Build lazy points whose assignments refer to the original cells, including dropped rows.

    The graph carries a complete feature vocabulary and, for assigned
    events, the original CellxGene index. Records are checked when their
    partitions run. A failed membership check can therefore surface on write.
    """
    path = source.path
    schema = source.schema
    blocks = read_csv_blocks(path, header=source.header, schema=schema, context=TRANSCRIPTS_CONTEXT)

    vocabulary = pd.Index(features)
    # Detach the index object from mutable table/shape indexes. Arrow buffers are immutable.
    owners = ids.copy() if ids is not None and "cell" in schema.names else None

    empty = schema.empty_table().to_pandas(types_mapper=pd.ArrowDtype)
    meta = normalize_transcript_partition(empty, features=vocabulary, path=path, owners=owners)
    points = blocks.map_partitions(
        normalize_transcript_partition, features=vocabulary, path=path, owners=owners, meta=meta
    )
    if not points["name"].cat.known:
        raise ReaderFormatError(
            context=COUNTS_CONTEXT,
            path=counts,
            found="feature vocabulary containing __UNKNOWN_CATEGORIES__",
            expected="feature names representable as known Dask categories for transcripts",
        )

    # Known categories and sort=False keep the model parser from scanning the
    # features or the index. Unknown divisions are intentional for independent
    # CSV blocks, so this exact upstream warning does not indicate a failure.
    with suppress_points_index_warning():
        return PointsModel.parse(
            points,
            coordinates={"x": "x", "y": "y"},
            feature_key="name",
            instance_key="cell" if "cell" in schema.names else None,
            transformations={frame: Identity()},
            sort=False,
        )
