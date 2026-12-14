"""Stream native Atera molecules into the Parquet schema read by Proseg's Xenium preset.

The Atera transcript archive supplies the feature vocabulary, physical
coordinates and assignments independently of the expression matrix.
"""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from typing import Literal

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from spatialdata_io.readers.atera._layout import discover_layout
from spatialdata_io.readers.atera._transcripts import transcript_batches
from spatialdata_io.writers._output import new_output

_SCHEMA = pa.schema(
    [
        ("transcript_id", pa.uint64()),
        ("cell_id", pa.string()),
        ("overlaps_nucleus", pa.uint8()),
        ("feature_name", pa.string()),
        ("x_location", pa.float32()),
        ("y_location", pa.float32()),
        ("z_location", pa.float32()),
        ("qv", pa.float32()),
        ("fov_name", pa.string()),
    ]
)


def write_atera_proseg(
    path: str | Path, output: str | Path, *, path_policy: Literal["strict", "relaxed"] = "strict"
) -> Path:
    """Export transcripts from one native Atera ROI for ``proseg --xenium``.

    This writer is experimental. Its interface and output may change.

    Parameters
    ----------
    path
        Directory containing ``experiment.spatial`` and its transcript archive.
    output
        New Parquet file in an existing directory.
    path_policy
        Use ``"strict"`` to keep manifest references within the ROI or
        ``"relaxed"`` for trusted staged links.

    Returns
    -------
    pathlib.Path
        Completed file in source tile and row order.

    Notes
    -----
    All qualities, controls and unassigned molecules are retained. Coordinates
    are XYZ in micrometres. Cell IDs are exact decimal strings or
    ``UNASSIGNED``. The storage tile key supplies ``fov_name``. When any
    populated tile lacks native IDs, all transcript IDs are zero-based
    archive row ordinals. Each bounded batch becomes a Parquet row group.

    Examples
    --------
    >>> from spatialdata_io import write_atera_proseg
    >>> import pyarrow.parquet as pq
    >>> output = write_atera_proseg("ROI", "transcripts.parquet")
    >>> pq.read_schema(output).names[:3]
    ['transcript_id', 'cell_id', 'overlaps_nucleus']

    References
    ----------
    - `Atera transcript format <https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/analysis/output-zarr-tx>`_
    - `Proseg 3.2 input <https://github.com/dcjones/proseg/blob/v3.2.0/src/sampler/transcripts.rs>`_
    """
    layout = discover_layout(path, frozenset({"transcripts"}), path_policy=path_policy)
    if layout.transcripts is None:
        msg = "The Atera transcript selection did not resolve an archive."
        raise RuntimeError(msg)
    destination = Path(output)
    with (
        new_output(destination) as staged,
        pq.ParquetWriter(staged, _SCHEMA) as writer,
        closing(transcript_batches(layout.transcripts)) as batches,
    ):
        for tile, frame in batches:
            cells = pc.fill_null(pc.cast(pa.array(frame["cell_id"]), pa.string()), "UNASSIGNED")
            table = pa.Table.from_arrays(
                [
                    pa.array(frame.index, type=pa.uint64()),
                    cells,
                    pa.array(frame["overlaps_nucleus"], type=pa.uint8()),
                    pc.cast(pa.array(frame["feature_name"]), pa.string()),
                    *(pa.array(frame[axis]) for axis in ("x", "y", "z", "qv")),
                    pa.repeat(tile, len(frame)),
                ],
                schema=_SCHEMA,
            )
            writer.write_table(table)
    return destination
