"""Read CosMx expression or the cell identities needed to verify transcripts.

The matrix identifies cells by ``(fov, cell_ID)``. A zero cell ID marks
background, even when the row has counts. A table read checks every count
and keeps all positive IDs, including cells with zero counts. Transcript-only
reads project the two identifiers and take feature names from the header.
Each record must fit a 1 MiB source block.

References
----------
https://nanostring-biostats.github.io/CosMx-Analysis-Scratch-Space/posts/flat-file-exports/flat-files-compare.html
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
from scipy import sparse

from spatialdata_io.readers._utils.csv.header import csv_errors
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderErrorContext
from spatialdata_io.readers._utils.table.counts import count_batch_to_csr
from spatialdata_io.readers.cosmx._schemas import CELL_ID, COUNTS, FOV, cell_keys, count_types, require_positive

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.cosmx._layout import CsvFile

# A parser batch can combine a preceding unfinished record with one source
# block. Required uint64 values use at most eight times this source target,
# excluding parser buffers, tensor copies and CSR storage. Records should fit
# one block; a record spanning two block boundaries fails.
_BATCH_BYTES = 1024 * 1024
_PARSE = pacsv.ParseOptions(newlines_in_values=True)


@dataclass(frozen=True, slots=True)
class Counts:
    """Cell keys and feature names in source order, with optional sparse expression."""

    path: ArtifactFile
    expression: sparse.csr_array | None
    keys: pd.MultiIndex
    features: tuple[str, ...]


def read_counts(source: CsvFile, features: tuple[str, ...], *, expression: bool) -> Counts:
    """Return unique nonbackground keys and, when requested, their counts in CSR form.

    Both projections preserve matrix row order, including cells with zero
    total expression. Only ``cell_ID == 0`` marks background. With expression
    enabled, the parser validates background counts before discarding them.
    With expression disabled, only the two key columns are decoded.
    """
    path = source.path
    context = ReaderErrorContext("cosmx", COUNTS)
    types = count_types(features if expression else ())

    blocks: list[sparse.csr_array] = []
    fovs: list[pa.Array] = []
    cell_ids: list[pa.Array] = []

    with (
        open_csv_stream(path, context=context, compressed=source.compressed) as stream,
        csv_errors(context=context, path=path),
        pacsv.open_csv(
            stream,
            read_options=pacsv.ReadOptions(block_size=_BATCH_BYTES, use_threads=False),
            parse_options=_PARSE,
            convert_options=pacsv.ConvertOptions(
                column_types=types, include_columns=types.names, null_values=[], strings_can_be_null=False
            ),
        ) as reader,
    ):
        for batch in reader:
            require_positive(batch.column(FOV), path, COUNTS, FOV)
            # Typed ingestion validates every background count before filtering.
            keep = pc.call_function("not_equal", [batch.column(CELL_ID), pa.scalar(0, pa.uint64())])
            retained = batch if pc.call_function("all", [keep]).as_py() else batch.filter(keep)
            if not retained.num_rows:
                continue

            # Each row is complete: finalize now and retain only sparse float
            # storage. Stacking promotes blocks exactly if any needs float64.
            if expression:
                blocks.append(count_batch_to_csr(retained.select(features), context=context, path=path))
            fovs.append(retained.column(FOV))
            cell_ids.append(retained.column(CELL_ID))

    matrix = None
    if expression:
        matrix = (
            sparse.vstack(blocks, format="csr") if blocks else sparse.csr_array((0, len(features)), dtype=np.float32)
        )

    all_fovs = pd.Index(pd.arrays.ArrowExtensionArray(pa.chunked_array(fovs, pa.uint64())))
    all_cells = pd.Index(pd.arrays.ArrowExtensionArray(pa.chunked_array(cell_ids, pa.uint64())))
    return Counts(path, matrix, cell_keys(all_fovs, all_cells, path, COUNTS), features)
