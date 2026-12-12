"""Project Pyxa count axes or assemble exact expression in bounded batches.

The count header defines the panel even for a transcript-only read. Both
paths validate record widths and literal IDs. Only cells parse feature values.
One record must fit a 1 MiB block. Typed uint64 buffers can occupy up to
eight times the block size before the bounded conversion to CSR.

References
----------
https://huggingface.co/datasets/Stellaromics/demo
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.csv as pacsv
from scipy import sparse

from spatialdata_io.experimental.pyxa._schemas import CELL_ID, cell_index
from spatialdata_io.readers._utils.csv.header import csv_errors
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.table.counts import count_batch_to_csr

if TYPE_CHECKING:
    import pandas as pd

    from spatialdata_io.experimental.pyxa._schemas import TabularSource

_COUNT_BATCH_BYTES = 1024 * 1024


def read_counts(source: TabularSource, *, expression: bool) -> tuple[sparse.csr_array | None, pd.Index]:
    """Return unique cell IDs in file order and optional exact CSR expression.

    Both modes require complete records and validate literal IDs.
    Transcript-only reads skip feature values. With expression enabled,
    each batch contributes complete count rows in header feature order.
    """
    identifiers: list[pa.Array] = []
    blocks: list[sparse.csr_array] = []

    with (
        open_csv_stream(source.path, context=source.context, compressed=False) as handle,
        csv_errors(context=source.context, path=source.path),
        pacsv.open_csv(
            handle,
            read_options=pacsv.ReadOptions(
                block_size=_COUNT_BATCH_BYTES, use_threads=False, column_names=list(source.header), skip_rows=1
            ),
            parse_options=pacsv.ParseOptions(newlines_in_values=True),
            convert_options=pacsv.ConvertOptions(
                column_types=source.schema,
                include_columns=source.schema.names if expression else [CELL_ID],
                null_values=[],
                strings_can_be_null=False,
            ),
        ) as reader,
    ):
        for batch in reader:
            identifiers.append(batch.column(CELL_ID))
            if expression:
                counts = batch.select(range(1, batch.num_columns))
                blocks.append(count_batch_to_csr(counts, path=source.path, context=source.context))

    if not identifiers:
        raise ReaderFormatError(
            context=source.context, path=source.path, found="no count rows", expected="at least one cell"
        )
    index = cell_index(pa.chunked_array(identifiers, type=pa.string()), source.path, source.context)
    if not expression:
        return None, index
    return (blocks[0] if len(blocks) == 1 else sparse.vstack(blocks, format="csr")), index
