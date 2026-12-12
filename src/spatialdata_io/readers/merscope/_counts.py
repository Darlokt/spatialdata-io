"""Read the MERSCOPE feature vocabulary or the complete cell-by-gene matrix.

The first CSV column holds exact cell IDs. Each record must fit a 1 MiB
source block. Only CSR blocks and Arrow identities accumulate across batches.
The same header defines transcript categories, including unused controls.

References
----------
https://vizgen.github.io/vizgen-postprocessing/analysis_vignettes/segmentation_heart_dataset_cellpose2.html
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
from scipy import sparse

from spatialdata_io.readers._utils.csv.header import csv_errors, csv_header
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderErrorContext
from spatialdata_io.readers._utils.table.counts import count_batch_to_csr
from spatialdata_io.readers.merscope._schemas import COUNTS, STRING_DTYPE, count_types, schema_error, validate_cell_ids

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_COUNTS_CONTEXT = ReaderErrorContext("merscope", COUNTS)
# A native batch can span the current block and the preceding partial record.
# At two source bytes per count, its uint64 value payload is at most eight
# times this block target; parser allocations, dense copies and CSR are extra.
# Records fitting one block are supported regardless of their alignment.
_BATCH_BYTES = 1024 * 1024
_PARSE = pacsv.ParseOptions(newlines_in_values=True)


def read_count_schema(path: ArtifactFile) -> pa.Schema:
    """Validate the positional ID and ordered features without reading any expression."""
    return count_types(csv_header(path, context=_COUNTS_CONTEXT), path)


def read_counts(path: ArtifactFile, types: pa.Schema) -> tuple[sparse.csr_array, pd.Index]:
    """Return exact sparse counts and unique text IDs in cell-by-gene row order."""
    identifiers: list[pa.Array] = []
    blocks: list[sparse.csr_array] = []

    with (
        open_csv_stream(path, context=_COUNTS_CONTEXT, compressed=False) as handle,
        csv_errors(context=_COUNTS_CONTEXT, path=path),
        pacsv.open_csv(
            handle,
            read_options=pacsv.ReadOptions(block_size=_BATCH_BYTES, use_threads=False),
            parse_options=_PARSE,
            convert_options=pacsv.ConvertOptions(
                column_types=types, include_columns=types.names, null_values=[], strings_can_be_null=False
            ),
        ) as reader,
    ):
        for batch in reader:
            identifiers.append(batch.column(0))
            # Counts are complete at ingestion. Immediate finalization retains
            # float storage; stacking promotes blocks exactly when needed.
            blocks.append(
                count_batch_to_csr(batch.select(range(1, batch.num_columns)), context=_COUNTS_CONTEXT, path=path)
            )

    if not blocks:
        raise schema_error(path, COUNTS, found="no cells", expected="a nonempty count population")

    ids = pd.Series(pa.chunked_array(identifiers, pa.string()), dtype=STRING_DTYPE)
    validate_cell_ids(ids, path, COUNTS)
    if not ids.is_unique:
        raise schema_error(path, COUNTS, found="duplicate count identities", expected="one count row per exact cell ID")
    return sparse.vstack(blocks, format="csr"), pd.Index(ids, name=None)
