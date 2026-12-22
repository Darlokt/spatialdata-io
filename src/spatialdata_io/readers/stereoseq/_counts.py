"""Read aligned GEF expression and exon records into owned numerical buffers.

Square bins store XY per record and cells store a feature index. Both
encodings store unsigned counts and optionally a parallel exon vector.
The input slice budget covers both datasets together. Destination arrays
scale with the number of records.

References
----------
- `STOmics gene expression format
  <https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/advanced/expression-matrix-format>`_
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import h5py
    import numpy.typing as npt

EXPRESSION_BUFFER_BYTES = 8 * 1024 * 1024


def read_records(
    expression: h5py.Dataset, exons: h5py.Dataset | None, **fields: npt.NDArray[np.int64]
) -> tuple[npt.NDArray[np.unsignedinteger], npt.NDArray[np.unsignedinteger] | None]:
    """Fill the named index columns and return native-order counts and optional exons.

    Callers supply writable destinations for the validated x and y fields
    or geneID. Assignment converts each field from its own source byte order.
    """
    size = len(expression)
    counts = np.empty(size, dtype=expression.dtype["count"].newbyteorder("="))
    exon_counts = None if exons is None else np.empty(size, dtype=exons.dtype.newbyteorder("="))
    record_bytes = expression.dtype.itemsize + (0 if exons is None else exons.dtype.itemsize)
    step = max(1, EXPRESSION_BUFFER_BYTES // record_bytes)
    for start in range(0, size, step):
        rows = slice(start, min(start + step, size))
        block = expression[rows]
        for name, destination in fields.items():
            destination[rows] = block[name]
        counts[rows] = block["count"]
        if exons is not None and exon_counts is not None:
            exon_counts[rows] = exons[rows]
    return counts, exon_counts
