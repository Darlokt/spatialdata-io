"""Sequential CSV streams, Arrow header and error handling, and lazy CSV blocks.

Readers declare types and call :mod:`pyarrow.csv` directly. :func:`csv_header`
rejects duplicate names. :func:`open_csv_stream` owns a plain or gzip stream
and reports parse errors with reader context. :func:`csv_errors` supplies the
same diagnostics for borrowed streams and buffers.

:func:`read_csv_blocks` builds lazy Arrow-backed Dask partitions from plain CSV.
:func:`parse_csv_records` decodes a partition of physical CSV lines identically
from plain bytes or decompressed records.
"""

from __future__ import annotations
