"""Identify the two CSV representations of a 10x Explorer registration.

The matrix export contains three rows of coefficients without a header.
The field names in ``ALIGNMENT_TYPES`` are positional names assigned for Arrow.
In the keypoint export, ``fixedX`` and ``fixedY`` locate the landmark in the
DAPI image. The corresponding ``alignmentX`` and ``alignmentY`` locate it in
the post-run image. Each pair uses its own full-resolution pixel grid.
See the transformation matrix and keypoint examples in
`10x Explorer's alignment export guide
<https://www.10xgenomics.com/support/software/tenx-explorer/latest/tutorials/image-alignment>`_.

Some Xenium bundles use an alignment filename for either representation.
Discovery inspects the first record without treating repeated numeric
coefficients as duplicate column names. A named table may reorder the four
fields and include other named columns. The parser projects the coordinates
in fixed-then-moving order as float64 before fitting.
"""

from __future__ import annotations

from io import BytesIO

import pyarrow as pa

from spatialdata_io.readers._utils.csv.header import csv_header
from spatialdata_io.readers._utils.errors import ReaderFormatError

ALIGNMENT_TYPES = pa.schema([(str(index), pa.float64()) for index in range(3)])
KEYPOINT_TYPES = pa.schema([(name, pa.float64()) for name in ("fixedX", "fixedY", "alignmentX", "alignmentY")])


def is_keypoint_header(first_record: bytes) -> bool:
    """Distinguish a named landmark header from a numeric first matrix row."""
    # Repeated matrix coefficients are legal. Only test for duplicate names
    # when the record could be a keypoint header.
    if not all(name.encode() in first_record for name in KEYPOINT_TYPES.names):
        return False
    with BytesIO(first_record) as source:
        names = csv_header(source)
    return all(name in names for name in KEYPOINT_TYPES.names)


def validate_keypoint_header(names: tuple[str, ...]) -> None:
    """Require the four landmark fields and nonempty names, allowing extra annotations."""
    missing = [name for name in KEYPOINT_TYPES.names if name not in names]
    if "" in names:
        message = f"Expected nonempty keypoint column names. Found columns {names!r}."
        raise ReaderFormatError(message)
    if missing:
        message = (
            f"Expected the four keypoint fields and nonempty column names. "
            f"Found missing columns {missing!r} in {list(names)!r}."
        )
        raise ReaderFormatError(message)
