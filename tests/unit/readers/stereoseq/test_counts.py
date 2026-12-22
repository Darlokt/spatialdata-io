"""Native numerical buffers shared by the GEF expression encodings."""

from __future__ import annotations

from typing import TYPE_CHECKING

import h5py
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from spatialdata_io.readers.stereoseq._counts import read_records

if TYPE_CHECKING:
    from pathlib import Path


class TestReadRecords:
    """Retain the source integer domain in one native destination per payload."""

    @pytest.mark.parametrize("byteorder", ["<", ">"])
    @pytest.mark.parametrize("width", [1, 2, 4, 8])
    def test_native_destinations_preserve_unsigned_extremes(self, tmp_path: Path, byteorder: str, width: int) -> None:
        maximum = 2 ** (8 * width) - 1
        count_dtype = f"{byteorder}u{width}"
        with h5py.File(tmp_path / "s.gef", "w") as handle:
            expression = handle.create_dataset(
                "expression",
                data=np.array(
                    [(-(2**31), 2**32 - 1, maximum)],
                    dtype=[("x", ">i4"), ("y", ">u4"), ("count", count_dtype)],
                ),
            )
            exons = handle.create_dataset("exon", data=np.array([maximum], dtype=count_dtype))
            coordinates = np.empty((1, 2), dtype=np.int64)
            counts, exon_counts = read_records(expression, exons, x=coordinates[:, 0], y=coordinates[:, 1])
        assert counts.dtype == np.dtype(f"u{width}")
        assert counts.dtype.isnative
        assert int(counts[0]) == maximum
        assert exon_counts is not None
        assert exon_counts.dtype == counts.dtype
        assert int(exon_counts[0]) == maximum
        assert_array_equal(coordinates, [[-(2**31), 2**32 - 1]])
