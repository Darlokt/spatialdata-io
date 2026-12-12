"""Exact signed packing of Atera cell and molecule identifiers."""

from __future__ import annotations

import numpy as np

from spatialdata_io.readers.atera._schemas import pack_ids


class TestPackIds:
    def test_all_bits_survive_integer_conversion(self) -> None:
        pairs = np.array([[0xFFFFFFFF, 1], [1, 0x200000], [0, 0x80000000], [0xFFFFFFFF, 0xFFFFFFFF]], dtype=">u4")
        assert pack_ids(pairs).tolist() == [2**33 - 1, 2**53 + 1, -(2**63), -1]
