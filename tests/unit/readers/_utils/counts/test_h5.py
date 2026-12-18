"""Unit tests for HDF5 sparse count interpretation."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from spatialdata_io.readers._utils.counts.h5 import _h5_counts, decode_matrix_version
from spatialdata_io.readers._utils.errors import ReaderFormatError


@pytest.mark.parametrize("value", [True, np.bool_(1), 0, -2, "2", np.asarray([2])])
def test_invalid_matrix_version(value: object) -> None:
    with pytest.raises(ReaderFormatError, match="positive integer matrix format version"):
        decode_matrix_version(value)


def test_matrix_version_preserves_unsigned_range() -> None:
    version = decode_matrix_version(np.uint64(2**63))
    assert type(version) is int
    assert version == 2**63


def _compressed(values: list[float], indices: list[int], dtype: str) -> sparse.csr_array:
    buffers = (np.array(values, dtype=dtype), np.array(indices, dtype=np.int32), np.array([0, len(values)]))
    shape = (1, max(indices) + 1)
    return sparse.csr_array(buffers, shape=shape)


class TestH5Counts:
    @pytest.mark.parametrize("dtype", ["int32", "float32", "float64"])
    def test_rejects_repeated_entries_with_source_context(self, dtype: str) -> None:

        source = _compressed([2, 3, 4], [1, 0, 1], dtype)

        with pytest.raises(ReaderFormatError, match=r"repeated \(barcode, feature\) entries"):
            _h5_counts(source)

    @pytest.mark.parametrize("values", [(0.5, 0.5), (-1.0, 2.0)])
    def test_repeated_entries_cannot_become_valid_counts(self, values: tuple[float, float]) -> None:
        source = _compressed(list(values), [0, 0], "float64")
        with pytest.raises(ReaderFormatError, match="repeated"):
            _h5_counts(source)

    def test_sorts_unique_entries_without_summing(self) -> None:
        source = _compressed([2**30, 1], [1, 0], "float32")

        result = _h5_counts(source)

        assert isinstance(result, sparse.csr_array)
        assert result.has_canonical_format
        assert result.dtype == np.dtype(np.float32)
        np.testing.assert_array_equal(result.data, [1, 2**30])

    @pytest.mark.parametrize(
        ("dtype", "value", "expected"),
        [
            ("bool", 1, "float32"),
            ("int32", 2**24, "float32"),
            ("int64", 2**24 + 1, "float64"),
            ("float32", 2**30, "float32"),
            ("float64", 7, "float32"),
            ("float64", 2**24 + 1, "float64"),
        ],
    )
    def test_stores_counts_as_float32_or_float64(self, dtype: str, value: int, expected: str) -> None:
        result = _h5_counts(sparse.csr_array(np.array([[value]], dtype=dtype)))
        assert isinstance(result, sparse.csr_array)
        assert result.dtype == np.dtype(expected)
        assert int(result.data[0]) == value

    def test_canonical_float32_counts_are_reused(self) -> None:
        data = sparse.csr_array(np.asarray([[0, 1, 100_000]], dtype=np.float32))
        assert _h5_counts(data) is data

    @pytest.mark.parametrize("value", [-1, 0.5])
    def test_rejects_malformed_counts(self, value: float) -> None:
        source = sparse.csr_array(np.asarray([[value]], dtype=np.float32))
        with pytest.raises(ReaderFormatError, match="negative or fractional"):
            _h5_counts(source)

    def test_empty_counts(self) -> None:
        result = _h5_counts(sparse.csr_array((2, 2), dtype=np.float32))
        assert isinstance(result, sparse.csr_array)
        assert result.shape == (2, 2)
