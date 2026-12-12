"""Bounded CosMx count and identity projections."""

from __future__ import annotations

import gzip
from typing import TYPE_CHECKING

import numpy as np
import pytest
from scipy import sparse

from spatialdata_io.readers._utils.csv.header import csv_header
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.cosmx import _counts
from spatialdata_io.readers.cosmx._counts import Counts, read_counts
from spatialdata_io.readers.cosmx._layout import CsvFile
from spatialdata_io.readers.cosmx._schemas import count_features

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture

_COUNTS = '"fov","cell_ID","B","HLA-A","NegPrb1"\n2,1,0,3,0\n1,0,9,9,9\n1,2,4,0,1\n1,1,0,0,2\n'


def _write(tmp_path: Path, name: str, text: str, *, compressed: bool = False) -> CsvFile:
    path = tmp_path / (f"{name}.gz" if compressed else name)
    path.write_bytes(gzip.compress(text.encode(), mtime=0) if compressed else text.encode())
    return CsvFile(ArtifactFile(path), compressed=compressed)


def _matrix(source: CsvFile) -> Counts:
    header = csv_header(source.path, context=ReaderErrorContext("cosmx", "count matrix"), compressed=source.compressed)
    return read_counts(source, count_features(header, source.path), expression=True)


class TestReadCounts:
    """Counts stream to exact float32/f64 CSR without background rows."""

    @pytest.mark.parametrize("compressed", [False, True])
    def test_background_removed_and_order_kept(
        self, tmp_path: Path, mocker: MockerFixture, *, compressed: bool
    ) -> None:
        mocker.patch("spatialdata_io.readers.cosmx._counts._BATCH_BYTES", 128)
        counts = _matrix(_write(tmp_path, "c.csv", _COUNTS, compressed=compressed))
        assert counts.expression is not None
        assert counts.features == ("B", "HLA-A", "NegPrb1")
        assert isinstance(counts.expression, sparse.csr_array)
        assert counts.expression.dtype == np.float32
        np.testing.assert_array_equal(counts.expression.toarray(), [[0, 3, 0], [4, 0, 1], [0, 0, 2]])
        assert counts.keys.get_level_values(0).tolist() == [2, 1, 1]
        assert counts.keys.get_level_values(1).tolist() == [1, 2, 1]

    @pytest.mark.parametrize(
        ("value", "dtype"),
        [(7, "float32"), (2**24, "float32"), (2**24 + 1, "float64"), (2**24 + 2, "float64"), (2**53, "float64")],
    )
    def test_adaptive_exact_counts(self, tmp_path: Path, value: int, dtype: str) -> None:
        text = f"fov,cell_ID,A,B\n1,1,1,0\n1,2,{value},2\n"
        counts = _matrix(_write(tmp_path, "c.csv", text))
        assert counts.expression is not None
        assert counts.expression.dtype == np.dtype(dtype)
        np.testing.assert_array_equal(counts.expression.data, [1, value, 2])

    @pytest.mark.parametrize("value", [2**53 + 1, 2**53 + 2, 2**63, 2**63 + 2048, 2**64 - 1])
    def test_rejects_counts_above_float64_integer_range(self, tmp_path: Path, value: int) -> None:
        with pytest.raises(ReaderFormatError, match=r"counts above 2\*\*53") as caught:
            _matrix(_write(tmp_path, "c.csv", f"fov,cell_ID,A\n1,1,{value}\n"))
        assert caught.value.path == tmp_path / "c.csv"
        assert caught.value.context == ReaderErrorContext("cosmx", "count matrix")

    def test_native_batches_preserve_exact_counts(self, tmp_path: Path, mocker: MockerFixture) -> None:
        # Only the last row needs float64, so every earlier block is float32 on its own.
        rows = "".join(
            f"{1 + row % 3},{row // 3 + 1},{row % 5},{(row * 7) % 4},{2**24 + 1 if row == 20_000 else row % 2}\n"
            for row in range(20_001)
        )
        path = _write(tmp_path, "c.csv", "fov,cell_ID,A,B,C\n" + rows)
        whole = _matrix(path)
        assert whole.expression is not None
        # The complete source fits the default parser block; smaller native batches keep exact CSR values.
        mocker.patch.object(_counts, "_BATCH_BYTES", 1024)
        batched = _matrix(path)
        assert batched.expression is not None
        assert whole.expression.dtype == batched.expression.dtype == np.float64
        assert whole.expression.nnz == batched.expression.nnz
        for name in ("data", "indices", "indptr"):
            np.testing.assert_array_equal(getattr(whole.expression, name), getattr(batched.expression, name))
        np.testing.assert_array_equal(whole.keys.get_level_values(0), batched.keys.get_level_values(0))
        np.testing.assert_array_equal(whole.keys.get_level_values(1), batched.keys.get_level_values(1))

    def test_truncated_gzip_stream_fails(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "c.csv", _COUNTS, compressed=True)
        path.path.write_bytes(path.path.read_bytes()[:-12])
        with pytest.raises(ReaderFormatError, match="invalid gzip data"):
            _matrix(path)

    def test_header_only(self, tmp_path: Path) -> None:
        counts = _matrix(_write(tmp_path, "c.csv", "fov,cell_ID,A\n"))
        assert counts.expression is not None
        assert counts.expression.shape == (0, 1)

    @pytest.mark.parametrize("compressed", [False, True])
    def test_background_counts_obey_the_typed_domain(self, tmp_path: Path, *, compressed: bool) -> None:
        path = _write(tmp_path, "c.csv", "fov,cell_ID,A\n1,0,-1\n", compressed=compressed)
        with pytest.raises(ReaderFormatError, match="malformed CSV") as caught:
            _matrix(path)
        assert caught.value.context == ReaderErrorContext("cosmx", "count matrix")
        assert caught.value.path == path.path

    @pytest.mark.parametrize("count", [2**24 + 2, 2**53])
    def test_maximum_unsigned_identifiers_remain_exact(self, tmp_path: Path, count: int) -> None:
        source = f"fov,cell_ID,A\n{2**64 - 1},{2**64 - 1},{count}\n"
        counts = _matrix(_write(tmp_path, "c.csv", source))
        assert counts.expression is not None
        assert (
            str(counts.keys.get_level_values(0).dtype)
            == str(counts.keys.get_level_values(1).dtype)
            == "uint64[pyarrow]"
        )
        assert counts.keys.get_level_values(0).tolist() == counts.keys.get_level_values(1).tolist() == [2**64 - 1]
        assert counts.keys.get_level_values(0).name is counts.keys.get_level_values(1).name is None
        assert counts.expression.dtype == np.dtype(np.float64)
        assert int(counts.expression.data[0]) == count

    @pytest.mark.parametrize("compressed", [False, True])
    def test_source_closes_when_a_record_is_malformed(
        self, tmp_path: Path, mocker: MockerFixture, *, compressed: bool
    ) -> None:
        path = _write(tmp_path, "c.csv", "fov,cell_ID,A\n1,1,1\n1,2\n", compressed=compressed)
        sources = mocker.spy(type(path.path), "open")
        with pytest.raises(ReaderFormatError, match=r"malformed CSV \(") as caught:
            _matrix(path)
        assert caught.value.context == ReaderErrorContext("cosmx", "count matrix")
        assert sources.spy_return_list
        assert all(source.closed for source in sources.spy_return_list)

    @pytest.mark.parametrize("cells", [(1, 2, 3), (0, 0, 0), (0, 2, 3)])
    def test_background_modes(self, tmp_path: Path, cells: tuple[int, ...]) -> None:
        text = "fov,cell_ID,A,B\n" + "".join(f"1,{cell},{i},0\n" for i, cell in enumerate(cells))
        counts = _matrix(_write(tmp_path, "c.csv", text))
        assert counts.expression is not None
        assert isinstance(counts.expression, sparse.csr_array)
        assert not isinstance(counts.expression, sparse.spmatrix)
        assert counts.expression.has_canonical_format
        assert counts.expression.dtype == np.float32
        expected = np.array([[i, 0] for i, cell in enumerate(cells) if cell], dtype=np.int64).reshape(-1, 2)
        np.testing.assert_array_equal(counts.expression.toarray(), expected)
        assert counts.keys.get_level_values(1).tolist() == [cell for cell in cells if cell]

    def test_large_sparse_expression_is_never_densified(self, tmp_path: Path, mocker: MockerFixture) -> None:
        features = [f"Gene{i}" for i in range(512)]
        rows = [f"1,{row + 1}," + ",".join("1" if i == row % 512 else "0" for i in range(512)) for row in range(2048)]
        path = _write(tmp_path, "c.csv", "fov,cell_ID," + ",".join(features) + "\n" + "\n".join(rows) + "\n")
        mocker.patch.object(sparse.csr_array, "toarray", side_effect=AssertionError("expression densified"))
        counts = _matrix(path)
        assert counts.expression is not None
        assert counts.expression.shape == (2048, 512)
        assert counts.expression.nnz == 2048
        np.testing.assert_array_equal(counts.expression.data, np.ones(2048, dtype=np.int64))

    @pytest.mark.parametrize(
        ("text", "match"),
        [
            ("fov,cell_ID,A\n1,1,0\n1,1,2\n", "duplicate"),
            ("fov,cell_ID,A\n1,1,1.5\n", "malformed CSV"),
            ("fov,cell_ID,A\n0,1,1\n", "missing or zero 'fov'"),
            ("fov,cell_ID,A\n1,1\n", r"malformed CSV \("),
        ],
    )
    def test_rejects(self, tmp_path: Path, text: str, match: str) -> None:
        with pytest.raises(ReaderFormatError, match=match):
            _matrix(_write(tmp_path, "c.csv", text))

    def test_owner_projection_checks_width_and_keys_only(self, tmp_path: Path) -> None:
        path = _write(tmp_path, "c.csv", "A,cell_ID,fov\nbad,0,1\nx,3,2\n")
        projected = read_counts(path, ("A",), expression=False)
        assert projected.expression is None
        assert projected.keys.tolist() == [(2, 3)]
        for row in ("x,3,2\n", "x,1\n", "x,1,0\n"):
            path = _write(tmp_path, "c.csv", "A,cell_ID,fov\nx,3,2\n" + row)
            with pytest.raises(ReaderFormatError):
                read_counts(path, ("A",), expression=False)

    def test_duplicate_keys_across_background_batches(self, tmp_path: Path, mocker: MockerFixture) -> None:
        mocker.patch.object(_counts, "_BATCH_BYTES", 64)
        source = _write(tmp_path, "c.csv", "fov,cell_ID,A\n2,9,1\n" + "2,0,9\n" * 50 + "2,9,2\n")
        with pytest.raises(ReaderFormatError, match="duplicate"):
            _matrix(source)
