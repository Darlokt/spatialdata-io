"""Bounded Pyxa expression and axes-only reads."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy.sparse import csr_array

from spatialdata_io.experimental.pyxa import _counts
from spatialdata_io.experimental.pyxa._counts import read_counts
from spatialdata_io.experimental.pyxa._schemas import bind_counts
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


@pytest.fixture
def counts(tmp_path: Path) -> ArtifactFile:
    return ArtifactFile(tmp_path / "counts.csv")


class TestCounts:
    @pytest.mark.parametrize(("large", "dtype"), [(2**24, np.float32), (2**24 + 1, np.float64), (2**53, np.float64)])
    def test_exact_precision_with_late_wide_values(
        self,
        counts: ArtifactFile,
        mocker: MockerFixture,
        large: int,
        dtype: type[np.float32 | np.float64],
    ) -> None:
        zero_count_cells = "".join(f"0,cell_{i},0,0\n" for i in range(10))
        counts.write_text(
            f"GeneB,cell_id,Blank1,GeneA\n2,007,0,1\n0,2,0,0\n{zero_count_cells}0,10,{large},0\n", encoding="utf-8"
        )
        mocker.patch.object(_counts, "_COUNT_BATCH_BYTES", 32)
        parsed = mocker.spy(_counts, "count_batch_to_csr")
        expression = read_counts(bind_counts(counts), expression=True)[0]
        assert isinstance(expression, csr_array)
        assert expression.dtype == np.dtype(dtype)
        assert_array_equal(expression.data, [2, 1, large])
        assert parsed.call_count >= 2

    @pytest.mark.parametrize(
        ("value", "message"), [(str(2**53 + 1), r"above 2\*\*53"), ("-1", "uint64"), ("2.0", "uint64"), ("", "uint64")]
    )
    def test_rejects_nonrepresentable_counts(self, counts: ArtifactFile, value: str, message: str) -> None:
        counts.write_text(f"cell_id,GeneB\n007,{value}\n", encoding="utf-8")
        with pytest.raises(ReaderFormatError, match=message):
            read_counts(bind_counts(counts), expression=True)

    @pytest.mark.parametrize("expression", [False, True])
    @pytest.mark.parametrize(
        ("rows", "reason"),
        [
            ("", "no count rows"),
            ("007,1\n007,2\n", "duplicate cell IDs"),
            ("007\n", "malformed CSV"),
            ("X_-1,2\n", "unassigned"),
        ],
    )
    def test_population_and_width(self, counts: ArtifactFile, rows: str, reason: str, *, expression: bool) -> None:
        counts.write_text("cell_id,GeneB\n" + rows)
        with pytest.raises(ReaderFormatError, match=reason):
            read_counts(bind_counts(counts), expression=expression)

    def test_omitted_values_are_not_decoded(self, counts: ArtifactFile) -> None:
        counts.write_text("X,cell_id,Y\n17,007,missing\n")
        source = bind_counts(counts)
        expression, ids = read_counts(source, expression=False)
        assert expression is None
        assert ids.tolist() == ["007"]
        with pytest.raises(ReaderFormatError, match="uint64"):
            read_counts(source, expression=True)

    def test_wide_sparse_counts_use_bounded_blocks(self, counts: ArtifactFile, mocker: MockerFixture) -> None:
        rows, columns = 1_100, 1_020
        with counts.open("w", encoding="utf-8") as handle:
            handle.write("cell_id," + ",".join(f"Gene{i}" for i in range(columns)) + "\n")
            for i in range(rows):
                handle.write(f"cell_{i},2{',0' * (columns - 1)}\n")
        parser = mocker.spy(_counts, "count_batch_to_csr")
        table, _ = read_counts(bind_counts(counts), expression=True)
        assert isinstance(table, csr_array)
        assert table.shape == (rows, columns)
        assert table.nnz == rows
        assert_array_equal(table.data, np.full(rows, 2, dtype=np.float32))
        assert_array_equal(table.indices, np.zeros(rows, dtype=np.int32))
        assert all(call.args[0].num_rows < rows for call in parser.call_args_list)
        assert sum(call.args[0].num_rows for call in parser.call_args_list) == rows

    def test_closes_count_stream_on_conversion_failure(self, counts: ArtifactFile, mocker: MockerFixture) -> None:
        counts.write_text(f"cell_id,GeneB\n007,{2**53 + 1}\n", encoding="utf-8")
        bound = bind_counts(counts)
        opened = mocker.spy(type(counts), "open")
        with pytest.raises(ReaderFormatError, match=r"above 2\*\*53"):
            read_counts(bound, expression=True)
        assert opened.spy_return.closed
