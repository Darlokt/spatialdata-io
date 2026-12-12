"""Projected vocabulary and bounded expression decoding."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from scipy import sparse

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.merscope import _counts
from spatialdata_io.readers.merscope._counts import read_count_schema, read_counts

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


def _source(tmp_path: Path, text: str) -> ArtifactFile:
    path = tmp_path / "counts.csv"
    path.write_text(text)
    return ArtifactFile(path)


def _expression(path: ArtifactFile) -> sparse.csr_array:
    return read_counts(path, read_count_schema(path))[0]


class TestReadFeatureNames:
    """Vocabulary discovery reads only the header without decoding count rows."""

    def test_header_only(self, tmp_path: Path) -> None:
        counts = _source(tmp_path, "cell,B,Blank-1,A\nnot,a,valid,record,at,all\n")
        assert read_count_schema(counts).names == ["cell", "B", "Blank-1", "A"]

    @pytest.mark.parametrize("header", ["cell,A,A\n", '"unterminated\n'])
    def test_bad_header(self, tmp_path: Path, header: str) -> None:
        counts = _source(tmp_path, header)
        with pytest.raises(ReaderFormatError) as caught:
            read_count_schema(counts)
        assert caught.value.context == ReaderErrorContext("merscope", "count matrix")


class TestReadCounts:
    @pytest.mark.parametrize(("large", "dtype"), [(2**24, "float32"), (2**24 + 2, "float64"), (2**53, "float64")])
    def test_count_storage_boundaries_across_batches(
        self, tmp_path: Path, mocker: MockerFixture, large: int, dtype: str
    ) -> None:
        mocker.patch("spatialdata_io.readers.merscope._counts._BATCH_BYTES", 16)
        table = _expression(_source(tmp_path, f"cell,A\na,1\nb,{large}\n"))
        assert isinstance(table, sparse.csr_array)
        assert table.dtype == np.dtype(dtype)
        assert table.data.tolist() == [1, large]

    def test_row_batches_are_bounded_only_by_bytes(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """Compare a single 1 MiB block against many small blocks."""
        rows = 20_001
        counts = "cell,A,Blank-1\n" + "".join(f"c{row},{row % 3},{row % 5 == 0:d}\n" for row in range(rows))
        sources = _source(tmp_path, counts)
        blocks = mocker.spy(_counts, "count_batch_to_csr")

        table = _expression(sources)

        assert [call.args[0].num_rows for call in blocks.call_args_list] == [rows]
        # Source block size bounds typed batches independently of feature width.
        mocker.patch.object(_counts, "_BATCH_BYTES", 4096)
        blocks.reset_mock()
        small = _expression(sources)
        assert len(blocks.call_args_list) > 1
        assert max(call.args[0].num_rows for call in blocks.call_args_list) < rows
        assert table.dtype == small.dtype
        np.testing.assert_array_equal(table.data, small.data)
        np.testing.assert_array_equal(table.indices, small.indices)
        np.testing.assert_array_equal(table.indptr, small.indptr)

    @pytest.mark.parametrize("feature", ["A", "Blank-1"])
    @pytest.mark.parametrize("value", [2**53 + 1, 2**53 + 2, 2**63, 2**64 - 1])
    def test_rejects_count_or_control_above_float64_integer_range(
        self, tmp_path: Path, feature: str, value: int
    ) -> None:
        with pytest.raises(ReaderFormatError, match=r"counts above 2\*\*53") as caught:
            _expression(_source(tmp_path, f"cell,{feature}\na,1\nb,{value}\n"))
        assert caught.value.path == tmp_path / "counts.csv"
        assert caught.value.context == ReaderErrorContext("merscope", "count matrix")

    @pytest.mark.parametrize("counts", ["cell,A\n", "cell,A\na,1\na,2\n", "cell,A\na,2.0\n", "cell,A\n\x00,1\n"])
    def test_bad_counts(self, tmp_path: Path, counts: str) -> None:
        with pytest.raises(ReaderFormatError) as caught:
            _expression(_source(tmp_path, counts))
        assert caught.value.path == tmp_path / "counts.csv"

    @pytest.mark.parametrize("failure", [False, True])
    def test_streaming_reader_closes(self, tmp_path: Path, mocker: MockerFixture, *, failure: bool) -> None:
        files = _source(tmp_path, f"cell,A\na,{2**63 if failure else 1}\nb,0\n")
        reader = mocker.spy(type(files), "open")
        if failure:
            with pytest.raises(ReaderFormatError, match=r"counts above 2\*\*53"):
                _expression(files)
        else:
            _expression(files)
        assert reader.spy_return.closed


def test_malformed_late_batch_is_contextual(tmp_path: Path, mocker: MockerFixture) -> None:
    mocker.patch.object(_counts, "_BATCH_BYTES", 64)
    path = _source(tmp_path, "cell,A\n" + "".join(f"{row},1\n" for row in range(50)) + "51,bad\n")
    with pytest.raises(ReaderFormatError, match="count matrix") as caught:
        _expression(path)
    assert caught.value.path == path
