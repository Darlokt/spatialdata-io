"""Matrix Market text boundaries used by the 10x count reader."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

import numpy as np
import pyarrow as pa
import pytest

from spatialdata_io.readers._utils.counts import mtx
from spatialdata_io.readers._utils.counts.mtx import MtxMember
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


class TestBlocks:
    def test_arbitrary_block_alignment_preserves_records(self, mocker: MockerFixture) -> None:
        mocker.patch.object(mtx, "_BLOCK_BYTES", 17)
        source = b"1 2 4\n\t2  3 +6 \r\n  % comment\n3 4 007"
        records = [line for block in mtx._blocks(io.BytesIO(source)) for line in block.splitlines() if line]
        assert records == [b"1 2 4", b"2 3 6", b"3 4 007"]

    def test_skips_comment_only_block(self, mocker: MockerFixture) -> None:
        mocker.patch.object(mtx, "_BLOCK_BYTES", 8)
        assert list(mtx._blocks(io.BytesIO(b"% hello\n1 1 2\n"))) == [b"1 1 2\n"]

    def test_rejects_unbounded_line(self, mocker: MockerFixture) -> None:
        mocker.patch.object(mtx, "_BLOCK_BYTES", 8)
        with pytest.raises(ValueError, match="record exceeds"):
            tuple(mtx._blocks(io.BytesIO(b"1 2 " + b"7" * 20)))


class TestDimensions:
    def test_rejects_unbounded_header_comment(self, mocker: MockerFixture) -> None:
        mocker.patch.object(mtx, "_BLOCK_BYTES", 8)
        with pytest.raises(ValueError, match="size or comment"):
            mtx._dimensions(io.BytesIO(b"%" * 16 + b"\n1 1 0\n"))


class TestCoordinates:
    @pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
    def test_accumulates_columns_across_source_blocks(
        self, mocker: MockerFixture, index_dtype: type[np.int32 | np.int64]
    ) -> None:
        mocker.patch.object(mtx, "_BLOCK_BYTES", 48)
        limit = np.iinfo(index_dtype).max
        stream = io.BytesIO(f"1 2 3\n{limit} 1 4\n% comment\n2 1 {2**53}\n1 2 0\n".encode())

        result = mtx._coordinates(stream, (limit, 2), 4)

        assert result is not None
        features, barcodes, counts = result
        assert features.dtype == barcodes.dtype == index_dtype
        assert counts.dtype == np.int64
        np.testing.assert_array_equal(features, [1, limit, 2, 1])
        np.testing.assert_array_equal(barcodes, [2, 1, 1, 2])
        np.testing.assert_array_equal(counts, [3, 4, 2**53, 0])


class TestMtxCounts:
    @pytest.mark.parametrize("record", [b"1 1 9223372036854775808\n", b"1 1 7 0\n"], ids=["overflow", "extra-field"])
    def test_rejects_unparseable_coordinates(self, record: bytes) -> None:
        with pytest.raises(pa.ArrowInvalid):
            mtx._coordinates(io.BytesIO(record), (1, 1), 1)

    @pytest.mark.parametrize(
        ("dimensions", "records", "reason"),
        [
            ("1 1 2", "1 1 -1\n1 1 2", "negative MatrixMarket count"),
            ("1 1 1", "1 1 1.5", "decimal integer fields"),
            ("1 1 1", "1 1 2e5", "decimal integer fields"),
            ("1 1 1", "1 1 1_0", "decimal integer fields"),
            ("1 1 1", "1 1 7%junk", "decimal integer fields"),
            ("1 1 1", "1 1 0x10", "decimal integer fields"),
            ("1 1 1", "1+1 1 2", "decimal integer fields"),
            ("1 1 2", "1 1 9223372036854775807\n1 1 1", "exceed int64"),
            ("1 1 1", "0 1 7", "outside the declared"),
            ("1 1 1", "1 2 7", "outside the declared"),
            ("1 1 2", "1 1 7", "expected 2 Matrix Market records"),
            ("1 1 1000000000000", "1 1 7", "expected 1000000000000 Matrix Market records"),
            ("1 1 0", "1 1 0", "declares 0 records"),
            ("1 1 -1", "", "three nonnegative integer"),
            ("", "", "three nonnegative integer"),
            ("2 1 0", "", "do not match annotations"),
        ],
    )
    def test_rejects_malformed_records(self, tmp_path: Path, dimensions: str, records: str, reason: str) -> None:
        path = ArtifactFile(tmp_path / "matrix.mtx")
        path.write_text(f"%%MatrixMarket matrix coordinate integer general\n{dimensions}\n{records}\n")
        with pytest.raises(ValueError, match=reason):
            mtx._mtx_counts(MtxMember(path, compressed=False), (1, 1))
