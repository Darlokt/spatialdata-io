"""Lazy newline-aligned CSV block partitions parsed by Arrow."""

from __future__ import annotations

import errno
import io
from functools import partial
from traceback import format_exception_only
from typing import TYPE_CHECKING

import cloudpickle
import dask
import pandas as pd
import pyarrow as pa
import pytest

from spatialdata_io.readers._utils.csv.blocks import read_csv_blocks
from spatialdata_io.readers._utils.csv.header import csv_header
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

if TYPE_CHECKING:
    from pathlib import Path

    import dask.dataframe as dd
    from pytest_mock import MockerFixture

_CONTEXT = SourceIdentity("test", "transcripts")
_HEADER = ("id", "gene", "x")


def _file(tmp_path: Path, payload: bytes, name: str = "transcripts.csv") -> ArtifactFile:
    path = ArtifactFile(tmp_path / name)
    path.write_bytes(payload)
    return path


def _partitions(frame: dd.DataFrame) -> list[pd.DataFrame]:
    return list(dask.compute(*frame.to_delayed(), scheduler="synchronous"))


class TestReadCsvBlocks:
    def test_cr_only_source_is_rejected(self, tmp_path: Path) -> None:
        path = _file(tmp_path, b"id,v\rfirst,1\rsecond,2\r")
        with pytest.raises(ReaderFormatError, match="line ending"):
            csv_header(path)

    def test_rejects_bare_cr_in_data_after_lf_header(self, tmp_path: Path) -> None:
        path = _file(tmp_path, b"id,v\nfirst,1\rsecond,2\n")
        blocks = read_csv_blocks(
            path, header=csv_header(path), schema=pa.schema({"id": pa.string()}), identity=_CONTEXT
        )
        with pytest.raises(ReaderFormatError, match="bare carriage return"):
            blocks.compute()

    @pytest.mark.parametrize("block_bytes", [8, 14, 1024])
    def test_bom_inside_identifier_is_literal(self, tmp_path: Path, block_bytes: int) -> None:
        path = _file(tmp_path, "id,v\nfirst,1\n\ufeffsecond,2\n".encode())
        result = read_csv_blocks(
            path,
            header=csv_header(path),
            schema=pa.schema({"id": pa.string()}),
            identity=_CONTEXT,
            block_bytes=block_bytes,
        ).compute()
        assert result["id"].tolist() == ["first", "\ufeffsecond"]

    # Arrow's typed CSV grammar, the numeric contract every reader documents.
    @pytest.mark.parametrize(
        ("token", "kind", "value"),
        [
            (b"18446744073709551615", pa.uint64(), 2**64 - 1),
            (b" 0x10\t", pa.uint64(), 16),
            (b"0xffffffffffffffff", pa.int64(), -1),
            (b"0x8000000000000000", pa.int64(), -(2**63)),
            (b"0.10000000000000002", pa.float64(), 0.10000000000000002),
            (b"9007199254740993", pa.float64(), 9007199254740992.0),
            (b"1e-400", pa.float64(), 0.0),
            (b"NA", pa.string(), "NA"),
            (b"", pa.string(), ""),
        ],
    )
    def test_arrow_grammar_parses_declared_types(
        self, tmp_path: Path, token: bytes, kind: pa.DataType, value: object
    ) -> None:
        path = _file(tmp_path, b"id,gene,x\n" + token + b",A,0\n")

        frame = read_csv_blocks(
            path, header=_HEADER, schema=pa.schema({"id": kind, "gene": pa.string()}), identity=_CONTEXT
        )
        result = frame.compute()

        assert frame.dtypes.tolist() == result.dtypes.tolist() == [pd.ArrowDtype(kind), pd.ArrowDtype(pa.string())]
        assert result["id"].tolist() == [value]
        assert not result.isna().any(axis=None)

    @pytest.mark.parametrize(
        ("token", "kind"),
        [
            (b"", pa.uint64()),
            (b"NA", pa.uint64()),
            (b"-1", pa.uint64()),
            (b"18446744073709551616", pa.uint64()),
            (b"0x10000000000000000", pa.uint64()),
            (b"9223372036854775808", pa.int64()),
            (b"2.0", pa.uint64()),
            (b"+1", pa.uint64()),
            (b"1_0", pa.uint64()),
        ],
    )
    def test_arrow_grammar_rejects_only_when_computed(self, tmp_path: Path, token: bytes, kind: pa.DataType) -> None:
        path = _file(tmp_path, b"id,gene,x\n" + token + b",A,0\n")
        frame = read_csv_blocks(path, header=_HEADER, schema=pa.schema({"id": kind}), identity=_CONTEXT)

        with pytest.raises(ReaderFormatError) as caught:
            frame.compute()

        assert any(str(path) in note for note in caught.value.__notes__)
        assert isinstance(caught.value.__cause__, pa.ArrowInvalid)

    @pytest.mark.parametrize("payload", [b"id,gene,x\n", b"id,gene,x"])
    def test_header_only_file_has_one_empty_typed_partition(self, tmp_path: Path, payload: bytes) -> None:
        path = _file(tmp_path, payload)
        types = {"id": pa.uint64(), "x": pa.float64()}

        frame = read_csv_blocks(path, header=_HEADER, schema=pa.schema(types), identity=_CONTEXT)

        result = frame.compute()
        assert frame.npartitions == 1
        assert result.empty
        assert result.dtypes.tolist() == frame.dtypes.tolist() == [pd.ArrowDtype(dtype) for dtype in types.values()]

    def test_quoting_line_endings_and_projection_order(self, tmp_path: Path) -> None:
        path = _file(tmp_path, b'\xef\xbb\xbfid,gene,x\r\n001,"say ""hi""",0\r\n002,"A,B",1')

        result = read_csv_blocks(
            path, header=_HEADER, schema=pa.schema({"gene": pa.string(), "id": pa.string()}), identity=_CONTEXT
        ).compute()

        assert list(result.columns) == ["gene", "id"]
        assert result["gene"].tolist() == ['say "hi"', "A,B"]
        assert result["id"].tolist() == ["001", "002"]

    @pytest.mark.parametrize(
        ("record", "lines"),
        [
            (b'1,"two\nlines",0\n', ('1,"two', 'lines",0')),
            (b'1,5" tall,0\n', ('1,5" tall,0',)),
            (b'1,"""",0\n2,A"\n', ('2,A"',)),
        ],
    )
    def test_odd_quotes_fail_at_every_block_size(self, tmp_path: Path, record: bytes, lines: tuple[str, ...]) -> None:
        path = _file(tmp_path, b"id,gene,x\n" + b"0,A,0\n" * 8 + record + b"3,C,2\n" * 8)

        for block_bytes in range(4, path.stat().st_size + 2):
            frame = read_csv_blocks(
                path, header=_HEADER, schema=pa.schema({"id": pa.string()}), identity=_CONTEXT, block_bytes=block_bytes
            )
            with pytest.raises(ReaderFormatError, match="odd number of double quotes") as raised:
                frame.compute(scheduler="synchronous")
            assert any(str(path) in note for note in raised.value.__notes__)
            assert any(repr(line) in str(raised.value) for line in lines)

    def test_paired_quotes_give_the_same_records_at_every_block_size(self, tmp_path: Path) -> None:
        rows = [f'{index},"G,{index} ""q""",{index}.5\n'.encode() for index in range(12)]
        path = _file(tmp_path, b"id,gene,x\n" + b"".join(rows))
        expected = [f'G,{index} "q"' for index in range(12)]

        for block_bytes in range(4, path.stat().st_size + 2):
            frame = read_csv_blocks(
                path,
                header=_HEADER,
                schema=pa.schema({"gene": pa.string()}),
                identity=_CONTEXT,
                block_bytes=block_bytes,
            )
            assert frame.compute(scheduler="synchronous")["gene"].tolist() == expected

    def test_construction_reads_no_record_and_serializes(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = _file(tmp_path, b"id,gene,x\n1,A,0.5\n")
        opened = mocker.spy(type(path), "open")

        frame = read_csv_blocks(
            path, header=_HEADER, schema=pa.schema({"gene": pa.string(), "x": pa.string()}), identity=_CONTEXT
        )

        assert all(call.args[0] != path for call in opened.call_args_list)
        cloudpickle.dumps(frame)
        assert list(frame.columns) == ["gene", "x"]
        assert frame.dtypes.tolist() == [pd.ArrowDtype(pa.string())] * 2

    # A 10-byte header line and 100 records of 12 bytes: max(1, 1210 // block_bytes) blocks.
    @pytest.mark.parametrize(("block_bytes", "npartitions"), [(2000, 1), (1210, 1), (605, 2), (121, 10), (64, 18)])
    def test_block_size_sets_the_partition_count_without_changing_records(
        self, tmp_path: Path, block_bytes: int, npartitions: int
    ) -> None:
        rows = [f"{index:03d},G{index:02d},{index % 7}.5\n".encode() for index in range(100)]
        path = _file(tmp_path, b"id,gene,x\n" + b"".join(rows))
        types = {"x": pa.float64()}
        whole = read_csv_blocks(
            path, header=_HEADER, schema=pa.schema({"id": pa.string(), "gene": pa.string(), **types}), identity=_CONTEXT
        )

        frame = read_csv_blocks(
            path,
            header=_HEADER,
            schema=pa.schema({"id": pa.string(), "gene": pa.string(), **types}),
            identity=_CONTEXT,
            block_bytes=block_bytes,
        )
        partitions = _partitions(frame)

        assert path.stat().st_size == 1210
        assert frame.npartitions == len(partitions) == npartitions
        indexed = pd.concat(partitions)
        assert indexed.index.is_unique
        assert not frame.known_divisions
        last = frame.get_partition(npartitions - 1).compute()
        pd.testing.assert_frame_equal(last, indexed.loc[last.index])
        combined = indexed.reset_index(drop=True)
        pd.testing.assert_frame_equal(combined, whole.compute(), check_exact=True)
        assert combined["id"].tolist() == [f"{index:03d}" for index in range(100)]

    def test_record_longer_than_a_block_leaves_empty_partitions(self, tmp_path: Path) -> None:
        path = _file(tmp_path, b"id,gene,x\n1,A,0\n2," + b"G" * 100 + b",1\n3,C,2\n")

        frame = read_csv_blocks(
            path, header=_HEADER, schema=pa.schema({"id": pa.string()}), identity=_CONTEXT, block_bytes=16
        )
        partitions = _partitions(frame)

        assert any(partition.empty for partition in partitions)
        assert pd.concat(partitions)["id"].tolist() == ["1", "2", "3"]

    def test_exact_record_boundaries_and_last_record_without_lf(self, tmp_path: Path) -> None:
        path = _file(tmp_path, b"id,x\r\n1,1\r\n2,2\r\n3,3\r\n4,4")
        frame = read_csv_blocks(
            path, header=("id", "x"), schema=pa.schema({"id": pa.uint64()}), identity=_CONTEXT, block_bytes=6
        )

        assert frame.get_partition(3).compute()["id"].tolist() == [4]
        assert frame.get_partition(0).compute()["id"].tolist() == [1]
        assert [part["id"].tolist() for part in _partitions(frame)] == [[1], [2], [3], [4]]
        assert frame.compute().index.tolist() == [0, 1, 2, 3]

    def test_wide_header_spans_partitions_and_preserves_typed_projection(self, tmp_path: Path) -> None:
        columns = tuple(f"ENSG{index:011d}_transcript_feature" for index in range(32_000))
        header_bytes = ",".join(columns).encode() + b"\r\n"
        values = ",".join(map(str, range(len(columns)))).encode()
        path = _file(tmp_path, header_bytes + values)
        header = csv_header(path)
        projected = tuple(range(31_999, 0, -31))
        schema = pa.schema([(columns[index], pa.uint16()) for index in projected])

        frame = read_csv_blocks(path, header=header, schema=schema, identity=_CONTEXT, block_bytes=64 * 1024)
        parts = _partitions(frame)

        assert len(header_bytes) > 1024 * 1024
        assert header == columns
        assert parts[0].empty
        [result] = [part for part in parts if not part.empty]
        assert list(result.columns) == schema.names
        assert result.dtypes.tolist() == [pd.ArrowDtype(pa.uint16())] * len(projected)
        assert result.iloc[0].tolist() == list(projected)

    @pytest.mark.parametrize("block_bytes", [1024 * 1024, 8 * 1024 * 1024])
    @pytest.mark.parametrize("ending", [b"\n", b"\r\n", b""])
    def test_long_record_keeps_its_projected_identity(self, tmp_path: Path, block_bytes: int, ending: bytes) -> None:
        path = _file(tmp_path, b"id,gene,x\nfirst," + b"A" * 900_000 + b",0\nlast," + b"G" * 2_200_000 + b",1" + ending)
        frame = read_csv_blocks(
            path, header=_HEADER, schema=pa.schema({"id": pa.string()}), identity=_CONTEXT, block_bytes=block_bytes
        )
        assert frame.compute()["id"].tolist() == ["first", "last"]

    @pytest.mark.parametrize(("record", "scheduler"), [(b"1,A\n", "processes"), (b"1,A,0,extra\n", "synchronous")])
    def test_unprojected_record_width_errors_only_when_its_partition_runs(
        self, tmp_path: Path, record: bytes, scheduler: str
    ) -> None:
        path = _file(tmp_path, b"id,gene,x\n" + b"0,A,0\n" * 4 + record, name="events.csv")
        identity = SourceIdentity("example", "transcripts", "v2")
        frame = read_csv_blocks(
            path, header=_HEADER, schema=pa.schema({"gene": pa.string()}), identity=identity, block_bytes=16
        )

        first = frame.partitions[0].compute()["gene"].tolist()
        assert first
        assert set(first) == {"A"}
        with pytest.raises(ReaderFormatError, match="malformed CSV") as raised:
            frame.partitions[-1].compute(scheduler=scheduler, num_workers=1)

        diagnostic = "".join(format_exception_only(raised.value))
        assert str(path) in diagnostic
        assert identity.reader in diagnostic
        assert identity.artifact in diagnostic
        assert "v2" in diagnostic

    def test_literal_glob_characters_in_the_path(self, tmp_path: Path) -> None:
        directory = tmp_path / "[roi]*?"
        directory.mkdir()
        path = _file(directory, b"id,gene,x\n1,A,0\n")

        result = read_csv_blocks(
            path, header=_HEADER, schema=pa.schema({"gene": pa.string()}), identity=_CONTEXT
        ).compute()

        assert result["gene"].tolist() == ["A"]

    @pytest.mark.parametrize("sibling", [False, True])
    @pytest.mark.parametrize("filename", [False, True])
    def test_literal_double_colons_in_local_paths(self, tmp_path: Path, *, sibling: bool, filename: bool) -> None:
        if sibling:
            (tmp_path / "run").write_bytes(b"id,gene,x\n8,B,9\n")
        if filename:
            path = _file(tmp_path, b"id,gene,x\n1,A,2\n", name="run::2026.csv")
        else:
            directory = tmp_path / "run::2026" / "slide" / "region"
            directory.mkdir(parents=True)
            path = _file(directory, b"id,gene,x\n1,A,2\n")

        result = read_csv_blocks(
            path, header=csv_header(path), schema=pa.schema({"gene": pa.string()}), identity=_CONTEXT
        ).compute()

        assert result["gene"].tolist() == ["A"]

    @pytest.mark.parametrize("delayed", [False, True])
    def test_unavailable_source_retains_os_error_and_context(self, tmp_path: Path, *, delayed: bool) -> None:
        path = _file(tmp_path, b"id,gene,x\n1,A,2\n")
        schema = pa.schema({"gene": pa.string()})
        construct = partial(read_csv_blocks, path, header=_HEADER, schema=schema, identity=_CONTEXT)
        read = construct().compute if delayed else construct
        path.unlink()

        with pytest.raises(FileNotFoundError) as caught:
            _ = read()

        assert caught.value.errno == errno.ENOENT
        assert caught.value.filename == str(path)
        assert any("transcripts" in note for note in caught.value.__notes__)

    @pytest.mark.parametrize("method", ["seek", "read", "readline"])
    def test_delayed_io_error_preserves_context_and_closes_source(
        self, tmp_path: Path, mocker: MockerFixture, method: str
    ) -> None:
        payload = b"id,gene,x\n" + b"1,A,2\n" * 8
        path = _file(tmp_path, payload)
        frame = read_csv_blocks(
            path, header=_HEADER, schema=pa.schema({"gene": pa.string()}), identity=_CONTEXT, block_bytes=16
        )
        source = io.BytesIO(payload)
        failure = OSError(errno.EIO, "injected read failure", str(path))
        mocker.patch.object(type(path), "open", return_value=source)
        mocker.patch.object(source, method, side_effect=failure)

        with pytest.raises(OSError, check=lambda error: error is failure):
            frame.get_partition(0).compute()

        assert failure.filename == str(path)
        assert any("transcripts" in note for note in failure.__notes__)
        assert source.closed
