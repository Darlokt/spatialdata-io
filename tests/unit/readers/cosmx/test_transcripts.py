"""Lazy CosMx transcript partitions for plain and member-aligned gzip sources."""

from __future__ import annotations

import gzip
import io
import pickle
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from dask.callbacks import Callback
from spatialdata.transformations import BaseTransformation, Identity, get_transformation

from spatialdata_io.readers._utils.csv import streams
from spatialdata_io.readers._utils.csv.blocks import read_csv_blocks
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.cosmx import _transcripts
from spatialdata_io.readers.cosmx._layout import CsvFile, inspect_transcripts
from spatialdata_io.readers.cosmx._transcripts import Assignments, read_transcripts
from spatialdata_io.readers.cosmx._transforms import Placement

if TYPE_CHECKING:
    from pathlib import Path

    from dask.dataframe import DataFrame
    from pytest_mock import MockerFixture

_HEADER = "fov,cell_ID,x_global_px,y_global_px,x_local_px,y_local_px,z,target,CellComp,extra\n"
_ROWS = [
    f"1,{i % 3},{1000.5 + i},{5000.25 + i},{0.5 + i},{0.25 + i},{i % 4 - 1},{'AB'[i % 2]},Nuclear,x\n"
    for i in range(10)
]
_FEATURES = ("A", "B", "C")
_PLACEMENTS = {1: Placement(1, 1, 1000.0, 5000.0)}


def _points(
    source: CsvFile, *, features: tuple[str, ...], placements: dict[int, Placement], pixel_size_um: float | None = None
) -> DataFrame:
    keys = pd.MultiIndex.from_arrays(
        [pd.Index(values, dtype="uint64[pyarrow]") for values in ([1, 1, 2**64 - 1], [1, 2, 2**64 - 1])]
    )
    return read_transcripts(
        inspect_transcripts(source),
        owners=Assignments(keys, None, pd.Index(features)),
        count_path=ArtifactFile(source.path.with_name("counts.csv")),
        placements=placements,
        pixel_size_um=pixel_size_um,
    )


def _plain(tmp_path: Path, rows: list[str] = _ROWS) -> CsvFile:
    path = tmp_path / "tx.csv"
    path.write_text(_HEADER + "".join(rows), encoding="utf-8")
    return CsvFile(ArtifactFile(path), compressed=False)


def _members(tmp_path: Path, rows: list[str] = _ROWS, size: int = 3) -> CsvFile:
    """Write fwrite-like output: a header member, then independent record-aligned members."""
    path = tmp_path / "tx.csv.gz"
    with path.open("wb") as handle:
        handle.write(gzip.compress(_HEADER.encode(), mtime=0))
        for start in range(0, len(rows), size):
            handle.write(gzip.compress("".join(rows[start : start + size]).encode(), mtime=0))
    return CsvFile(ArtifactFile(path), compressed=True)


def _small_blocks(mocker: MockerFixture) -> None:
    """Split plain sources into blocks of a few records."""
    mocker.patch.object(_transcripts, "read_csv_blocks", partial(read_csv_blocks, block_bytes=64))


def _expected() -> pd.DataFrame:
    return pd.read_csv(io.StringIO(_HEADER + "".join(_ROWS)))


class TestReadTranscripts:
    """Points are lazy, global, typed, and identical for every partitioning."""

    @pytest.mark.parametrize("compressed", [False, True])
    def test_literal_bom_prefix_survives_initial_and_later_partitions(
        self, tmp_path: Path, mocker: MockerFixture, *, compressed: bool
    ) -> None:
        parts = (
            (
                "target,fov,cell_ID,x_local_px,y_local_px,x_global_px,y_global_px,CellComp\r\n"
                '\ufeffA,1,0,1,2,1001,5002,"plasma, membrane"\r\n'
            ).encode(),
            b'A,1,0,2,3,1002,5003,"nuclear ""rim"""\r\n\r\n',
            "\ufeffA,1,0,3,4,1003,5004,Unassigned\r\n".encode(),
        )
        if compressed:
            parts = tuple(gzip.compress(part, mtime=0) for part in parts)
            mocker.patch.object(_transcripts, "_GZIP_RANGE_BYTES", len(parts[0]) + len(parts[1]))
        else:
            _small_blocks(mocker)
        path = ArtifactFile(tmp_path / ("tx.csv.gz" if compressed else "tx.csv"))
        path.write_bytes(b"".join(parts))
        points = _points(CsvFile(path, compressed=compressed), features=("A", "\ufeffA"), placements=_PLACEMENTS)

        assert points.npartitions > 1
        computed = points.compute()
        assert computed["target"].tolist() == ["\ufeffA", "A", "\ufeffA"]
        assert computed["CellComp"].tolist() == ["plasma, membrane", 'nuclear "rim"', "Unassigned"]

    @pytest.mark.parametrize("rows", [(), (b"\r\n", b"\n")], ids=["header-only", "blank-lines"])
    @pytest.mark.parametrize("compressed", [False, True])
    def test_header_and_blank_partitions_return_typed_empty_points(
        self, tmp_path: Path, mocker: MockerFixture, rows: tuple[bytes, ...], *, compressed: bool
    ) -> None:
        parts = (_HEADER.encode(), *rows)
        if compressed:
            parts = tuple(gzip.compress(part, mtime=0) for part in parts)
            mocker.patch.object(_transcripts, "_GZIP_RANGE_BYTES", 17)
            mocker.patch.object(_transcripts, "_READ_BYTES", 9)
        else:
            _small_blocks(mocker)
        path = ArtifactFile(tmp_path / ("tx.csv.gz" if compressed else "tx.csv"))
        path.write_bytes(b"".join(parts))
        points = _points(CsvFile(path, compressed=compressed), features=_FEATURES, placements=_PLACEMENTS)

        computed = points.compute()
        assert computed.empty
        assert computed["target"].cat.categories.tolist() == list(_FEATURES)
        assert computed["x"].dtype == np.dtype(np.float64)
        assert str(computed["cell_ID"].dtype) == "uint64[pyarrow]"

    @pytest.mark.parametrize("split_members", [False, True])
    def test_multiline_gzip_record_fails_at_every_partition_size(
        self, tmp_path: Path, mocker: MockerFixture, *, split_members: bool
    ) -> None:
        members = [gzip.compress(part.encode(), mtime=0) for part in (_HEADER, '1,1,1,2,3,4,0,A,"a\n', 'b",x\n')]
        if split_members:
            mocker.patch.object(_transcripts, "_GZIP_RANGE_BYTES", sum(map(len, members[:2])))
        path = ArtifactFile(tmp_path / "tx.csv.gz")
        path.write_bytes(b"".join(members))
        points = _points(CsvFile(path, compressed=True), features=_FEATURES, placements=_PLACEMENTS)
        with pytest.raises(ReaderFormatError, match="odd number of double quotes"):
            points.compute()

    @pytest.mark.parametrize("source", ["plain", "gzip"])
    def test_partitions_reproduce_source_rows(self, tmp_path: Path, mocker: MockerFixture, source: str) -> None:
        _small_blocks(mocker)
        mocker.patch("spatialdata_io.readers.cosmx._transcripts._GZIP_RANGE_BYTES", 40)
        mocker.patch("spatialdata_io.readers.cosmx._transcripts._READ_BYTES", 16)
        path = _plain(tmp_path) if source == "plain" else _members(tmp_path)
        tasks: list[object] = []
        with Callback(posttask=lambda *args: tasks.append(args)):
            points = _points(path, features=_FEATURES, placements=_PLACEMENTS)
        assert not tasks
        assert points.npartitions > 1
        result = points.compute()
        assert result.index.is_unique
        if source == "gzip":
            pd.testing.assert_index_equal(result.index, pd.RangeIndex(len(_ROWS)))
        pd.testing.assert_frame_equal(result[["x"]].join(result[["target"]]), result[["x", "target"]])
        expected = _expected()
        np.testing.assert_array_equal(result["x"].to_numpy(), expected["x_global_px"].to_numpy())
        np.testing.assert_array_equal(result["y"].to_numpy(), expected["y_global_px"].to_numpy())
        np.testing.assert_array_equal(result["x_local"].to_numpy(), expected["x_local_px"].to_numpy())
        assert result["target"].tolist() == expected["target"].tolist()
        assert result["target"].cat.categories.tolist() == list(_FEATURES)
        assert result["cell_ID"].tolist() == expected["cell_ID"].tolist()
        assert result["z_raw"].tolist() == expected["z"].tolist()
        assert result.columns.tolist() == [
            "x",
            "y",
            "target",
            "fov",
            "cell_ID",
            "x_local",
            "y_local",
            "z_raw",
            "CellComp",
        ]

    @pytest.mark.parametrize("pixel_size_um", [None, 0.5])
    def test_global_frame_is_micrometres_only_when_calibrated(
        self, tmp_path: Path, pixel_size_um: float | None
    ) -> None:
        points = _points(_plain(tmp_path), features=_FEATURES, placements=_PLACEMENTS, pixel_size_um=pixel_size_um)
        frames = get_transformation(points, get_all=True)
        assert isinstance(frames, dict)
        if pixel_size_um is None:
            assert set(frames) == {"global_pixels", "fov_1_pixels"}
            assert isinstance(frames["global_pixels"], Identity)
        else:
            assert set(frames) == {"global", "fov_1_pixels"}
            scale = frames["global"]
            assert isinstance(scale, BaseTransformation)
            np.testing.assert_array_equal(
                scale.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")), np.diag([0.5, 0.5, 1])
            )

    def test_frames_and_serialization(self, tmp_path: Path) -> None:
        points = _points(_plain(tmp_path), features=_FEATURES, placements=_PLACEMENTS)
        assert isinstance(get_transformation(points, "global_pixels"), Identity)
        transform = get_transformation(points, "fov_1_pixels")
        assert isinstance(transform, BaseTransformation)
        local = transform.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))
        np.testing.assert_array_equal(local, [[1, 0, -1000], [0, 1, -5000], [0, 0, 1]])
        restored = pickle.loads(pickle.dumps(points))  # noqa: S301, RUF100 - Only deserialize this test's own graph.
        assert len(restored.compute()) == len(_ROWS)

    def test_unknown_target_fails_when_its_partition_is_computed(self, tmp_path: Path, mocker: MockerFixture) -> None:
        _small_blocks(mocker)
        rows = [*_ROWS[:-1], _ROWS[-1].replace(",B,", ",Z,")]
        points = _points(_plain(tmp_path, rows), features=_FEATURES, placements=_PLACEMENTS)
        assert len(points.partitions[: points.npartitions - 1].compute()) > 0
        with pytest.raises(ReaderFormatError, match=r"unknown target values \['Z'\]") as caught:
            points.compute()
        assert caught.value.context == ReaderErrorContext("cosmx", "transcripts")

    @pytest.mark.parametrize(
        ("row", "match"),
        [
            ("1,1,inf,1,1,1,0,A,N,x\n", "nonfinite"),
            ("1,1,1,1,1,1,0,A,N\n", "malformed CSV"),
            ("0,1,1,1,1,1,0,A,N,x\n", "missing or zero 'fov'"),
        ],
    )
    @pytest.mark.parametrize("source", ["plain", "gzip"])
    def test_invalid_rows_fail_lazily(self, tmp_path: Path, row: str, match: str, source: str) -> None:
        path = _plain(tmp_path, [row]) if source == "plain" else _members(tmp_path, [row])
        points = _points(path, features=_FEATURES, placements=_PLACEMENTS)
        with pytest.raises(ReaderFormatError, match=match) as caught:
            points.compute()
        assert caught.value.context == ReaderErrorContext("cosmx", "transcripts")
        assert caught.value.path == path.path

    def test_native_point_annotations(self, tmp_path: Path) -> None:
        result = _points(_plain(tmp_path), features=_FEATURES, placements=_PLACEMENTS).compute()
        assert str(result["fov"].dtype) == str(result["cell_ID"].dtype) == "uint64[pyarrow]"
        assert str(result["z_raw"].dtype) == "int64[pyarrow]"
        assert str(result["x_local"].dtype) == str(result["y_local"].dtype) == "double[pyarrow]"
        assert result["x"].dtype == result["y"].dtype == np.dtype(np.float64)

    @pytest.mark.parametrize("source", ["plain", "gzip"])
    def test_uint64_keys_signed_z_and_correct_float_rounding(self, tmp_path: Path, source: str) -> None:
        rows = [
            f"{2**64 - 1},{2**64 - 1},0.10000000000000002,1e-400,1,2,{-(2**63)},A,NA,x\n",
            f"1,0,-0,3,4,5,{2**63 - 1},B,,x\n",
        ]
        path = _plain(tmp_path, rows) if source == "plain" else _members(tmp_path, rows, size=1)
        result = _points(path, features=_FEATURES, placements=_PLACEMENTS).compute()
        assert result["fov"].tolist() == [2**64 - 1, 1]
        assert result["cell_ID"].tolist() == [2**64 - 1, 0]
        assert result["z_raw"].tolist() == [-(2**63), 2**63 - 1]
        assert result["x"].iloc[0] == float("0.10000000000000002")
        assert result["y"].iloc[0] == 0.0
        assert np.signbit(result["x"].iloc[1])
        assert result["CellComp"].tolist() == ["NA", ""]

    @pytest.mark.parametrize("source", ["plain", "gzip"])
    def test_bad_unsigned_values_fail_when_computed(self, tmp_path: Path, source: str) -> None:
        rows = ["1,-1,1,2,3,4,-1,A,N,x\n"]
        path = _plain(tmp_path, rows) if source == "plain" else _members(tmp_path, rows)
        points = _points(path, features=_FEATURES, placements=_PLACEMENTS)
        with pytest.raises(ReaderFormatError, match="malformed CSV") as caught:
            points.compute()
        assert caught.value.path == path.path

    def test_signed_z_hexadecimal_spellings_wrap(self, tmp_path: Path) -> None:
        """Arrow reads signed hexadecimal as two's complement; ``z`` may be negative, so this is undetectable."""
        rows = ["1,1,1,2,3,4,0xffffffffffffffff,A,N,x\n"]
        result = _points(_plain(tmp_path, rows), features=_FEATURES, placements=_PLACEMENTS).compute()
        assert result["z_raw"].tolist() == [-1]

    def test_missing_columns_fail_at_construction(self, tmp_path: Path) -> None:
        path = tmp_path / "tx.csv"
        path.write_text("fov,target\n1,A\n", encoding="utf-8")
        with pytest.raises(ReaderFormatError, match="missing"):
            _ = _points(CsvFile(ArtifactFile(path), compressed=False), features=_FEATURES, placements=_PLACEMENTS)


class TestGzipLayout:
    """Contiguous record-aligned gzip members are verified without scanning for magic bytes."""

    def test_corrupt_first_owned_member_is_not_skipped(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = _members(tmp_path, size=1)
        header = gzip.compress(_HEADER.encode(), mtime=0)
        data = bytearray(path.path.read_bytes())
        # The second task owns this member; a later intact member must not hide its corrupt CRC.
        data[len(header) + len(gzip.compress(_ROWS[0].encode(), mtime=0)) - 8] ^= 0xFF
        path.path.write_bytes(data)
        mocker.patch("spatialdata_io.readers.cosmx._transcripts._GZIP_RANGE_BYTES", len(header))
        points = _points(path, features=_FEATURES, placements=_PLACEMENTS)
        with pytest.raises(ReaderFormatError, match="corrupt gzip member"):
            points.compute()

    def test_header_and_many_rows_in_first_member_stay_lazy(self, tmp_path: Path, mocker: MockerFixture) -> None:
        first_member = _HEADER + _ROWS[0] * 100_000
        # The member must dwarf one buffered read for the bound below to prove laziness.
        assert len(first_member) > 16 * io.DEFAULT_BUFFER_SIZE
        path = tmp_path / "tx.csv.gz"
        path.write_bytes(gzip.compress(first_member.encode(), mtime=0) + gzip.compress(_ROWS[1].encode(), mtime=0))
        decoder = mocker.spy(_transcripts, "_decode_member")
        # Measure decompressed bytes produced during the eager header read.
        header_reader = mocker.spy(streams._GzipStream, "readinto")
        points = _points(CsvFile(ArtifactFile(path), compressed=True), features=_FEATURES, placements=_PLACEMENTS)
        decoder.assert_not_called()
        assert 0 < sum(header_reader.spy_return_list) <= io.DEFAULT_BUFFER_SIZE
        # Every first-member row is returned once, including when it crosses compressed task ranges.
        assert len(points.compute()) == 100_001

    def test_without_optional_annotations(self, tmp_path: Path) -> None:
        path = tmp_path / "tx.csv"
        path.write_text(
            "fov,cell_ID,x_global_px,y_global_px,x_local_px,y_local_px,target\n1,0,1,2,3,4,A\n", encoding="utf-8"
        )
        result = _points(
            CsvFile(ArtifactFile(path), compressed=False), features=_FEATURES, placements=_PLACEMENTS
        ).compute()
        assert result.columns.tolist() == ["x", "y", "target", "fov", "cell_ID", "x_local", "y_local"]

    def test_truncated_final_member_fails(self, tmp_path: Path) -> None:
        path = _members(tmp_path)
        path.path.write_bytes(path.path.read_bytes()[:-5])
        points = _points(path, features=_FEATURES, placements=_PLACEMENTS)
        with pytest.raises(ReaderFormatError, match="corrupt gzip member"):
            points.compute()

    def test_corrupt_header_member_fails(self, tmp_path: Path) -> None:
        path = _members(tmp_path)
        data = bytearray(path.path.read_bytes())
        header_member = len(gzip.compress(_HEADER.encode(), mtime=0))
        data[header_member - 8] ^= 0xFF
        path.path.write_bytes(bytes(data))
        with pytest.raises(ReaderFormatError, match=r"corrupt gzip member|invalid gzip data"):
            _points(path, features=_FEATURES, placements=_PLACEMENTS).compute()

    def test_single_stream_gzip_is_supported(self, tmp_path: Path) -> None:
        path = tmp_path / "tx.csv.gz"
        path.write_bytes(gzip.compress((_HEADER + "".join(_ROWS)).encode(), mtime=0))
        result = _points(
            CsvFile(ArtifactFile(path), compressed=True), features=_FEATURES, placements=_PLACEMENTS
        ).compute()
        assert len(result) == len(_ROWS)

    def test_not_gzip_fails_at_construction(self, tmp_path: Path) -> None:
        path = tmp_path / "tx.csv.gz"
        path.write_bytes(b"fov,target\n")
        with pytest.raises(ReaderFormatError, match="invalid gzip data"):
            _ = _points(CsvFile(ArtifactFile(path), compressed=True), features=_FEATURES, placements=_PLACEMENTS)

    def test_member_ending_inside_a_record_fails(self, tmp_path: Path) -> None:
        path = tmp_path / "tx.csv.gz"
        data = "".join(_ROWS)
        with path.open("wb") as handle:
            handle.write(gzip.compress(_HEADER.encode(), mtime=0))
            handle.write(gzip.compress(data[:30].encode(), mtime=0))
            handle.write(gzip.compress(data[30:].encode(), mtime=0))
        points = _points(CsvFile(ArtifactFile(path), compressed=True), features=_FEATURES, placements=_PLACEMENTS)
        with pytest.raises(ReaderFormatError, match="record-aligned"):
            points.compute()

    def test_corrupt_member_fails(self, tmp_path: Path) -> None:
        path = _members(tmp_path)
        data = bytearray(path.path.read_bytes())
        data[-12] ^= 0xFF
        path.path.write_bytes(bytes(data))
        points = _points(path, features=_FEATURES, placements=_PLACEMENTS)
        with pytest.raises(ReaderFormatError, match="corrupt gzip member"):
            points.compute()

    def test_crossed_ranges_serialize_and_return_every_row_once(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = _members(tmp_path, size=10)
        mocker.patch("spatialdata_io.readers.cosmx._transcripts._GZIP_RANGE_BYTES", 8)
        points = _points(path, features=_FEATURES, placements=_PLACEMENTS)
        restored = pickle.loads(pickle.dumps(points))  # noqa: S301, RUF100 - Deserialize this test's own graph.
        assert restored.npartitions > 10
        assert len(restored.compute(scheduler="processes")) == len(_ROWS)

    @pytest.mark.parametrize("trailer", [b"junk", b"\x1f\x8b\x08\x00"])
    def test_trailing_corruption_is_not_skipped(self, tmp_path: Path, trailer: bytes) -> None:
        path = _members(tmp_path)
        path.path.write_bytes(path.path.read_bytes() + trailer)
        points = _points(path, features=_FEATURES, placements=_PLACEMENTS)
        with pytest.raises(ReaderFormatError, match="corrupt gzip member"):
            points.compute()

    @pytest.mark.parametrize("corrupt", [False, True])
    def test_lazy_sources_close_on_success_and_failure(
        self, tmp_path: Path, mocker: MockerFixture, *, corrupt: bool
    ) -> None:
        path = _members(tmp_path)
        if corrupt:
            path.path.write_bytes(path.path.read_bytes()[:-4])
        points = _points(path, features=_FEATURES, placements=_PLACEMENTS)
        sources = mocker.spy(type(path.path), "open")
        if corrupt:
            with pytest.raises(ReaderFormatError, match="corrupt gzip member"):
                points.compute(scheduler="single-threaded")
        else:
            assert len(points.compute(scheduler="single-threaded")) == len(_ROWS)
        assert sources.spy_return_list
        assert all(handle.closed for handle in sources.spy_return_list)

    @pytest.mark.parametrize("defect", ["target", "crc", "width"])
    def test_later_range_requires_prior_integrity_but_defers_semantics(
        self, tmp_path: Path, mocker: MockerFixture, defect: str
    ) -> None:
        first = gzip.compress(_HEADER.encode(), mtime=0)
        row = {"target": _ROWS[0].replace(",A,", ",bad,"), "width": "1,2\n", "crc": _ROWS[0]}[defect]
        member = bytearray(gzip.compress(row.encode(), mtime=0))
        if defect == "crc":
            member[-8] ^= 1
        path = tmp_path / "tx.csv.gz"
        path.write_bytes(first + member + gzip.compress(_ROWS[1].encode(), mtime=0))
        mocker.patch.object(_transcripts, "_GZIP_RANGE_BYTES", len(first) + len(member))
        points = _points(CsvFile(ArtifactFile(path), compressed=True), features=_FEATURES, placements=_PLACEMENTS)
        if defect == "target":
            assert points.partitions[1].compute()["target"].tolist() == ["B"]
            with pytest.raises(ReaderFormatError, match=r"unknown target values \['bad'\]"):
                points.compute()
        else:
            with pytest.raises(ReaderFormatError, match=r"corrupt gzip member|malformed CSV"):
                points.partitions[1].compute()

    @pytest.mark.parametrize("when", ["before_graph", "before_compute"])
    def test_deleted_gzip_has_original_io_error_and_context(self, tmp_path: Path, when: str) -> None:
        source = _members(tmp_path)
        projection = inspect_transcripts(source)
        keys = pd.MultiIndex.from_tuples([(1, 1)])
        owners = Assignments(keys, None, pd.Index(_FEATURES))
        if when == "before_graph":
            source.path.unlink()
            with pytest.raises(FileNotFoundError) as exc:
                _ = read_transcripts(projection, owners=owners, count_path=source.path, placements=_PLACEMENTS)
        else:
            points = read_transcripts(projection, owners=owners, count_path=source.path, placements=_PLACEMENTS)
            source.path.unlink()
            with pytest.raises(FileNotFoundError) as exc:
                points.compute()
        assert exc.value.filename == str(source.path)
        assert any("cosmx" in note and "transcripts" in note for note in exc.value.__notes__)
