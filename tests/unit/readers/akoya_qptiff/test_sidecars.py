"""Bounded, projected and contextual parsing for QPI sidecar files."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import require_file
from spatialdata_io.readers.akoya_qptiff._sidecars import read_sidecars

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture

    from spatialdata_io.readers._utils.metadata.json import JsonValue


def _read(source: Path, *names: str) -> dict[str, JsonValue]:
    path = require_file(source)
    return read_sidecars(
        path if path.suffix == ".xpd" else None,
        path if path.suffix == ".csv" else None,
        names=set(names),
        channel_count=len(names),
    )


class TestReadSidecars:
    @pytest.mark.parametrize(
        ("suffix", "data", "failure"),
        [
            (".xpd", b"\x80", "invalid UTF-8"),
            (".xpd", b"{", "malformed JSON"),
            (".xpd", b'{"wells": 42}', "non-array wells"),
            (".xpd", b'{"wells":[{"items": {}}]}', "non-array items"),
            (".csv", b"x\nCD3\n", "one named Marker column"),
            (".csv", b"Marker,Marker\nCD3,CD4\n", "repeated column names"),
            (".csv", b"Marker,Other\nCD3,too,many\n", "CSV"),
        ],
    )
    def test_invalid_metadata_reports_sidecar_source(
        self, tmp_path: Path, suffix: str, data: bytes, failure: str
    ) -> None:
        path = tmp_path / f"sample{suffix}"
        path.write_bytes(data)
        with pytest.raises(ReaderFormatError, match=failure) as exc:
            _read(path, "CD3")
        artifact = "XPD protocol" if suffix == ".xpd" else "channels.csv"
        notes = exc.value.__notes__
        assert any(artifact in note and str(path) in note for note in notes)
        assert all("(version " not in note for note in notes)

    @pytest.mark.parametrize("suffix", [".csv", ".xpd"])
    def test_sidecar_size_is_bounded(self, tmp_path: Path, mocker: MockerFixture, suffix: str) -> None:
        mocker.patch("spatialdata_io.readers.akoya_qptiff._sidecars._SIDECAR_BYTES", 7)
        path = tmp_path / f"sample{suffix}"
        path.write_bytes(b"Marker\nCD3\n")
        with pytest.raises(ReaderFormatError, match="exceeding 7 bytes"):
            _read(
                path,
                "CD3",
            )

    def test_reports_mismatched_distinct_marker_counts(self, tmp_path: Path) -> None:
        path = tmp_path / "sample.channels.csv"
        path.write_text("Marker,Ignored\nDAPI,c\nDAPI,d\nCD4,e\nBLANK,foo\n,F\n")
        with pytest.warns(UserWarning, match="2 distinct markers.*1 match"):
            result = _read(path, "DAPI", "CD3")
        assert result == {"channels_csv": {"marker_count": 2, "matching_marker_count": 1}}

    @pytest.mark.parametrize(
        ("row", "failure"), [("Channel:0:0,Yes,No,other", "CSV"), ("Channel:0:0,Yes,No,No", "one row for each")]
    )
    def test_hubmap_requires_one_complete_row_per_channel(self, tmp_path: Path, row: str, failure: str) -> None:
        path = tmp_path / "sample.channels.csv"
        path.write_text(
            "channel id,is channel used for nuclei segmentation,is channel used for cell segmentation,is antibody\n"
            + row
            + "\n"
        )
        with pytest.raises(ReaderFormatError, match=failure):
            _read(path, "DAPI", "CD3")
