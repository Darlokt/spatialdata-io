"""Projected Arrow IMC sidecar metadata and file ownership."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.steinbock._metadata import read_image_metadata

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture

_HEADER = b"image,width_px,height_px,num_channels,acquisition_width_um,acquisition_height_um\n"


class TestReadImageMetadata:
    """Own one source, validate full record widths and interpret selected rows."""

    @pytest.mark.parametrize("row", [b"s.tiff,12,8,3,6,20\n", b"s.tiff,12,8,3,6\n"])
    def test_one_owned_read_closes_on_success_and_failure(
        self, tmp_path: Path, mocker: MockerFixture, row: bytes
    ) -> None:
        owner = io.BytesIO(_HEADER + row)
        opened = mocker.patch("pathlib.Path.open", return_value=owner)
        path = ArtifactFile(tmp_path / "images.csv")
        if row.endswith(b"6\n"):
            with pytest.raises(ReaderFormatError, match=r"malformed CSV"):
                read_image_metadata(path, {"s.tiff"})
        else:
            metadata = read_image_metadata(path, {"s.tiff"})
            assert metadata["s.tiff"].shape == (8, 12)
            assert metadata["s.tiff"].spacing_um == (0.5, 2.5)
        assert owner.closed
        opened.assert_called_once_with("rb")

    @pytest.mark.parametrize(
        "content",
        [
            b"\xff",
            b"\x00",
            _HEADER + b"s.tiff,12,8,3,6,20\x00\n",
            _HEADER + b'"s.tiff,12,8,3,6,20\n',
            b"",
            b"image,width_px,height_px\ns.tiff,12,8,3,extra\n",
        ],
    )
    def test_invalid_source(self, tmp_path: Path, content: bytes) -> None:
        path = tmp_path / "images.csv"
        path.write_bytes(content)
        with pytest.raises(ReaderFormatError, match=r"images\.csv"):
            read_image_metadata(ArtifactFile(path), {"s.tiff"})

    def test_io_error_is_preserved_with_context(self, tmp_path: Path, mocker: MockerFixture) -> None:
        mocker.patch("pathlib.Path.open", side_effect=PermissionError("denied"))
        with pytest.raises(PermissionError) as caught:
            read_image_metadata(ArtifactFile(tmp_path / "images.csv"), set())
        assert any("steinbock" in note and "images.csv" in note for note in caught.value.__notes__)

    def test_empty_physical_fields_and_unselected_rows(self, tmp_path: Path) -> None:
        path = tmp_path / "images.csv"
        path.write_bytes(_HEADER + b"s.tiff,12,8,3,,\nother.tiff,0,8,3,-1,\n")
        metadata = read_image_metadata(ArtifactFile(path), {"s.tiff", "absent.tiff"})
        assert set(metadata) == {"s.tiff"}
        assert metadata["s.tiff"].spacing_um is None

    def test_present_dimensions_without_physical_columns(self, tmp_path: Path) -> None:
        path = tmp_path / "images.csv"
        path.write_text("height_px,extra,image,width_px,num_channels\n8,ignored,s.tiff,12,3\n", encoding="utf-8")
        metadata = read_image_metadata(ArtifactFile(path), {"s.tiff"})
        assert metadata["s.tiff"].shape == (8, 12)
        assert metadata["s.tiff"].spacing_um is None

    @pytest.mark.parametrize("ignored", [b"before\x00after", b"\xff"])
    def test_ignored_values_are_not_decoded_or_scanned(self, tmp_path: Path, ignored: bytes) -> None:
        """Projection preserves record-width checks without interpreting unused values."""
        path = tmp_path / "images.csv"
        path.write_bytes(b"image,width_px,height_px,num_channels,ignored\ns.tiff,12,8,3," + ignored + b"\n")

        metadata = read_image_metadata(ArtifactFile(path), {"s.tiff"})

        assert metadata["s.tiff"].shape == (8, 12)

    def test_ignored_fields_still_count_towards_record_width(self, tmp_path: Path) -> None:
        path = tmp_path / "images.csv"
        path.write_bytes(b"image,width_px,height_px,num_channels,ignored\ns.tiff,12,8\n")

        with pytest.raises(ReaderFormatError, match=r"malformed CSV"):
            read_image_metadata(ArtifactFile(path), {"s.tiff"})

    def test_duplicate_header_names_fail_before_projection(self, tmp_path: Path) -> None:
        path = tmp_path / "images.csv"
        path.write_bytes(b"image,width_px,height_px,num_channels,ignored,ignored\ns.tiff,12,8,3,x,y\n")

        with pytest.raises(ReaderFormatError, match=r"repeated column names"):
            read_image_metadata(ArtifactFile(path), {"s.tiff"})

    def test_malformed_numeric_token(self, tmp_path: Path) -> None:
        """Every row's dimensions follow Arrow's uint64 grammar, also for unselected images."""
        path = tmp_path / "images.csv"
        path.write_bytes(_HEADER + b"s.tiff,12,8,3,6,20\nother.tiff,12.0,8,3,6,20\n")

        with pytest.raises(ReaderFormatError, match=r"malformed CSV") as caught:
            read_image_metadata(ArtifactFile(path), {"s.tiff"})

        assert any(str(path) in note for note in caught.value.__notes__)

    def test_unselected_image_names_reject_nul(self, tmp_path: Path) -> None:
        path = tmp_path / "images.csv"
        path.write_bytes(_HEADER + b"s.tiff,12,8,3,6,20\nother\x00.tiff,12,8,3,6,20\n")

        with pytest.raises(ReaderFormatError, match=r"NUL"):
            read_image_metadata(ArtifactFile(path), {"s.tiff"})

    @pytest.mark.parametrize("name", [b"", b"other.tiff"])
    def test_unselected_empty_or_duplicate_identities_fail(self, tmp_path: Path, name: bytes) -> None:
        path = tmp_path / "images.csv"
        row = name + b",12,8,3,6,20\n"
        path.write_bytes(_HEADER + b"s.tiff,12,8,3,6,20\n" + row + row)
        with pytest.raises(ReaderFormatError, match=r"image names"):
            read_image_metadata(ArtifactFile(path), {"s.tiff"})

    def test_semantic_failure_closes_stream(self, tmp_path: Path, mocker: MockerFixture) -> None:
        owner = io.BytesIO(_HEADER + b"other.tiff,12,8,3,6,20\ns.tiff,0,8,3,6,20\n")
        mocker.patch("pathlib.Path.open", return_value=owner)
        with pytest.raises(ReaderFormatError, match=r"positive width_px"):
            read_image_metadata(ArtifactFile(tmp_path / "images.csv"), {"s.tiff"})
        assert owner.closed


@pytest.mark.parametrize(
    "row",
    [
        "s.tiff,12,8,0,6,20",
        "s.tiff,12,8,,6,20",
        "s.tiff,12,8,3,,20",
        "s.tiff,12,8,3,nan,20",
        "s.tiff,12,8,3,6,inf",
        "s.tiff,12,8,3,-1,20",
        "s.tiff,12,8,3,5e-324,20",
    ],
)
def test_selected_dimensions_and_extents(tmp_path: Path, row: str) -> None:
    path = ArtifactFile(tmp_path / "images.csv")
    path.write_bytes(_HEADER + row.encode())
    with pytest.raises(ReaderFormatError, match=r"images.csv"):
        read_image_metadata(path, {"s.tiff"})


def test_csv_grammar(tmp_path: Path) -> None:
    path = ArtifactFile(tmp_path / "images.csv")
    path.write_bytes(b'\xef\xbb\xbfimage,height_px,width_px,num_channels,other\n"s, in a.tiff",8,0xC,3,"a\nb"\n')
    assert read_image_metadata(path, {"s, in a.tiff"})["s, in a.tiff"].shape == (8, 12)
