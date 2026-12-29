"""Selection-aware discovery of flat, unversioned ROI files."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.seqfish._layout import DEFAULT_ELEMENTS, discover_layout

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata_io.readers.seqfish._layout import Element


class TestDiscovery:
    @pytest.mark.parametrize(
        ("element", "required"),
        [
            ("table", ("CellxGene.csv", "CellCoordinates.csv")),
            ("cell_circles", ("CellCoordinates.csv",)),
            ("transcripts", ("TranscriptList.csv", "CellxGene.csv")),
            ("cell_boundaries", ("Boundaries.geojson", "DAPI.tiff")),
            ("dapi_image", ("DAPI.tiff",)),
            ("cell_labels", ("Segmentation.tiff", "DAPI.tiff")),
        ],
    )
    def test_only_required_artifacts(self, tmp_path: Path, element: Element, required: tuple[str, ...]) -> None:
        for name in required:
            (tmp_path / f"A_{name}").touch()
        (tmp_path / f"._B_{required[0]}").touch()
        layout = discover_layout(tmp_path, frozenset([element]))
        assert [roi.prefix for roi in layout.rois] == ["A"]
        for name in required:
            path = tmp_path / f"A_{name}"
            path.unlink()
            path.mkdir()
            with pytest.raises(IsADirectoryError) as error:
                discover_layout(tmp_path, frozenset([element]))
            assert error.value.filename == str(path)
            path.rmdir()
            path.touch()

    def test_known_prefix_without_primary_file(self, tmp_path: Path) -> None:
        (tmp_path / "A_DAPI.tiff").touch()
        (tmp_path / "B_CellxGene.csv").touch()
        labels: frozenset[Element] = frozenset(["cell_labels"])
        with pytest.raises(ReaderFormatError, match="no ROI files"):
            discover_layout(tmp_path, labels)
        with pytest.raises(ReaderFormatError, match="unknown ROIs"):
            discover_layout(tmp_path, labels, rois=("a",))
        with pytest.raises(FileNotFoundError) as caught:
            discover_layout(tmp_path, labels, rois=("A",))
        assert caught.value.filename == str(tmp_path / "A_Segmentation.tiff")
        for filename in (
            "CellxGene.csv",
            "CellCoordinates.csv",
            "DAPI.tiff",
            "Segmentation.tiff",
            "TranscriptList.csv",
            "Boundaries.geojson",
        ):
            (tmp_path / f"C_{filename}").touch()
        (tmp_path / "C_CellCoordinates.csv").unlink()
        (tmp_path / "C_CellCoordinates.csv").symlink_to(tmp_path / "missing")
        assert [r.prefix for r in discover_layout(tmp_path, labels).rois] == ["C"]
        with pytest.raises(FileNotFoundError) as error:
            discover_layout(tmp_path, frozenset(DEFAULT_ELEMENTS))
        assert error.value.filename == str(tmp_path / "A_CellxGene.csv")

    def test_literal_empty_prefix_and_repaired_collisions(self, tmp_path: Path) -> None:
        for prefix in ("", "Roi 1", "roi_1", "_"):
            (tmp_path / f"{prefix}_DAPI.tiff").touch()
        images: frozenset[Element] = frozenset(["dapi_image"])
        with (
            pytest.warns(UserWarning, match="ROI file prefix"),
            pytest.raises(ReaderFormatError, match="equal ignoring case"),
        ):
            discover_layout(tmp_path, images)
        with pytest.warns(UserWarning, match="ROI file prefix"):
            layout = discover_layout(tmp_path, images, rois=("_", ""))
        assert [r.key("dapi_image") for r in layout.rois] == ["dapi_image__", "dapi_image_unnamed"]

    def test_disjoint_products_still_require_distinct_roi_frames(self, tmp_path: Path) -> None:
        (tmp_path / "Roi 1_CellCoordinates.csv").touch()
        (tmp_path / "Roi_1_DAPI.tiff").touch()
        with (
            pytest.warns(UserWarning, match="ROI file prefix"),
            pytest.raises(ReaderFormatError, match=r"equal ignoring case.*Roi_1"),
        ):
            discover_layout(tmp_path, "all")

    def test_root_kind(self, tmp_path: Path) -> None:
        path = tmp_path / "export"
        with pytest.raises(FileNotFoundError):
            discover_layout(path, frozenset(DEFAULT_ELEMENTS))
        path.touch()
        with pytest.raises(NotADirectoryError):
            discover_layout(path, frozenset(DEFAULT_ELEMENTS))


def test_primary_evidence_depends_on_selection(tmp_path: Path) -> None:
    for name in ("A_CellxGene.csv", "A_1_CellxGene.csv", "A_1_CellCoordinates.csv", "B_CellCoordinates.csv"):
        (tmp_path / name).touch()

    # Either CSV is evidence of a requested table. Discovery needs the pair to offer one.
    with pytest.raises(FileNotFoundError) as caught:
        discover_layout(tmp_path, frozenset(["table"]))
    assert caught.value.filename == str(tmp_path / "A_CellCoordinates.csv")
    layout = discover_layout(tmp_path, "all")
    assert [(roi.prefix, roi.elements) for roi in layout.rois] == [
        ("A_1", {"table", "cell_circles"}),
        ("B", {"cell_circles"}),
    ]
    with pytest.raises(ReaderFormatError, match="no ROI files"):
        discover_layout(tmp_path, frozenset(["transcripts"]))
    (tmp_path / "C_TranscriptList.csv").touch()
    with pytest.raises(FileNotFoundError) as missing:
        discover_layout(tmp_path, "all")
    assert missing.value.filename == str(tmp_path / "C_CellxGene.csv")
