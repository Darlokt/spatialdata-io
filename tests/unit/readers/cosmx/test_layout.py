"""Deterministic CosMx artifact discovery, prefixes, compression, and FOV rasters."""

from __future__ import annotations

import gzip
from typing import TYPE_CHECKING

import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.cosmx._layout import (
    Element,
    PointsSource,
    TableSource,
    discover_layout,
    validate_file_prefix,
)

if TYPE_CHECKING:
    from pathlib import Path


def _touch(root: Path, *relative: str) -> Path:
    for name in relative:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        data = b""
        if "_metadata_" in name:
            data = b"fov,cell_ID,CenterX_local_px,CenterY_local_px,CenterX_global_px,CenterY_global_px\n"
        elif "_fov_positions_" in name:
            data = b"fov,x_px,y_px\n"
        elif "_exprMat_" in name:
            data = b"fov,cell_ID,A\n"
        elif "_tx_" in name:
            data = b"fov,cell_ID,x_global_px,y_global_px,x_local_px,y_local_px,target\n"
        path.write_bytes(gzip.compress(data, mtime=0) if name.endswith(".gz") else data)
    return root


_TABLE: frozenset[Element] = frozenset(("table",))
_CORE = ("Run_1_exprMat_file.csv", "Run_1_metadata_file.csv")


class TestDiscoverLayout:
    """One inventory per call; optional artifacts are absent rather than guessed."""

    def test_complete_export_in_numeric_fov_order(self, tmp_path: Path) -> None:
        root = _touch(
            tmp_path,
            *_CORE,
            "Run_1_fov_positions_file.csv.gz",
            "Run_1_tx_file.csv",
            "Run_1-polygons.csv.gz",
            "CellComposite/CellComposite_F010.jpg",
            "CellComposite/CellComposite_F002.PNG",
            "CellComposite/.DS_Store",
            "CellLabels/CellLabels_F002.tif",
            "CellLabels/CellLabels_F010.TIFF",
            "CellOverlay/CellOverlay_F002.jpg",
        )
        layout = discover_layout(root, file_prefix=None, elements=None)
        assert layout.file_prefix == "Run_1"
        assert isinstance(layout.source, TableSource)
        assert layout.source.path.name == "Run_1_exprMat_file.csv"
        assert not layout.source.compressed
        assert layout.source.features == ("A",)
        assert layout.fov_positions is not None
        assert layout.fov_positions.path.name == "Run_1_fov_positions_file.csv.gz"
        assert layout.fov_positions.compressed
        assert layout.source.transcripts is not None
        assert layout.source.transcripts.path.name == "Run_1_tx_file.csv"
        assert [(item.fov, item.path.name) for item in layout.images] == [
            (2, "CellComposite_F002.PNG"),
            (10, "CellComposite_F010.jpg"),
        ]
        assert [item.encoding for item in layout.images] == ["png", "jpeg"]
        assert layout.labels is not None
        assert layout.labels.directory == root / "CellLabels"
        assert [item.fov for item in layout.labels.files] == [2, 10]

    def test_minimal_export_without_transcripts(self, tmp_path: Path) -> None:
        layout = discover_layout(_touch(tmp_path, *_CORE), file_prefix=None, elements=_TABLE)
        assert layout.fov_positions is None
        assert isinstance(layout.source, TableSource)
        assert layout.source.transcripts is None
        assert layout.images == ()
        assert layout.labels is None

    def test_explicit_prefix_selects_one_of_several_exports(self, tmp_path: Path) -> None:
        root = _touch(tmp_path, *_CORE, "Run_2_exprMat_file.csv.gz", "Run_2_metadata_file.csv.gz")
        layout = discover_layout(root, file_prefix="Run_2", elements=_TABLE)
        assert layout.file_prefix == "Run_2"
        assert isinstance(layout.source, TableSource)
        assert layout.source.path.name == "Run_2_exprMat_file.csv.gz"

    def test_partial_second_acquisition_also_makes_raster_ownership_ambiguous(self, tmp_path: Path) -> None:
        root = _touch(tmp_path, *_CORE, "Run_2_metadata_file.csv.gz", "CellLabels/CellLabels_F002.tif")
        with pytest.raises(ReaderFormatError, match=r"ambiguous raster ownership.*Run_1.*Run_2"):
            discover_layout(root, file_prefix="Run_1", elements=None)

    @pytest.mark.parametrize("prefix", ["Lung 5", "Lung\n5", "  ", "a:b", "_"])
    def test_any_file_name_prefix_is_discovered_and_selected(self, tmp_path: Path, prefix: str) -> None:
        root = _touch(tmp_path, f"{prefix}_exprMat_file.csv", f"{prefix}_metadata_file.csv")
        for file_prefix in (None, prefix):
            layout = discover_layout(root, file_prefix=file_prefix, elements=_TABLE)
            assert layout.file_prefix == prefix
            assert layout.metadata.path.name == f"{prefix}_metadata_file.csv"

    @pytest.mark.parametrize("dotfile", [False, True])
    def test_present_empty_labels_fail(self, tmp_path: Path, *, dotfile: bool) -> None:
        root = _touch(tmp_path, *_CORE)
        directory = root / "CellLabels"
        directory.mkdir()
        if dotfile:
            (directory / ".DS_Store").touch()
        with pytest.raises(ReaderFormatError, match="no cell labels rasters") as error:
            discover_layout(root, file_prefix=None, elements=None)
        assert any(str(directory) in note for note in error.value.__notes__)

    def test_empty_composites_remain_optional(self, tmp_path: Path) -> None:
        root = _touch(tmp_path, *_CORE)
        (root / "CellComposite").mkdir()
        _touch(root, "Run_1_tx_file.csv")
        layout = discover_layout(root, file_prefix=None, elements=None)
        assert layout.images == ()

    def test_excluded_raster_paths_are_not_opened(self, tmp_path: Path) -> None:
        root = _touch(tmp_path, *_CORE, "CellComposite", "CellLabels")
        layout = discover_layout(root, file_prefix=None, elements=_TABLE)
        assert layout.images == ()
        assert layout.labels is None

    def test_partial_labels_are_discovered_without_metadata_parsing(self, tmp_path: Path) -> None:
        root = _touch(tmp_path, *_CORE, "Run_1_tx_file.csv", "CellLabels/CellLabels_F002.tif")
        layout = discover_layout(root, file_prefix=None, elements=None)
        assert layout.labels is not None
        assert [item.fov for item in layout.labels.files] == [2]

    @pytest.mark.parametrize(
        ("directory", "suffix", "artifact"),
        [("CellLabels", "tif", "cell labels"), ("CellComposite", "png", "composite images")],
    )
    def test_raster_fov_uint64_domain(self, tmp_path: Path, directory: str, suffix: str, artifact: str) -> None:
        maximum = f"{directory}/raster_F{2**64 - 1}.{suffix}"
        root = _touch(tmp_path, *_CORE, "Run_1_tx_file.csv", maximum)
        layout = discover_layout(root, file_prefix=None, elements=None)
        files = (
            layout.images if directory == "CellComposite" else (() if layout.labels is None else layout.labels.files)
        )
        assert [item.fov for item in files] == [2**64 - 1]
        overflow = f"{directory}/raster_F{2**64}.{suffix}"
        _touch(root, overflow)
        with pytest.raises(ReaderFormatError, match="within uint64") as error:
            discover_layout(root, file_prefix=None, elements=None)
        assert any(artifact in note and str(root / overflow) in note for note in error.value.__notes__)

    @pytest.mark.parametrize("artifact", ["CellLabels", "CellComposite"])
    def test_raster_directory_wrong_kind(self, tmp_path: Path, artifact: str) -> None:
        root = _touch(tmp_path, *_CORE, artifact)
        with pytest.raises(NotADirectoryError) as error:
            discover_layout(root, file_prefix=None, elements=None)
        assert error.value.filename == str(root / artifact)

    @pytest.mark.parametrize(
        ("files", "artifact", "match"),
        [
            ((), "cell metadata", "metadata prefixes"),
            ((*_CORE, "Run_2_metadata_file.csv"), "cell metadata", "metadata prefixes"),
            ((*_CORE, "Run_1_metadata_file.csv.gz"), "cell metadata", "one plain or compressed"),
            ((*_CORE, "CellLabels/CellLabels_F002.jpg"), "cell labels", "CellLabels_F002.jpg"),
            ((*_CORE, "CellComposite/composite.jpg"), "composite images", "composite.jpg"),
            ((*_CORE, "CellComposite/CellComposite_F000.jpg"), "composite images", "positive FOV"),
            ((*_CORE, "CellComposite/A_F2.jpg", "CellComposite/B_F002.png"), "composite images", "two files for FOV 2"),
        ],
    )
    def test_rejects(self, tmp_path: Path, files: tuple[str, ...], artifact: str, match: str) -> None:
        with pytest.raises(ReaderFormatError, match=match) as error:
            discover_layout(_touch(tmp_path, *files), file_prefix=None, elements=None)
        assert any(artifact in note for note in error.value.__notes__)

    def test_explicit_prefix_without_files(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError) as caught:
            discover_layout(_touch(tmp_path, *_CORE), file_prefix="Run_2", elements=_TABLE)
        assert caught.value.filename == str(tmp_path / "Run_2_metadata_file.csv")

    @pytest.mark.parametrize("missing", [*_CORE, "Run_1_tx_file.csv"])
    def test_required_files(self, tmp_path: Path, missing: str) -> None:
        root = _touch(tmp_path, *(name for name in _CORE if name != missing))
        with pytest.raises(FileNotFoundError) as caught:
            discover_layout(root, file_prefix="Run_1", elements=None)
        assert caught.value.filename == str(root / missing)

    def test_points_use_matrix_keys_and_skip_rasters(self, tmp_path: Path) -> None:
        root = _touch(tmp_path, *_CORE, "Run_1_tx_file.csv", "CellLabels")
        layout = discover_layout(root, file_prefix=None, elements=frozenset(("transcripts",)))
        assert isinstance(layout.source, PointsSource)
        assert layout.source.features == ("A",)
        assert layout.source.transcripts.path.name == "Run_1_tx_file.csv"
        assert layout.labels is None

    def test_all_requires_counts_for_present_transcripts(self, tmp_path: Path) -> None:
        root = _touch(tmp_path, _CORE[1], "Run_1_tx_file.csv", "Other_exprMat_file.csv")
        with pytest.raises(FileNotFoundError) as caught:
            discover_layout(root, file_prefix=None, elements="all")
        assert caught.value.filename == str(root / _CORE[0])

    def test_all_discovers_only_the_selected_prefix(self, tmp_path: Path) -> None:
        root = _touch(tmp_path, *_CORE, "Other_tx_file.csv", "Other_fov_positions_file.csv")
        layout = discover_layout(root, file_prefix=None, elements="all")
        assert isinstance(layout.source, TableSource)
        assert layout.source.transcripts is None
        assert layout.fov_positions is None

    def test_explicit_composites_require_files(self, tmp_path: Path) -> None:
        root = _touch(tmp_path, _CORE[1])
        (root / "CellComposite").mkdir()
        with pytest.raises(ReaderFormatError, match="nonempty CellComposite"):
            discover_layout(root, file_prefix=None, elements=frozenset(("composite_images",)))


class TestValidateFilePrefix:
    """A caller prefix names files directly inside the export; only its form is checked."""

    @pytest.mark.parametrize("prefix", [None, "Run_1", "Lung 5", " ", "a:b", "..", "_"])
    def test_accepts(self, prefix: str | None) -> None:
        validate_file_prefix(prefix)

    @pytest.mark.parametrize("prefix", ["", "a/b", "a\\b", "a\x00b"])
    def test_rejects_values(self, prefix: str) -> None:
        with pytest.raises(ValueError, match="file_prefix must be nonempty and cannot contain path separators or NUL"):
            validate_file_prefix(prefix)

    @pytest.mark.parametrize("prefix", [3, b"Run_1", ("Run_1",)])
    def test_rejects_types(self, prefix: object) -> None:
        with pytest.raises(TypeError, match=f"file_prefix must be a string or None; found {type(prefix).__name__}"):
            validate_file_prefix(prefix)
