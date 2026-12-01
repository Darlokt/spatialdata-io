"""Selected v1 artifacts, root discovery and symlink policy."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from spatialdata_io.experimental.pyxa._layout import discover_layout
from spatialdata_io.readers._utils.errors import ReaderFormatError
from tests.integration.experimental.pyxa._fixtures import write_export

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


class TestDiscoverLayout:
    def test_ignores_disabled_versions_and_rejects_selected_competitors(self, tmp_path: Path) -> None:
        root = write_export(tmp_path, complete=False)
        (root / "cell_assigned_gene_v2.csv").touch()
        assert discover_layout(root).transcripts is None
        with pytest.raises(ReaderFormatError, match="other versions"):
            discover_layout(root, include_transcripts=True)
        (root / "cell_by_gene_v2.csv").touch()
        with pytest.raises(ReaderFormatError, match="cell_by_gene_v2"):
            discover_layout(root)

    def test_competing_layouts_and_wrong_artifact_kind(self, tmp_path: Path) -> None:
        write_export(tmp_path, complete=False)
        subdir = tmp_path / "ag_output"
        subdir.mkdir()
        assert discover_layout(tmp_path).metadata.path.parent == tmp_path
        marker = subdir / "cell_metadata_v1.csv"
        marker.touch()
        with pytest.raises(ReaderFormatError, match="flat tables alongside ag_output"):
            discover_layout(tmp_path)
        marker.unlink()
        subdir.rmdir()
        counts = tmp_path / "cell_by_gene_v1.csv"
        counts.unlink()
        counts.mkdir()
        with pytest.raises(IsADirectoryError):
            discover_layout(tmp_path)

    def test_mosaic_selection_and_overrides(self, tmp_path: Path, link_outside_root: Callable[[Path], Path]) -> None:
        root = write_export(tmp_path / "export", complete=False)
        directory = root / "mosaic_3d.ome.zarr"
        zip_path = root / "mosaic_3d.ome.zarr.zip"
        directory.mkdir()
        zip_path.touch()
        with pytest.raises(ReaderFormatError, match="explicit mosaic_path"):
            discover_layout(root, image_level=0)
        selected = discover_layout(root, image_level=1, mosaic_path=directory.name).mosaic
        assert selected is not None
        assert selected.path == directory
        assert selected.storage == "directory"
        assert selected.image_level == 1
        assert selected.label_level is None
        archive_directory = root / "directory.zip"
        archive_directory.mkdir()
        as_directory = discover_layout(root, image_level=0, mosaic_path=archive_directory).mosaic
        assert as_directory is not None
        assert as_directory.storage == "directory"
        zip_path.unlink()
        selected = discover_layout(root, image_level=0).mosaic
        assert selected is not None
        assert selected.path == directory
        zip_path.write_bytes(b"archive")
        target = link_outside_root(zip_path)
        with pytest.raises(ReaderFormatError, match="outside"):
            discover_layout(root, image_level=0, mosaic_path=zip_path.name)
        selected = discover_layout(root, image_level=0, mosaic_path=zip_path.name, path_policy="relaxed").mosaic
        assert selected is not None
        assert selected.path.resolve() == target
        extensionless = discover_layout(root, image_level=0, mosaic_path=target).mosaic
        assert extensionless is not None
        assert extensionless.storage == "zip"
        assert selected.storage == "zip"
        selected = discover_layout(root, image_level=0, mosaic_path=zip_path).mosaic
        assert selected is not None
        assert selected.path.resolve() == target

    def test_no_root_search_on_invalid_combinations(self, tmp_path: Path) -> None:
        for level in (-1, True):
            with pytest.raises((TypeError, ValueError), match="image_level"):
                discover_layout(tmp_path / "missing", image_level=level)
            with pytest.raises((TypeError, ValueError), match="label_level"):
                discover_layout(tmp_path / "missing", label_level=level)
        with pytest.raises(ValueError, match="requires image_level or label_level"):
            discover_layout(tmp_path, mosaic_path="mosaic.zip")

    def test_missing_selected_artifact(self, tmp_path: Path) -> None:
        write_export(tmp_path, complete=False)
        with pytest.raises(FileNotFoundError) as raised:
            discover_layout(tmp_path, include_studio=True)
        assert raised.value.filename == str(tmp_path / "pyxa_studio_v1.csv")

    @pytest.mark.parametrize("image_level", [None, 1, 2])
    def test_label_grid_requires_geometry_and_accepts_a_mosaic_override(
        self, tmp_path: Path, image_level: int | None
    ) -> None:
        root = write_export(tmp_path, complete=False)
        mosaic = root / "external.ome.zarr"
        mosaic.mkdir()
        geometry = root / "segmentation_geometries_v1.parquet"
        assert discover_layout(root).geometry is None
        with pytest.raises(FileNotFoundError) as raised:
            discover_layout(root, label_level=2, mosaic_path=mosaic)
        assert raised.value.filename == str(geometry)
        geometry.touch()

        layout = discover_layout(root, image_level=image_level, label_level=2, mosaic_path=mosaic.name)

        assert layout.geometry == geometry
        assert layout.mosaic is not None
        assert layout.mosaic.path == mosaic
        assert layout.mosaic.image_level == image_level
        assert layout.mosaic.label_level == 2
        assert discover_layout(root, boundaries="both", label_level=2, mosaic_path=mosaic).geometry == geometry
