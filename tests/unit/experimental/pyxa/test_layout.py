"""Versioned artifact selection, root discovery and symlink policy."""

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
        layout = discover_layout(root)
        assert layout.transcripts is None
        assert layout.format_version == "v1"
        with pytest.raises(ReaderFormatError, match=r"mixed versions.*cell_assigned_gene_v2\.csv"):
            discover_layout(root, include_transcripts=True)
        (root / "cell_by_gene_v2.csv").touch()
        with pytest.raises(ReaderFormatError, match=r"competing artifacts.*cell_by_gene_v1\.csv.*cell_by_gene_v2\.csv"):
            discover_layout(root)

    def test_artifact_names_must_match_the_entire_role_version_and_extension(self, tmp_path: Path) -> None:
        root = write_export(tmp_path, complete=False)
        for name in (
            "cell_by_gene_v1_backup.csv",
            "cell_by_gene_v1.csv.bak",
            "cell_by_gene_v1.parquet",
            "cell_metadata_vnext.csv",
            "cell_metadata_v\uff11.csv",
            "pyxa_studio_v1_extra.csv",
        ):
            (root / name).write_bytes(b"not CSV")
        layout = discover_layout(root)
        assert layout.counts.path.name == "cell_by_gene_v1.csv"
        assert layout.metadata.path.name == "cell_metadata_v1.csv"
        with pytest.raises(FileNotFoundError) as error:
            discover_layout(root, include_studio=True)
        assert error.value.filename == str(root / "pyxa_studio_v1.csv")

    def test_bootstrap_discovery_does_not_treat_a_flat_backup_as_a_competing_root(self, tmp_path: Path) -> None:
        write_export(tmp_path / "ag_output", complete=False)
        (tmp_path / "cell_metadata_v1_saved.csv").touch()
        layout = discover_layout(tmp_path)
        assert layout.metadata.path.parent == tmp_path / "ag_output"
        assert layout.format_version == "v1"
        (tmp_path / "cell_by_gene_v3.csv").touch()
        with pytest.raises(ReaderFormatError, match="flat tables alongside ag_output"):
            discover_layout(tmp_path)

    def test_consistent_new_suffix_binds_the_schema_and_records_the_version(self, tmp_path: Path) -> None:
        root = write_export(tmp_path, complete=False)
        for role in ("cell_by_gene", "cell_metadata"):
            path = root / f"{role}_v1.csv"
            path.rename(root / f"{role}_v12.csv")
        layout = discover_layout(root)
        assert layout.format_version == "v12"
        assert layout.counts.context.detected_version == "v12"
        (root / "cell_metadata_v12.csv").write_text("cell_id,other\n", encoding="utf-8")
        with pytest.raises(ReaderFormatError, match="missing columns") as error:
            discover_layout(root)
        assert error.value.context.detected_version == "v12"

    def test_does_not_alias_two_different_numeric_filename_spellings(self, tmp_path: Path) -> None:
        root = write_export(tmp_path, complete=False)
        (root / "cell_by_gene_v01.csv").touch()
        with pytest.raises(ReaderFormatError, match=r"competing artifacts.*cell_by_gene_v01\.csv"):
            discover_layout(root)

    def test_does_not_combine_primary_tables_with_different_versions(self, tmp_path: Path) -> None:
        root = write_export(tmp_path, complete=False)
        (root / "cell_metadata_v1.csv").rename(root / "cell_metadata_v2.csv")
        with pytest.raises(ReaderFormatError, match=r"mixed versions.*cell_by_gene_v1\.csv.*cell_metadata_v2\.csv"):
            discover_layout(root)

    def test_label_grid_requires_compatible_geometry_before_resolving_mosaic(self, tmp_path: Path) -> None:
        root = write_export(tmp_path, complete=False)
        (root / "segmentation_geometries_v9.parquet").touch()
        assert discover_layout(root).geometry is None
        with pytest.raises(ReaderFormatError, match=r"mixed versions.*segmentation_geometries_v9\.parquet"):
            discover_layout(root, label_level=0)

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

    def test_missing_required_artifact_has_an_expected_path_before_version_detection(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError) as error:
            discover_layout(tmp_path)
        assert error.value.filename == str(tmp_path)
        assert "cell_by_gene_v<digits>.csv" in str(error.value)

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

    def test_label_only_cannot_choose_between_two_mosaic_grids(self, tmp_path: Path) -> None:
        root = write_export(tmp_path, complete=True)
        directory = root / "mosaic_3d.ome.zarr"
        if not directory.exists():
            directory.mkdir()
        zip_path = root / "mosaic_3d.ome.zarr.zip"
        zip_path.touch()
        with pytest.raises(ReaderFormatError, match="explicit mosaic_path"):
            discover_layout(root, label_level=1)
        layout = discover_layout(root, label_level=1, mosaic_path=zip_path.name)
        assert layout.mosaic is not None
        assert layout.mosaic.storage == "zip"
        assert layout.mosaic.image_level is None
        assert layout.mosaic.label_level == 1
