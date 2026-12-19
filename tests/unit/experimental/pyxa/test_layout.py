"""Versioned artifact selection, root discovery and symlink policy."""

from __future__ import annotations

import errno
from typing import TYPE_CHECKING

import pytest

from spatialdata_io.experimental.pyxa._layout import Element, FullCounts, ImageOnly, RnaRegion, discover_layout
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import DatasetRoot
from tests.integration.experimental.pyxa._fixtures import write_export

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def _rna(root: Path, *elements: Element, analysis: bool = False) -> RnaRegion:
    layout = discover_layout(
        root,
        elements=frozenset(elements or ("cells",)),
        analysis=analysis,
        mosaic_source=None,
        image_level=None,
        label_level=None,
        path_policy="strict",
    )
    assert isinstance(layout, RnaRegion)
    return layout


def _image(root: Path, override: str | Path | None = None, *, relaxed: bool = False) -> ImageOnly:
    layout = discover_layout(
        root,
        elements=frozenset({"mosaic_image"}),
        analysis=False,
        mosaic_source=override,
        image_level=None,
        label_level=None,
        path_policy="relaxed" if relaxed else "strict",
    )
    assert isinstance(layout, ImageOnly)
    return layout


class TestDiscoverLayout:
    def test_ignores_disabled_versions_and_rejects_selected_competitors(self, tmp_path: Path) -> None:
        root = write_export(tmp_path, complete=False)
        (root / "cell_assigned_gene_v2.csv").touch()
        layout = _rna(root)
        assert isinstance(layout.expression, FullCounts)
        assert layout.expression.transcripts is None
        assert layout.format_version == "v1"
        with pytest.raises(ReaderFormatError, match=r"mixed versions.*cell_assigned_gene"):
            _rna(root, "transcripts")
        (root / "cell_by_gene_v2.csv").touch()
        with pytest.raises(ReaderFormatError, match=r"competing artifacts.*cell_by_gene_v1\.csv.*cell_by_gene_v2\.csv"):
            _rna(root)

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
        layout = _rna(root)
        assert isinstance(layout.expression, FullCounts)
        assert layout.expression.counts.path.name == "cell_by_gene_v1.csv"
        assert layout.metadata.path.name == "cell_metadata_v1.csv"
        with pytest.raises(FileNotFoundError) as error:
            _rna(root, analysis=True)
        assert error.value.filename == str(root / "pyxa_studio_v1.csv")

    def test_bootstrap_discovery_does_not_treat_a_flat_backup_as_a_competing_root(self, tmp_path: Path) -> None:
        write_export(tmp_path / "ag_output", complete=False)
        (tmp_path / "cell_metadata_v1_saved.csv").touch()
        layout = _rna(tmp_path)
        assert layout.metadata.path.parent == tmp_path / "ag_output"
        assert layout.format_version == "v1"
        (tmp_path / "cell_by_gene_v3.csv").touch()
        with pytest.raises(ReaderFormatError, match="flat tables alongside ag_output"):
            _rna(tmp_path)

    def test_consistent_new_suffix_binds_the_schema_and_records_the_version(self, tmp_path: Path) -> None:
        root = write_export(tmp_path, complete=False)
        for role in ("cell_by_gene", "cell_metadata"):
            path = root / f"{role}_v1.csv"
            path.rename(root / f"{role}_v12.csv")
        layout = _rna(root)
        assert layout.format_version == "v12"
        assert isinstance(layout.expression, FullCounts)
        (root / "cell_metadata_v12.csv").write_text("cell_id,other\n", encoding="utf-8")
        with pytest.raises(ReaderFormatError, match="missing columns") as error:
            _rna(root)
        assert any("v12" in note for note in error.value.__notes__)

    def test_does_not_alias_two_different_numeric_filename_spellings(self, tmp_path: Path) -> None:
        root = write_export(tmp_path, complete=False)
        (root / "cell_by_gene_v01.csv").touch()
        with pytest.raises(ReaderFormatError, match=r"competing artifacts.*cell_by_gene_v01\.csv"):
            _rna(root)

    def test_does_not_combine_primary_tables_with_different_versions(self, tmp_path: Path) -> None:
        root = write_export(tmp_path, complete=False)
        (root / "cell_metadata_v1.csv").rename(root / "cell_metadata_v2.csv")
        with pytest.raises(ReaderFormatError, match=r"mixed versions.*cell_by_gene.*cell_metadata"):
            _rna(root)

    def test_only_selected_segmentation_contributes_a_revision(self, tmp_path: Path) -> None:
        root = write_export(tmp_path, complete=False)
        (root / "segmentation_geometries_v9.parquet").touch()
        assert _rna(root).geometry is None
        with pytest.raises(ReaderFormatError, match=r"mixed versions.*segmentation_geometries_v9\.parquet"):
            _rna(root, "cell_labels")

    def test_competing_layouts_and_wrong_artifact_kind(self, tmp_path: Path) -> None:
        write_export(tmp_path, complete=False)
        subdir = tmp_path / "ag_output"
        subdir.mkdir()
        assert _rna(tmp_path).metadata.path.parent == tmp_path
        marker = subdir / "cell_metadata_v1.csv"
        marker.touch()
        with pytest.raises(ReaderFormatError, match="flat tables alongside ag_output"):
            _rna(tmp_path)
        marker.unlink()
        subdir.rmdir()
        counts = tmp_path / "cell_by_gene_v1.csv"
        counts.unlink()
        counts.mkdir()
        with pytest.raises(IsADirectoryError) as caught:
            _rna(tmp_path)
        assert caught.value.filename == str(counts)
        assert any("v1" in note for note in caught.value.__notes__)

    def test_missing_rna_root(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="cell_metadata_v<digits>") as error:
            _rna(tmp_path)
        assert error.value.filename == str(tmp_path)
        assert error.value.errno == errno.ENOENT
        assert any("region layout" in note for note in error.value.__notes__)

    def test_split_selected_roles(self, tmp_path: Path) -> None:
        root = write_export(tmp_path)
        nested = root / "ag_output"
        nested.mkdir()
        (root / "cell_assigned_gene_v1.csv").rename(nested / "cell_assigned_gene_v1.csv")
        assert _rna(root).format_version == "v1"
        with pytest.raises(ReaderFormatError, match="flat tables"):
            _rna(root, "transcripts")

    def test_mosaic_selection_and_overrides(self, tmp_path: Path, link_outside_root: Callable[[Path], Path]) -> None:
        root = write_export(tmp_path / "export")
        directory = root / "mosaic_3d.ome.zarr"
        archive = root / "mosaic_3d.ome.zarr.zip"
        directory.mkdir()
        with pytest.raises(ReaderFormatError, match="explicit mosaic_source"):
            _rna(root, "cell_labels")
        with pytest.raises(ReaderFormatError, match="explicit mosaic_source"):
            _image(root)
        selected = _image(root, directory.name).mosaic
        assert isinstance(selected.store, DatasetRoot)
        assert selected.path == directory
        sibling = root / "zarr.json"
        sibling.touch()
        (directory / "zarr.json").symlink_to(sibling)
        with pytest.raises(ReaderFormatError, match="outside"):
            selected.store.file("zarr.json")
        target = link_outside_root(archive)
        with pytest.raises(ReaderFormatError, match="outside"):
            _image(root, archive.name)
        assert _image(root, archive.name, relaxed=True).mosaic.path.resolve() == target
        assert _image(root, target).mosaic.path.resolve() == target
        assert _image(root, archive).mosaic.path.resolve() == target

    def test_image_only_competes_across_locations(self, tmp_path: Path) -> None:
        root = write_export(tmp_path)
        nested = root / "Region" / "mosaic" / "mosaic_3d.ome.zarr"
        nested.mkdir(parents=True)
        with pytest.raises(ReaderFormatError, match="competing mosaics"):
            _image(root)
        layout = _rna(root, "cell_labels")
        assert layout.mosaic is not None
        assert layout.mosaic.path == root / "mosaic_3d.ome.zarr.zip"
        assert layout.mosaic.image_level is None
        assert layout.mosaic.label_level == 0
        assert layout.geometry is not None
        assert layout.geometry.path == root / "segmentation_geometries_v1.parquet"

    def test_external_instrument_parent_uses_logical_names(self, tmp_path: Path) -> None:
        source = write_export(tmp_path / "blobs", split=True)
        root = tmp_path / "region"
        root.mkdir()
        (root / "Region").symlink_to(source / "Region", target_is_directory=True)
        with pytest.raises(ReaderFormatError, match="outside"):
            _image(root)
        assert _image(root, relaxed=True).mosaic.path == (source / "Region/mosaic/mosaic_3d.ome.zarr").resolve()

    def test_instrument_rna_pins_mosaic_even_with_a_flat_store(self, tmp_path: Path) -> None:
        root = write_export(tmp_path, split=True)
        (root / "mosaic_3d.ome.zarr").mkdir()
        nested = root / "Region/mosaic/mosaic_3d.ome.zarr"
        selected = _rna(root, "cells", "mosaic_image")
        assert selected.mosaic is not None
        assert selected.mosaic.path == nested
        assert selected.mosaic.image_level == 0
        assert selected.mosaic.label_level is None
        nested.rename(nested.with_name("unselected"))
        with pytest.raises(FileNotFoundError) as caught:
            _rna(root, "cells", "mosaic_image")
        assert caught.value.filename == str(nested)

    def test_image_selection_skips_broken_rna_layout(self, tmp_path: Path) -> None:
        (tmp_path / "ag_output").write_bytes(b"not a directory")
        mosaic = tmp_path / "mosaic_3d.ome.zarr"
        mosaic.mkdir()
        assert _image(tmp_path).mosaic.path == mosaic
