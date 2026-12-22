"""Instrument/VPT artifact ownership, product selection and deterministic image grids."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.merscope._layout import (
    Element,
    MerscopeLayout,
    discover_layout,
)

if TYPE_CHECKING:
    from pytest_mock import MockerFixture

_ALL: frozenset[Element] = frozenset(("mosaics", "cell_boundaries", "table", "transcripts"))
_MOSAICS: frozenset[Element] = frozenset(("mosaics",))


def _files(root: Path, *names: str) -> None:
    """Write discovery placeholders without reading storage contents."""
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


def _standard(root: Path) -> None:
    """Write the complete supported artifact vocabulary in unsorted source order."""
    _files(
        root,
        "cell_by_gene.csv",
        "cell_metadata.csv",
        "cell_boundaries.parquet",
        "detected_transcripts.csv",
        "images/micron_to_mosaic_pixel_transform.csv",
        "images/mosaic_DAPI_z2.tif",
        "images/mosaic_Cyto_z2.tif",
        "images/mosaic_DAPI_z0.tif",
        "images/mosaic_Cyto_z0.tif",
    )


class TestDiscoverLayout:
    """Resolve selected files once without inventing optional products or assignments."""

    def test_standard_sorted_grid_and_explicit_layer_order(self, tmp_path: Path) -> None:
        _standard(tmp_path)
        inferred = discover_layout(tmp_path, elements=_ALL)
        assert isinstance(inferred, MerscopeLayout)
        assert inferred.boundaries is not None
        assert inferred.boundaries.path == tmp_path / "cell_boundaries.parquet"
        assert inferred.acquisition.dataset_id == f"{tmp_path.parent.name}_{tmp_path.name}"
        assert inferred.images is not None
        assert [layer.z for layer in inferred.images.layers] == [0, 2]
        assert inferred.images.stains == ("Cyto", "DAPI")
        assert [path.name for path in inferred.images.layers[0].files] == ["mosaic_Cyto_z0.tif", "mosaic_DAPI_z0.tif"]
        assert inferred.tables is not None
        assert inferred.tables.counts == tmp_path.resolve() / "cell_by_gene.csv"
        assert inferred.tables.metadata == tmp_path.resolve() / "cell_metadata.csv"
        assert inferred.transcripts is not None
        assert inferred.transcripts.assignment == "current"
        selected = discover_layout(tmp_path, elements=_ALL, mosaic_z_layers=(2, 0), region_id="ROI", slide_id="slide")
        assert selected.images is not None
        assert [layer.z for layer in selected.images.layers] == [2, 0]
        assert selected.acquisition.dataset_id == "slide_ROI"

    def test_stains_must_cover_every_selected_layer(self, tmp_path: Path) -> None:
        _standard(tmp_path)
        (tmp_path / "images/mosaic_DAPI_z2.tif").unlink()
        with pytest.raises(ReaderFormatError, match=r"missing stain/z pairs .*'DAPI', 2"):
            discover_layout(tmp_path, elements=_MOSAICS, stains=frozenset(["DAPI"]))
        with pytest.raises(ReaderFormatError, match=r"missing stain/z pairs .*'unknown', 0"):
            discover_layout(tmp_path, elements=_MOSAICS, stains=frozenset(["unknown"]))
        layout = discover_layout(tmp_path, elements=_MOSAICS, mosaic_z_layers=(0,), stains=frozenset(["DAPI", "Cyto"]))
        assert layout.images is not None
        assert layout.images.stains == ("Cyto", "DAPI")

    def test_unselected_planes_are_neither_resolved_nor_checked_for_aliases(self, tmp_path: Path) -> None:
        _standard(tmp_path)
        directory = tmp_path / "images"
        (directory / "mosaic_DAPI_z2.tif").unlink()
        (directory / "mosaic_DAPI_z2.tif").symlink_to(tmp_path / "missing")
        (directory / "mosaic_Cyto_z02.tif").touch()
        (directory / "mosaic_Other_z2.tif").touch()
        layout = discover_layout(tmp_path, elements=_MOSAICS, mosaic_z_layers=(0,))
        assert layout.images is not None
        assert [layer.z for layer in layout.images.layers] == [0]
        assert layout.images.stains == ("Cyto", "DAPI")

    @pytest.mark.parametrize("profile", ["cellpose", "watershed"])
    @pytest.mark.parametrize("current", [False, True])
    def test_vpt_mode_selects_analysis_tables_and_explicit_assignment_population(
        self, tmp_path: Path, profile: Literal["cellpose", "watershed"], *, current: bool
    ) -> None:
        _standard(tmp_path)
        analysis = tmp_path / "vpt"
        _files(analysis, "cell_by_gene.csv", "cell_metadata.csv", f"{profile}_micron_space.parquet")
        if current:
            _files(analysis, "detected_transcripts.csv")
        layout = discover_layout(tmp_path, elements=_ALL, vpt_directory="vpt")
        assert isinstance(layout, MerscopeLayout)
        assert layout.tables is not None
        assert layout.tables.counts.parent == analysis
        boundaries, transcripts = layout.boundaries, layout.transcripts
        assert boundaries is not None
        assert boundaries.segmentation == profile
        assert boundaries.path == analysis / f"{profile}_micron_space.parquet"
        assert transcripts is not None
        assert transcripts.assignment == ("current" if current else "original")
        assert transcripts.path.parent == (analysis if current else tmp_path)
        assert transcripts.vocabulary.parent == transcripts.path.parent

    def test_relative_vpt_has_its_own_boundary(self, tmp_path: Path) -> None:
        _files(tmp_path, "cell_by_gene.csv", "vpt/cell_metadata.csv")
        counts = tmp_path / "vpt/cell_by_gene.csv"
        counts.symlink_to(tmp_path / "cell_by_gene.csv")
        elements: frozenset[Element] = frozenset({"table"})
        with pytest.raises(ReaderFormatError, match="outside the dataset root") as error:
            discover_layout(tmp_path, elements=elements, vpt_directory="vpt")
        assert any(str(counts) in note for note in error.value.__notes__)
        result = discover_layout(tmp_path, elements=elements, vpt_directory="vpt", path_policy="relaxed")
        assert result.tables is not None
        assert result.tables.counts == counts

    def test_absolute_external_vpt_override(self, tmp_path: Path) -> None:
        root, analysis = tmp_path / "region", tmp_path / "analysis"
        _standard(root)
        _files(analysis, "cell_by_gene.csv", "cell_metadata.csv", "cellpose_micron_space.parquet")
        assert isinstance(discover_layout(root, elements=_ALL, vpt_directory=analysis), MerscopeLayout)

    @pytest.mark.parametrize(
        ("artifact", "name"),
        [
            ("cell_by_gene.csv", "count matrix"),
            ("cell_metadata.csv", "cell metadata"),
            ("cell_boundaries.parquet", "cell boundaries"),
            ("detected_transcripts.csv", "transcripts"),
            ("images/mosaic_DAPI_z0.tif", "mosaic channel"),
        ],
    )
    def test_required_products_wrong_kind_name_their_artifact(self, tmp_path: Path, artifact: str, name: str) -> None:
        _standard(tmp_path)
        path = tmp_path / artifact
        path.unlink()
        path.mkdir()
        with pytest.raises(IsADirectoryError) as caught:
            discover_layout(tmp_path, elements=_ALL)
        assert caught.value.filename == str(path)
        assert any(name in note for note in caught.value.__notes__)

    @pytest.mark.parametrize(
        "artifact", ["cell_by_gene.csv", "cell_metadata.csv", "cell_boundaries.parquet", "detected_transcripts.csv"]
    )
    def test_required_products_missing(self, tmp_path: Path, artifact: str) -> None:
        _standard(tmp_path)
        (tmp_path / artifact).unlink()
        with pytest.raises(FileNotFoundError):
            discover_layout(tmp_path, elements=_ALL)

    def test_plane_shapes_need_only_the_selected_boundary_artifact(self, tmp_path: Path) -> None:
        _files(tmp_path, "analysis/cellpose2_micron_space.parquet")
        layout = discover_layout(
            tmp_path, elements=frozenset(("cell_boundary_slices",)), boundary_z_layers=(1,), vpt_directory="analysis"
        )
        assert layout.boundaries is not None
        assert layout.boundaries.path == tmp_path / "analysis/cellpose2_micron_space.parquet"
        assert layout.images is layout.tables is layout.transcripts is None

    def test_images_only_do_not_require_physical_calibration(self, tmp_path: Path) -> None:
        _files(tmp_path, "images/mosaic_DAPI_z0.tif")
        layout = discover_layout(tmp_path, elements=_MOSAICS)
        assert layout.images is not None
        assert len(layout.images.layers) == 1
        assert layout.images.transform is None
        assert layout.boundaries is None
        assert layout.transcripts is None

    def test_table_only_needs_no_images(self, tmp_path: Path) -> None:
        _files(tmp_path, "cell_by_gene.csv", "cell_metadata.csv")
        layout = discover_layout(tmp_path, elements=frozenset(("table",)))
        assert layout.tables is not None
        assert layout.boundaries is None
        assert layout.transcripts is None
        assert layout.images is None

    @pytest.mark.parametrize("bad", ["missing", "ambiguous", "wrong_kind", "missing_raw_vocabulary"])
    def test_vpt_boundary_and_fallback_failures(self, tmp_path: Path, bad: str) -> None:
        _standard(tmp_path)
        analysis = tmp_path / "vpt"
        _files(analysis, "cell_by_gene.csv", "cell_metadata.csv")
        if bad != "missing":
            _files(analysis, "cellpose_micron_space.parquet")
        if bad == "ambiguous":
            _files(analysis, "watershed_micron_space.parquet")
        elif bad == "wrong_kind":
            (analysis / "detected_transcripts.csv").mkdir()
        elif bad == "missing_raw_vocabulary":
            (tmp_path / "cell_by_gene.csv").unlink()
        expected = {"ambiguous": ReaderFormatError, "wrong_kind": IsADirectoryError}.get(bad, FileNotFoundError)
        with pytest.raises(expected) as error:
            discover_layout(tmp_path, elements=_ALL, vpt_directory="vpt")
        if bad in {"missing", "ambiguous"}:
            assert sum("merscope cell boundaries" in note for note in error.value.__notes__) == 1

    def test_image_transform_wrong_kind(self, tmp_path: Path) -> None:
        _files(tmp_path, "images/mosaic_DAPI_z0.tif")
        (tmp_path / "images" / "micron_to_mosaic_pixel_transform.csv").mkdir()
        with pytest.raises(IsADirectoryError):
            discover_layout(tmp_path, elements=_MOSAICS)

    @pytest.mark.parametrize("bad", ["empty", "incomplete", "unknown", "alias", "wrong_kind"])
    def test_invalid_mosaic_grid(self, tmp_path: Path, bad: str) -> None:
        directory = tmp_path / "images"
        directory.mkdir()
        if bad != "empty":
            _files(tmp_path, "images/mosaic_DAPI_z0.tif")
        if bad == "incomplete":
            _files(tmp_path, "images/mosaic_Cyto_z0.tif", "images/mosaic_DAPI_z1.tif")
        elif bad == "alias":
            _files(tmp_path, "images/mosaic_DAPI_z00.tif")
        elif bad == "wrong_kind":
            (directory / "mosaic_DAPI_z0.tif").unlink()
            (directory / "mosaic_DAPI_z0.tif").mkdir()
        with pytest.raises((ReaderFormatError, IsADirectoryError)):
            discover_layout(tmp_path, elements=_MOSAICS, mosaic_z_layers=(3,) if bad == "unknown" else None)

    def test_vpt_boundary_wrong_kind(self, tmp_path: Path) -> None:
        _standard(tmp_path)
        analysis = tmp_path / "vpt"
        _files(analysis, "cell_by_gene.csv", "cell_metadata.csv")
        (analysis / "watershed_micron_space.parquet").mkdir()
        with pytest.raises(IsADirectoryError):
            discover_layout(tmp_path, elements=_ALL, vpt_directory="vpt")

    def test_vpt_boundary_ambiguity_names_both_candidates(self, tmp_path: Path) -> None:
        _standard(tmp_path)
        analysis = tmp_path / "vpt"
        _files(
            analysis,
            "cell_by_gene.csv",
            "cell_metadata.csv",
            "cellpose_micron_space.parquet",
            "cellpose2_micron_space.parquet",
        )
        with pytest.raises(ReaderFormatError, match="2 candidates"):
            discover_layout(tmp_path, elements=_ALL, vpt_directory="vpt")

    def test_mosaic_listing_failure_propagates(self, tmp_path: Path, mocker: MockerFixture) -> None:
        _files(tmp_path, "images/mosaic_DAPI_z0.tif")
        mocker.patch.object(Path, "iterdir", side_effect=PermissionError("injected"))
        with pytest.raises(PermissionError, match="injected") as caught:
            discover_layout(tmp_path, elements=_MOSAICS)
        assert any("mosaic image grid" in note and str(tmp_path / "images") in note for note in caught.value.__notes__)

    @pytest.mark.parametrize("escape", ["relative_vpt", "artifact"])
    def test_containment(self, tmp_path: Path, escape: str) -> None:
        root = tmp_path / "region"
        _standard(root)
        outside = tmp_path / "outside"
        outside.mkdir()
        if escape == "relative_vpt":
            with pytest.raises(ReaderFormatError, match="root"):
                discover_layout(root, elements=_ALL, vpt_directory="../outside")
        else:
            _files(outside, "cell_by_gene.csv")
            (root / "cell_by_gene.csv").unlink()
            (root / "cell_by_gene.csv").symlink_to(outside / "cell_by_gene.csv")
            with pytest.raises(ReaderFormatError, match="root"):
                discover_layout(root, elements=_ALL)


def test_filesystem_root_omits_unavailable_identity(tmp_path: Path) -> None:
    _files(tmp_path, "cell_by_gene.csv", "cell_metadata.csv")
    layout = discover_layout(Path(tmp_path.anchor), elements=frozenset(("table",)), vpt_directory=tmp_path)
    assert layout.metadata() == {"analysis": "vpt"}


def test_relaxed_vpt_link_keeps_logical_segmentation(tmp_path: Path) -> None:
    path = tmp_path / "region" / "vpt"
    path.mkdir(parents=True)
    target = tmp_path / "external-file"
    target.touch()
    (path / "watershed_micron_space.parquet").symlink_to(target)
    layout = discover_layout(
        path.parent, elements=frozenset(("cell_boundaries",)), vpt_directory="vpt", path_policy="relaxed"
    )
    assert layout.metadata()["segmentation"] == "watershed"


def test_stain_filter_does_not_remove_planes_with_only_other_stains(tmp_path: Path) -> None:
    _files(tmp_path, "images/mosaic_RNA_z0_probe_z010.tif", "images/mosaic_DAPI_z2.tif")
    with pytest.raises(ReaderFormatError, match=r"missing stain/z pairs .*'RNA_z0_probe', 2"):
        discover_layout(tmp_path, elements=_MOSAICS, stains=frozenset({"RNA_z0_probe"}))
