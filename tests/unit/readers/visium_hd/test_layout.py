"""Requested-product discovery and artifact ambiguity."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Literal

import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.visium_hd._layout import (
    Cells,
    CountedNuclei,
    DepositedBins,
    NucleusTable,
    Selection,
    VisiumHDLayout,
    discover_layout,
)
from tests.integration.readers.visium_hd._fixtures import write_bundle

_DEFAULT = Selection()
_IMAGES = Selection(elements=frozenset({"hires_image", "lowres_image", "cytassist_image"}))


class TestDiscoverLayout:
    """Verify discover layout contracts."""

    @pytest.mark.parametrize(
        ("version", "prefix", "name"), [("3.0.0", "", "hd_feature_slice.h5"), ("4.1.0", "dataset_", "feature_slice.h5")]
    )
    def test_layouts(
        self, tmp_path: Path, version: str, prefix: str, name: Literal["feature_slice.h5", "hd_feature_slice.h5"]
    ) -> None:
        write_bundle(
            tmp_path, version=version, prefix=prefix, feature_slice_name=name, segmented=version.startswith("4")
        )
        layout = discover_layout(tmp_path, _DEFAULT)
        assert isinstance(layout, VisiumHDLayout)
        assert layout.native is not None
        assert [item.size_um for item in layout.coarse] == [8, 16]
        assert layout.feature_slice is not None
        assert layout.feature_slice.name == prefix + name
        assert (layout.segmentation is not None) == version.startswith("4")
        assert layout.images is None

    @pytest.mark.parametrize("kind", ["flat", "wrapped", "two-wrappers"])
    def test_competing_bin_roots(self, tmp_path: Path, kind: str) -> None:
        write_bundle(tmp_path, sizes=(2,), segmented=False)
        if kind == "flat":
            (tmp_path / "square_008um").mkdir()
        else:
            (tmp_path / "a_binned_outputs/binned_outputs/square_002um").mkdir(parents=True)
            if kind == "two-wrappers":
                (tmp_path / "b_binned_outputs").mkdir()
                (tmp_path / "binned_outputs").rename(tmp_path / "b_binned_outputs/binned_outputs")
        with pytest.raises(ReaderFormatError, match="candidates"):
            discover_layout(tmp_path, _DEFAULT)

    @pytest.mark.parametrize("conflict", ["anonymous", "mismatch", "two-images", "mapping", "bins"])
    def test_download_conflicts(self, tmp_path: Path, conflict: str) -> None:
        prefix = "" if conflict == "anonymous" else "slide_"
        write_bundle(tmp_path, sizes=(2,), prefix=prefix)
        images = tmp_path / ("other_spatial" if conflict == "mismatch" else "slide_spatial") / "spatial"
        images.mkdir(parents=True)
        (images / "tissue_hires_image.png").touch()
        if conflict == "two-images":
            (tmp_path / "spatial").mkdir()
            (tmp_path / "spatial/tissue_lowres_image.png").touch()
        elif conflict == "mapping":
            (tmp_path / "segmented_outputs/barcode_mappings.parquet").rename(
                tmp_path / "other_barcode_mappings.parquet"
            )
        elif conflict == "bins":
            (tmp_path / "other_binned_outputs").mkdir()
            (tmp_path / "binned_outputs").rename(tmp_path / "other_binned_outputs/binned_outputs")
        with pytest.raises(ReaderFormatError, match=r"candidates|prefix"):
            discover_layout(tmp_path, Selection(elements="all"))
        if conflict != "bins":
            discover_layout(tmp_path, Selection(elements=frozenset({"bins"})))

    def test_empty_download_wrappers_do_not_shadow_selected_sources(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, images=True)
        (tmp_path / "other_spatial").mkdir()
        (tmp_path / "other_binned_outputs").mkdir()
        layout = discover_layout(tmp_path, _IMAGES)
        assert isinstance(layout, VisiumHDLayout)
        assert layout.images is not None
        assert layout.images.hires == tmp_path / "binned_outputs/square_002um/spatial/tissue_hires_image.png"

    def test_staged_logical_prefix_and_selected_image(self, tmp_path: Path) -> None:
        root = tmp_path / "staged"
        write_bundle(root, sizes=(2,), feature_slice_name="hd_feature_slice.h5", segmented=False)
        target = (root / "hd_feature_slice.h5").rename(root / "hash")
        (root / "a_hd_feature_slice.h5").symlink_to(target)
        external = tmp_path / "other_spatial"
        (external / "spatial").mkdir(parents=True)
        (external / "spatial/tissue_hires_image.png").touch()
        (root / "a_spatial").symlink_to(external, target_is_directory=True)
        (root / "spatial").mkdir()
        (root / "spatial/tissue_lowres_image.png").touch()
        selection = Selection(elements=frozenset({"hires_image"}))
        with pytest.raises(ReaderFormatError, match="outside"):
            discover_layout(root, selection)
        layout = discover_layout(root, selection, path_policy="relaxed")
        assert isinstance(layout, VisiumHDLayout)
        assert layout.images is not None
        assert layout.images.hires == root / "a_spatial/spatial/tissue_hires_image.png"
        (root / "a_spatial").unlink()
        external.rename(root / "a_spatial")
        discover_layout(root, selection)

    @pytest.mark.parametrize("policy", ["strict", "relaxed"])
    def test_wrapped_directory_names_precede_link_targets(
        self, tmp_path: Path, policy: Literal["strict", "relaxed"]
    ) -> None:
        write_bundle(tmp_path, sizes=(2,), prefix="slide_", segmented=False)
        bins = tmp_path / "cache1"
        bins.mkdir()
        (tmp_path / "binned_outputs").rename(bins / "binned_outputs")
        (tmp_path / "slide_binned_outputs").symlink_to(bins, target_is_directory=True)
        images = tmp_path / "cache2"
        (images / "spatial").mkdir(parents=True)
        (images / "spatial/tissue_hires_image.png").touch()
        (tmp_path / "slide_spatial").symlink_to(images, target_is_directory=True)
        selection = Selection(elements=frozenset({"hires_image"}))
        layout = discover_layout(tmp_path, selection, path_policy=policy)
        assert isinstance(layout, VisiumHDLayout)
        assert layout.images is not None
        assert layout.images.hires == images / "spatial/tissue_hires_image.png"
        (tmp_path / "slide_spatial").rename(tmp_path / "other_spatial")
        with pytest.raises(ReaderFormatError, match="prefix"):
            discover_layout(tmp_path, selection, path_policy=policy)

    def test_wrapped_preview_requires_native_grid(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, sizes=(8,), prefix="slide_", segmented=False)
        images = tmp_path / "slide_spatial/spatial"
        images.mkdir(parents=True)
        (images / "tissue_hires_image.png").touch()
        with pytest.raises(ReaderFormatError, match="native 2"):
            discover_layout(tmp_path, Selection(elements="all"))
        discover_layout(tmp_path, Selection(elements=frozenset({"bins"})))

    def test_selected_raw_and_nested_mappings(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, sizes=(2, 6), prefix="abc_")
        layout = discover_layout(
            tmp_path,
            replace(
                _DEFAULT,
                bin_sizes=(6,),
                bin_counts="raw",
                cell_counts="raw",
                elements=frozenset({"bins", "cell_table", "nucleus_table"}),
            ),
        )
        assert isinstance(layout, VisiumHDLayout)
        assert layout.coarse[0].matrix.path.name == "raw_feature_bc_matrix.h5"
        assert isinstance(layout.segmentation, Cells)
        assert layout.segmentation.counts.name == "raw_feature_cell_matrix.h5"
        nuclei = layout.segmentation.nuclei
        assert isinstance(nuclei, CountedNuclei)
        assert nuclei.mappings.parent.name == "segmented_outputs"
        assert nuclei.raw.name == "raw_feature_bc_matrix.h5"

    def test_probe_request_requires_the_probe_artifact(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, sizes=(2, 8), segmented=False)
        selection = replace(_DEFAULT, bin_sizes=(2,), bin_counts="raw_probe")
        with pytest.raises(FileNotFoundError) as caught:
            discover_layout(tmp_path, selection)
        assert caught.value.filename == str(tmp_path / "binned_outputs/square_002um/raw_probe_bc_matrix.h5")

    def test_explicit_points_skip_unselected_calibration_and_companions(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, sizes=(8,), segmented=False)
        (tmp_path / "binned_outputs/square_002um").touch()
        (tmp_path / "other_feature_slice.h5").touch()
        (tmp_path / "segmented_outputs").touch()
        (tmp_path / "spatial").touch()

        selection = Selection(elements=frozenset({"bins"}), bin_sizes=(8,), bin_geometry="source_points")
        layout = discover_layout(tmp_path, selection)
        assert isinstance(layout, DepositedBins)
        assert [grid.size_um for grid in layout.bins] == [8]

    def test_all_points_detect_images_on_unselected_native_grid(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, sizes=(2, 8), segmented=False, images=True)
        selection = Selection(elements="all", bin_sizes=(8,), bin_geometry="source_points")
        with pytest.raises(ReaderFormatError, match="images or segmentation with a bins-only layout"):
            discover_layout(tmp_path, selection)

    def test_all_requires_a_product_beyond_calibration(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, sizes=(2,), segmented=False)
        (tmp_path / "binned_outputs/square_002um/filtered_feature_bc_matrix.h5").unlink()
        with pytest.raises(ReaderFormatError, match="no available elements"):
            discover_layout(tmp_path, Selection(elements="all"))

    def test_root_mappings(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        nested = tmp_path / "segmented_outputs/barcode_mappings.parquet"
        nested.rename(tmp_path / "abc_barcode_mappings.parquet")
        layout = discover_layout(tmp_path, Selection(elements=frozenset({"nucleus_table"})))
        assert isinstance(layout, VisiumHDLayout)
        assert isinstance(layout.segmentation, NucleusTable)
        assert layout.segmentation.nuclei.mappings.name == "abc_barcode_mappings.parquet"

    @pytest.mark.parametrize(
        "root_images", [None, (), ("hires",), ("lowres", "cytassist"), ("hires", "lowres", "cytassist")]
    )
    def test_per_artifact_image_precedence(self, tmp_path: Path, root_images: tuple[str, ...] | None) -> None:
        write_bundle(tmp_path, images=True)
        names = {
            "hires": "tissue_hires_image.png",
            "lowres": "tissue_lowres_image.png",
            "cytassist": "cytassist_image.tiff",
        }
        spatial = tmp_path / "spatial"
        if root_images is not None:
            spatial.mkdir()
            for key in root_images:
                (spatial / names[key]).touch()
        layout = discover_layout(tmp_path, _IMAGES)
        assert isinstance(layout, VisiumHDLayout)
        assert layout.images is not None
        for key, name in names.items():
            directory = (
                spatial
                if root_images is not None and key in root_images
                else tmp_path / "binned_outputs/square_002um/spatial"
            )
            assert getattr(layout.images, key) == directory / name

    @pytest.mark.parametrize("name", ["tissue_hires_image.png", "tissue_lowres_image.png", "cytassist_image.tiff"])
    @pytest.mark.parametrize("kind", ["directory", "dangling"])
    def test_invalid_root_image_prevents_fallback(self, tmp_path: Path, name: str, kind: str) -> None:
        write_bundle(tmp_path, images=True)
        spatial = tmp_path / "spatial"
        spatial.mkdir()
        invalid = spatial / name
        if kind == "directory":
            invalid.mkdir()
        else:
            invalid.symlink_to(spatial / "missing")
        expected = IsADirectoryError if kind == "directory" else FileNotFoundError
        with pytest.raises(expected) as error:
            discover_layout(tmp_path, _IMAGES)
        assert error.value.filename == str(invalid)

    def test_cytassist_only_skips_unrequested_images(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, images=True)
        spatial = tmp_path / "spatial"
        spatial.mkdir()
        (spatial / "tissue_hires_image.png").mkdir()
        layout = discover_layout(tmp_path, Selection(elements=frozenset({"cytassist_image"})))
        assert isinstance(layout, VisiumHDLayout)
        assert layout.images is not None
        assert layout.images.hires is None
        assert layout.images.lowres is None
        assert layout.images.fullres is None
        assert layout.images.cytassist == tmp_path / "binned_outputs/square_002um/spatial/cytassist_image.tiff"

    @pytest.mark.parametrize("kind", ["file", "dangling"])
    def test_invalid_root_image_directory(self, tmp_path: Path, kind: str) -> None:
        write_bundle(tmp_path, images=True)
        spatial = tmp_path / "spatial"
        if kind == "file":
            spatial.touch()
        else:
            spatial.symlink_to(tmp_path / "missing")
        expected = NotADirectoryError if kind == "file" else FileNotFoundError
        with pytest.raises(expected) as error:
            discover_layout(tmp_path, _DEFAULT)
        assert error.value.filename == str(spatial)
        assert any("visium_hd image directory" in note for note in error.value.__notes__)

    def test_missing_requested_cytassist(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        (tmp_path / "spatial").mkdir()
        with pytest.raises(FileNotFoundError) as caught:
            discover_layout(tmp_path, Selection(elements=frozenset({"cytassist_image"})))
        assert caught.value.filename == str(tmp_path / "binned_outputs/square_002um/spatial/cytassist_image.tiff")

    def test_no_selected_counts_uses_feature_slice(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, images=True)
        for matrix in tmp_path.glob("binned_outputs/*/*feature_bc_matrix.h5"):
            matrix.unlink()
        layout = discover_layout(tmp_path, Selection(elements=frozenset({"nucleus_boundaries"})))
        assert isinstance(layout, VisiumHDLayout)
        assert not layout.coarse
        assert layout.native is None
        assert layout.segmentation is not None
        assert layout.feature_slice == tmp_path / "feature_slice.h5"

    def test_no_counts_requires_feature_even_with_unselected_matrix(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        (tmp_path / "feature_slice.h5").unlink()
        with pytest.raises(FileNotFoundError) as caught:
            discover_layout(
                tmp_path,
                Selection(elements=frozenset({"nucleus_boundaries"})),
            )
        assert caught.value.filename == str(tmp_path / "feature_slice.h5")

    def test_selected_cell_counts_need_no_feature_or_bin_counts(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        (tmp_path / "feature_slice.h5").unlink()
        for matrix in tmp_path.glob("binned_outputs/*/*feature_bc_matrix.h5"):
            matrix.unlink()
        layout = discover_layout(tmp_path, Selection(elements=frozenset({"cell_table"})))
        assert isinstance(layout, VisiumHDLayout)
        assert layout.feature_slice is None
        assert isinstance(layout.segmentation, Cells)

    @pytest.mark.parametrize(
        "mode",
        [
            "sizes",
            "feature",
            "duplicate-bin",
            "odd-bin",
            "mapping",
            "missing-mapping",
            "missing-base",
            "missing-segment",
            "missing-binned",
        ],
    )
    def test_errors(self, tmp_path: Path, mode: str) -> None:
        write_bundle(tmp_path)
        if mode == "sizes":
            pass
        elif mode == "feature":
            (tmp_path / "other_feature_slice.h5").touch()
        elif mode == "duplicate-bin":
            (tmp_path / "binned_outputs/square_0002um").mkdir()
        elif mode == "odd-bin":
            (tmp_path / "binned_outputs/square_003um").mkdir()
        elif mode == "mapping":
            (tmp_path / "barcode_mappings.parquet").touch()
        elif mode == "missing-mapping":
            (tmp_path / "segmented_outputs/barcode_mappings.parquet").unlink()
        elif mode == "missing-base":
            (tmp_path / "binned_outputs/square_002um").rename(tmp_path / "base")
        elif mode == "missing-binned":
            (tmp_path / "binned_outputs").rename(tmp_path / "unused")
        elif mode == "missing-segment":
            (tmp_path / "segmented_outputs").rename(tmp_path / "unused")
        with pytest.raises((ReaderFormatError, FileNotFoundError)):
            discover_layout(
                tmp_path,
                replace(
                    _DEFAULT,
                    bin_sizes=(6,) if mode == "sizes" else "all",
                    elements=frozenset({"nucleus_table"})
                    if mode in {"mapping", "missing-mapping"}
                    else frozenset({"cell_table"})
                    if mode in {"missing-segment", "missing-base"}
                    else None,
                ),
            )

    def test_validates_only_selected_bin_and_segmentation_directories(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, sizes=(2, 8), segmented=False)
        binned = tmp_path / "binned_outputs"
        bad_bin = binned / "square_016um"
        bad_bin.touch()
        (binned / "square_0016um").mkdir()
        (binned / "square_003um").symlink_to(tmp_path / "missing")
        segmented = tmp_path / "segmented_outputs"
        segmented.touch()

        selected = replace(_DEFAULT, bin_sizes=(8,), elements=frozenset({"bins"}))
        layout = discover_layout(tmp_path, selected)
        assert isinstance(layout, VisiumHDLayout)
        assert tuple(source.size_um for source in layout.coarse) == (8,)
        assert layout.segmentation is None
        with pytest.raises(ReaderFormatError, match="unique positive even bin sizes"):
            discover_layout(tmp_path, replace(selected, bin_sizes=(16,)))
        with pytest.raises(ReaderFormatError, match="unique positive even bin sizes"):
            discover_layout(tmp_path, replace(selected, bin_sizes="all"))
        with pytest.raises(NotADirectoryError) as error:
            discover_layout(tmp_path, replace(selected, elements=None))
        assert error.value.filename == str(segmented)
        assert any("visium_hd segmented outputs" in note for note in error.value.__notes__)

        (binned / "square_002um").rename(tmp_path / "unused")
        (binned / "square_002um").touch()
        with pytest.raises(NotADirectoryError) as error:
            discover_layout(tmp_path, selected)
        assert error.value.filename == str(binned / "square_002um")
        assert any("visium_hd bin directories" in note for note in error.value.__notes__)

    def test_required_cell_counts(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        counts = tmp_path / "segmented_outputs/filtered_feature_cell_matrix.h5"
        counts.unlink()
        with pytest.raises(FileNotFoundError) as error:
            discover_layout(tmp_path, replace(_DEFAULT, elements=frozenset({"cell_table"})))
        assert error.value.filename == str(counts)
        assert any("visium_hd cell counts" in note for note in error.value.__notes__)

    def test_fullres_requires_explicit_source(self, tmp_path: Path) -> None:
        write_bundle(tmp_path, fullres="root")
        (tmp_path / "other_tissue_image.tiff").touch()
        layout = discover_layout(tmp_path, _DEFAULT)
        assert isinstance(layout, VisiumHDLayout)
        assert layout.images is None
        spatial = tmp_path / "spatial"
        spatial.mkdir()
        (spatial / "cytassist_image.tiff").touch()
        for source in (Path("tissue_image.tif"), tmp_path / "tissue_image.tif"):
            layout = discover_layout(
                tmp_path, Selection(fullres_image_file=source, elements=frozenset({"fullres_image", "cytassist_image"}))
            )
            assert isinstance(layout, VisiumHDLayout)
            assert layout.images is not None
            assert layout.images.fullres is not None
            assert layout.images.fullres.path == tmp_path / "tissue_image.tif"
            assert layout.images.fullres.suffix == ".tif"
            assert layout.images.cytassist == spatial / "cytassist_image.tiff"

    def test_bins_without_feature_slice(self, tmp_path: Path) -> None:
        write_bundle(tmp_path)
        (tmp_path / "feature_slice.h5").unlink()
        layout = discover_layout(tmp_path, _DEFAULT)
        assert isinstance(layout, VisiumHDLayout)
        assert layout.feature_slice is None
        with pytest.raises(FileNotFoundError):
            discover_layout(tmp_path, Selection(elements=frozenset({"nucleus_boundaries"})))
