"""CODEX discovery of the cell table, stitched image and selected experiment file."""

from __future__ import annotations

import errno
from typing import TYPE_CHECKING

import numpy as np
import pytest
import tifffile

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.codex import codex
from spatialdata_io.readers.codex._layout import CellRegion, discover_layout
from tests.integration.readers.codex._fixtures import (
    cell_frame,
    write_cim,
    write_csv,
    write_image,
    write_processor_markers,
    write_processor_table,
    write_uploader_montage,
)

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


class TestDiscoverLayout:
    """Reject missing, ambiguous, wrong-kind, and escaping artifacts."""

    @pytest.mark.parametrize("filename", ["reg001_X01_Y01_t005_z003_c001.tif", "1_00001_Z001_CH1.tif"])
    def test_tile_cannot_be_a_stitched_reference(self, tmp_path: Path, filename: str) -> None:
        tile = tmp_path / filename
        write_image(tile)
        for source in (tile, tmp_path):
            with pytest.raises(ReaderFormatError, match="tile"):
                discover_layout(source)

    def test_marker_role_is_independent_of_tiff_extension(self, tmp_path: Path) -> None:
        for i, suffix in enumerate((".ome.tif", ".btf"), start=1):
            tifffile.imwrite(tmp_path / f"reg01_cyc1_ch{i}_M{i}{suffix}", np.full((8, 9), i, dtype=np.uint8))
        image = codex(tmp_path, scale_factors=()).images["reg001_fullres_image"]
        assert image.coords["c"].values.tolist() == ["M1", "M2"]

    def test_selected_flat_and_cim_images_cannot_share_a_key(self, tmp_path: Path) -> None:
        write_image(tmp_path / "image.tif")
        write_cim(tmp_path / "scan.qptiff")
        with pytest.raises(ReaderFormatError, match="distinct output keys"):
            discover_layout(tmp_path)
        assert discover_layout(tmp_path, regions=("flat",)).regions[0].name == "flat"

    def test_scan_cannot_be_its_own_mask(self, tmp_path: Path) -> None:
        scan = tmp_path / "scan.qptiff"
        scan.touch()
        alias = tmp_path / "instances.tif"
        alias.symlink_to(scan)
        with pytest.raises(ValueError, match="same file"):
            discover_layout(scan, elements=frozenset({"cell_labels"}), label_files={"scan": alias})

    def test_immutable_canonical_layout_and_ignored_backups(self, tmp_path: Path) -> None:
        write_csv(tmp_path / "cells.CSV")
        (tmp_path / "cells.csv.bak").touch()

        layout = discover_layout(tmp_path)

        (region,) = layout.regions
        assert isinstance(region, CellRegion)
        assert region.cell_table.path == (tmp_path / "cells.CSV").resolve()
        assert region.cell_table.kind == "csv"
        assert region.raster is None

    def test_missing_table(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="no matching regions") as error:
            discover_layout(tmp_path)
        assert error.value.errno == errno.ENOENT
        assert error.value.filename == str(tmp_path)

    def test_wrong_kind(self, tmp_path: Path) -> None:
        (tmp_path / "cells.csv").mkdir()

        with pytest.raises(IsADirectoryError):
            discover_layout(tmp_path)

    def test_ambiguous_image_and_relative_override(self, tmp_path: Path) -> None:
        write_csv(tmp_path / "cells.csv")
        write_image(tmp_path / "a.tif")
        write_image(tmp_path / "z.tif")

        with pytest.raises(ReaderFormatError, match="2 candidates"):
            discover_layout(tmp_path)

        layout = discover_layout(tmp_path, cell_table_file="cells.csv", fullres_image_file="z.tif")

        assert layout.regions[0].raster is not None
        assert layout.regions[0].raster.image.shape == (32, 40)

    @pytest.mark.parametrize("artifact", ["cells.csv", "image.tif"])
    def test_discovered_symlink_must_stay_in_root(self, tmp_path: Path, artifact: str) -> None:
        root = tmp_path / "dataset"
        root.mkdir()
        if artifact != "cells.csv":
            write_csv(root / "cells.csv")
        (tmp_path / artifact).touch()
        (root / artifact).symlink_to(tmp_path / artifact)

        with pytest.raises(ReaderFormatError, match="outside"):
            discover_layout(root)

    @pytest.mark.parametrize("artifact", ["table", "image"])
    def test_override_suffix_validation(self, tmp_path: Path, artifact: str) -> None:
        write_csv(tmp_path / "cells.csv")
        (tmp_path / "bad.txt").touch()

        with pytest.raises(ReaderFormatError, match=r"bad\.txt"):
            discover_layout(
                tmp_path,
                cell_table_file="bad.txt" if artifact == "table" else None,
                fullres_image_file="bad.txt" if artifact == "image" else None,
            )

    @pytest.mark.parametrize("second", ["reg001_cyc011_ch001_second.tif", "reg001_cyc011_cha001_second.tiff"])
    def test_duplicate_marker_cycle_and_channel(self, tmp_path: Path, second: str) -> None:
        (tmp_path / "reg001_cyc011_cha001_first.tif").touch()
        (tmp_path / second).touch()

        with pytest.raises(ReaderFormatError, match="duplicate cycle 11, channel 1"):
            discover_layout(tmp_path)

    @pytest.mark.parametrize(
        "filename",
        [
            "reg001_cyc000_cha001_A.tif",
            "reg001_cyc001_ch000_A.tif",
            "reg001_cyc001_ch001_ .tif",
            "reg001_cyc001_ch001_.tif",
        ],
    )
    def test_invalid_marker_cannot_supply_a_plane_or_a_scan_owner(self, tmp_path: Path, filename: str) -> None:
        (tmp_path / filename).touch()
        with pytest.raises(ReaderFormatError, match="positive cycle and channel"):
            discover_layout(tmp_path)

        scan = tmp_path / "Sample_reg001.qptiff"
        write_cim(scan)
        with pytest.raises(ReaderFormatError, match="akoya_qptiff"):
            codex(tmp_path, elements=("fullres_image",), fullres_image_file=scan)
        (tmp_path / "Sample_reg001_compensated.csv").touch()
        assert list(codex(tmp_path, elements=("fullres_image",), fullres_image_file=scan).images) == [
            "reg001_fullres_image"
        ]

    @pytest.mark.parametrize(
        "filename", ["reg001_cyc001_ch002_.tif", "reg001_cyc001_ch002.tif", "reg001_cyc001_chX_CD4.tif"]
    )
    def test_invalid_marker_cannot_disappear_from_a_stack(self, tmp_path: Path, filename: str) -> None:
        region = tmp_path / "stitched" / "reg001"
        region.mkdir(parents=True)
        (region / "reg001_cyc001_ch001_CD3.tif").touch()
        (region / filename).touch()

        with pytest.raises(ReaderFormatError, match="positive cycle and channel"):
            discover_layout(tmp_path)

    @pytest.mark.parametrize("filename", ["reg002_cyc001_ch001_A.tif", "reg002_montage.tif"])
    def test_reference_must_match_parent_region(self, tmp_path: Path, filename: str) -> None:
        region = tmp_path / "stitched" / "reg001"
        region.mkdir(parents=True)
        (region / filename).touch()
        tifffile.imwrite(tmp_path / "reg002_cyc001_ch001_B.tif", np.ones((8, 9), np.uint8))

        with pytest.raises(ReaderFormatError, match="belonging to the parent region 'reg001'"):
            discover_layout(tmp_path)
        selected = discover_layout(tmp_path, regions=("reg002",))
        (source,) = selected.regions
        assert source.name == "reg002"

    def test_only_selected_stitched_region_directories_are_traversed(self, tmp_path: Path) -> None:
        selected = tmp_path / "stitched" / "reg001"
        selected.mkdir(parents=True)
        tifffile.imwrite(selected / "reg001_cyc001_ch001_A.tif", np.ones((8, 9), np.uint8))
        (selected.parent / "reg002").symlink_to(tmp_path / "missing", target_is_directory=True)

        layout = discover_layout(tmp_path, regions=("reg001",))
        assert [source.name for source in layout.regions] == ["reg001"]
        with pytest.raises(FileNotFoundError) as caught:
            discover_layout(tmp_path, regions=("reg002",))
        assert caught.value.filename == str(tmp_path / "stitched/reg002")

    def test_marker_sets_from_several_directories_are_ambiguous(self, tmp_path: Path) -> None:
        region = tmp_path / "stitched" / "reg001"
        region.mkdir(parents=True)
        (region / "reg001_cyc001_ch001_A.tif").touch()
        (tmp_path / "reg001_cyc001_ch002_B.tif").touch()

        with pytest.raises(ReaderFormatError, match="one directory of marker planes per region") as error:
            discover_layout(tmp_path)
        assert sum("codex stitched image" in note for note in error.value.__notes__) == 1

    def test_montage_aliases_share_names_after_path_validation(self, tmp_path: Path, mocker: MockerFixture) -> None:
        root = tmp_path / "run"
        first, _ = write_uploader_montage(root, "reg001")
        first.rename(root / first.name)
        second, _ = write_uploader_montage(root, "reg002")

        # The second path escapes the root even though its target already has an in-root hard link.
        original = tmp_path / "channelNames.txt"
        original.write_text("A\nB\nC\nD\nE\nF")
        (root / original.name).hardlink_to(original)
        (second.parent / original.name).symlink_to(original)
        with pytest.raises(ReaderFormatError, match="path_policy='relaxed'"):
            codex(root)

        opened = mocker.spy(type(tmp_path), "open")
        result = codex(root, path_policy="relaxed")
        assert sum(call.args[0].name == original.name for call in opened.call_args_list) == 1
        assert [image.c.to_numpy().tolist() for image in result.images.values()] == [list("ABCDEF")] * 2

    def test_montage_and_markers_for_same_region_require_selection(self, tmp_path: Path) -> None:
        (tmp_path / "reg001_cyc001_ch001_A.tif").touch()
        tifffile.imwrite(tmp_path / "reg001_montage.tif", np.ones((8, 9), np.uint8))

        with pytest.raises(ReaderFormatError, match="multiple image layouts"):
            discover_layout(tmp_path)

        layout = discover_layout(tmp_path, fullres_image_file="reg001_montage.tif")
        assert layout.regions[0].raster is not None

    def test_no_unrelated_search_and_deterministic_region_order(self, tmp_path: Path) -> None:
        for name in ["reg007", "reg002", "reg009"]:
            tifffile.imwrite(tmp_path / f"{name}_cyc001_ch001_A.tif", np.ones((8, 9), np.uint8))
        raw = tmp_path / "cyc001_reg001"
        raw.mkdir()
        (raw / "reg001_cyc002_ch002_raw.tif").touch()

        default = discover_layout(tmp_path)
        explicit = discover_layout(tmp_path, regions=("reg009", "reg002"))

        assert [region.name for region in default.regions] == ["reg002", "reg007", "reg009"]
        assert [region.name for region in explicit.regions] == ["reg009", "reg002"]
        assert all(region.raster is not None for region in explicit.regions)
        with pytest.raises(ReaderFormatError, match="available regions"):
            discover_layout(tmp_path, regions=("reg001",))

    def test_named_override_requires_selected_region_match(self, tmp_path: Path) -> None:
        (tmp_path / "reg002_compensated.csv").touch()
        tifffile.imwrite(tmp_path / "reg001_montage.tif", np.ones((8, 9), np.uint8))

        with pytest.raises(ValueError, match="exactly one selected"):
            discover_layout(tmp_path, fullres_image_file="reg001_montage.tif")
        with pytest.raises(ReaderFormatError, match="an image for selected region 'reg002'"):
            discover_layout(tmp_path, fullres_image_file="reg001_montage.tif", regions=("reg002",))

    def test_mask_is_neither_a_default_nor_explicit_stitched_image(self, tmp_path: Path) -> None:
        write_csv(tmp_path / "cells.csv")
        (tmp_path / "reg001_mask.ome.tiff").touch()

        layout = discover_layout(tmp_path)
        assert layout.regions[0].raster is None
        with pytest.raises(ReaderFormatError, match="a stitched TIFF"):
            discover_layout(tmp_path, fullres_image_file="reg001_mask.ome.tiff")

    def test_direct_csv_selects_only_that_file(self, tmp_path: Path) -> None:
        selected = tmp_path / "selected.csv"
        write_csv(selected)
        write_csv(tmp_path / "other.csv")
        write_image(tmp_path / "image.tif")

        layout = discover_layout(selected)
        assert isinstance(layout.regions[0], CellRegion)
        table = layout.regions[0].cell_table
        assert table.path == selected
        assert layout.regions[0].raster is None
        with pytest.raises(ValueError, match="cell product"):
            discover_layout(selected, elements=frozenset({"fullres_image"}))
        with pytest.raises(ValueError, match="compensation"):
            discover_layout(selected, compensation="compensated")

    def test_compensation_requires_a_table_in_at_least_one_region(self, tmp_path: Path) -> None:
        (tmp_path / "reg001_cyc001_ch001_DAPI.tif").touch()

        with pytest.raises(ValueError, match="compensation requires a CODEX cell table"):
            discover_layout(tmp_path, compensation="compensated")

    def test_direct_relative_file_uses_its_parents_path_policy(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = tmp_path / "dataset"
        root.mkdir()
        payload = tmp_path / "outside"
        write_csv(payload)
        (root / "cells.csv").symlink_to(payload)
        monkeypatch.chdir(tmp_path)

        with pytest.raises(ReaderFormatError, match="outside"):
            discover_layout("dataset/cells.csv")
        relaxed = discover_layout("dataset/cells.csv", path_policy="relaxed")
        assert relaxed.regions == discover_layout(root / "cells.csv").regions

    def test_native_symlink_directory_cannot_escape_root(self, tmp_path: Path) -> None:
        root = tmp_path / "dataset"
        root.mkdir()
        markers = tmp_path / "elsewhere"
        markers.mkdir()
        tifffile.imwrite(markers / "reg001_cyc001_ch001_A.tif", np.ones((8, 9), np.uint8))
        (root / "stitched").symlink_to(markers, target_is_directory=True)

        with pytest.raises(ReaderFormatError, match="outside"):
            discover_layout(root)
        layout = discover_layout(root, path_policy="relaxed")
        assert layout.regions[0].name == "reg001"

    def test_compensation_coverage_and_alternate(self, tmp_path: Path) -> None:
        source = write_processor_table(tmp_path, 1)
        alt = source.parent.parent / "uncompensated"
        alt.symlink_to(tmp_path / "missing")
        assert list(codex(tmp_path, compensation="compensated").tables) == ["reg001_table"]
        assert list(codex(tmp_path, cell_table_file=source).tables) == ["reg001_table"]
        alt.unlink()
        source.rename(source.with_name("reg001_uncompensated.csv"))
        assert list(codex(tmp_path, compensation="uncompensated", cell_table_file=None).tables) == ["reg001_table"]

    @pytest.mark.parametrize("link", ["direct", "hard", "symbolic"])
    def test_selected_marker_cannot_be_displaced(self, tmp_path: Path, link: str) -> None:
        write_processor_markers(tmp_path, "reg001")
        plane = next(tmp_path.rglob("*CD3.tif"))
        alias = tmp_path / "mask.tif"
        if link == "hard":
            alias.hardlink_to(plane)
        elif link == "symbolic":
            alias.symlink_to(plane)
        else:
            alias = plane
        with pytest.raises(ReaderFormatError, match="same file"):
            codex(tmp_path, elements=("cell_labels",), label_files={"reg001": alias})

    def test_disjoint_runs_cannot_be_combined(self, tmp_path: Path) -> None:
        write_processor_table(tmp_path, 1)
        second = write_processor_table(tmp_path, 2)
        other = second.parents[2].with_name("segm-2") / "fcs" / "compensated"
        other.mkdir(parents=True)
        second.rename(other / second.name)
        with pytest.raises(ReaderFormatError, match="one segmentation run"):
            codex(tmp_path)

    def test_explicit_products_require_the_union(self, tmp_path: Path) -> None:
        write_processor_markers(tmp_path, "reg001")
        write_processor_table(tmp_path, 2)
        assert list(codex(tmp_path, elements=("fullres_image",)).images) == ["reg001_fullres_image"]
        assert list(codex(tmp_path, elements=("cell_circles",)).shapes) == ["reg002_cell_circles"]
        with pytest.raises(ReaderFormatError, match="cell table"):
            codex(tmp_path, elements=("fullres_image", "cell_circles"))

    def test_partial_reference_never_adds_cells(self, tmp_path: Path) -> None:
        write_processor_markers(tmp_path, "reg001")
        write_processor_table(tmp_path, 1)
        second = write_processor_table(tmp_path, 2)
        second.write_text("cell_id,region,x,y,cyc001_ch001\n999,2,1,1,1\n")
        (tmp_path / "stitched").mkdir()
        (tmp_path / "stitched" / "reg002").symlink_to(tmp_path / "missing")
        tifffile.imwrite(tmp_path / "mask.tif", np.ones((32, 40), np.uint8))
        result = codex(tmp_path, elements=("cell_circles", "cell_labels"), label_files={"reg001": "mask.tif"})
        assert list(result.shapes) == ["reg001_cell_circles", "reg002_cell_circles"]
        assert not result.images
        assert not result.tables
        write_processor_markers(tmp_path, "reg003")
        with pytest.raises(ValueError, match="selected reference"):
            codex(tmp_path, elements=("cell_circles", "cell_labels"), label_files={"reg003": "mask.tif"})

    def test_mask_subset_cannot_disambiguate_an_anonymous_table(self, tmp_path: Path) -> None:
        write_processor_markers(tmp_path, "reg001")
        write_csv(tmp_path / "cells.csv")
        (tmp_path / "stitched" / "reg002").mkdir(parents=True)
        tifffile.imwrite(tmp_path / "mask.tif", np.ones((32, 40), np.uint8))
        with pytest.raises(ReaderFormatError, match="possible owners"):
            codex(tmp_path, elements=("cell_circles", "cell_labels"), label_files={"reg001": "mask.tif"})

    def test_explicit_pair_resolves_prefixes_but_not_conflicting_numbers(self, tmp_path: Path) -> None:
        table = tmp_path / "Alice_reg001_compensated.csv"
        scan = tmp_path / "Bob_reg001.qptiff"
        write_csv(table)
        write_cim(scan)
        with pytest.raises(ReaderFormatError, match="sample prefixes"):
            codex(tmp_path)

        # An explicit numbered pair needs no ownership evidence or scan ranking.
        (tmp_path / "processed_first").mkdir()
        (tmp_path / "processed_second").mkdir()
        paired = codex(tmp_path, cell_table_file=table, fullres_image_file=scan)
        assert list(paired.images) == ["reg001_fullres_image"]
        assert list(paired.tables) == ["reg001_table"]

        table = table.rename(tmp_path / "Alice_reg002_compensated.csv")
        with pytest.raises(ReaderFormatError, match=r"reg001.*reg002"):
            discover_layout(tmp_path, cell_table_file=table, fullres_image_file=scan)

    @pytest.mark.parametrize("filename", ["reg000_cyc001_ch001_CD3.tif", "A_reg001_reg002.qptiff", "flat.qptiff"])
    def test_invalid_structural_names(self, tmp_path: Path, filename: str) -> None:
        (tmp_path / filename).touch()
        with pytest.raises(ReaderFormatError, match=r"positive region|unambiguous QPTIFF"):
            discover_layout(tmp_path)

    def test_generic_table_still_must_match_image(self, tmp_path: Path) -> None:
        write_processor_markers(tmp_path, "reg001")
        write_csv(tmp_path / "cells.csv", cell_frame().assign(region="2"))
        with pytest.raises(ReaderFormatError, match="reg001"):
            codex(tmp_path)
        with pytest.raises(ReaderFormatError, match="reg001"):
            codex(tmp_path, elements=("cell_circles", "fullres_image"), cell_table_file="cells.csv")

    @pytest.mark.parametrize(
        ("column", "row", "error"), [("cyc000_ch001", "001", "positive Processor"), ("cyc001_ch001", "2", "reg001")]
    )
    def test_native_table_checks_all_paths(self, tmp_path: Path, column: str, row: str, error: str) -> None:
        table = tmp_path / "reg001_compensated.csv"
        table.write_text(f"cell_id,region,x,y,{column}\n1,{row},1,2,0\n")
        with pytest.raises(ReaderFormatError, match=error):
            codex(tmp_path)
        with pytest.raises(ReaderFormatError, match=error):
            codex(table, elements=("cell_circles",))
        with pytest.raises(ReaderFormatError, match=error):
            codex(tmp_path, cell_table_file=table)

    def test_broken_unrequested_families(self, tmp_path: Path) -> None:
        path = tmp_path / "stitched.tif"
        path.symlink_to(tmp_path / "missing")
        write_csv(tmp_path / "cells.csv")
        assert list(codex(tmp_path, elements=("table", "cell_circles")).tables) == ["table"]
        path.unlink()
        write_image(path)
        (tmp_path / "cells.csv").write_text("invalid")
        assert list(codex(tmp_path, elements=("fullres_image",)).images) == ["fullres_image"]
        with pytest.raises(ValueError, match="require an image"):
            codex(tmp_path / "cells.csv", scale_factors=())


class TestProcessorAssociation:
    """Distinguish regional evidence from a coincidental file or a selection."""

    @pytest.mark.parametrize(
        "competitor", ["Other_reg008_compensated.csv", "SLIDE_REG008_COMPENSATED.CSV", "Slide_reg008_compensated.fcs"]
    )
    def test_competing_export_alongside_equivalent_encodings(self, tmp_path: Path, competitor: str) -> None:
        for name in ("Slide_reg008_compensated.csv", "SLIDE_REG008_COMPENSATED.FCS", competitor):
            (tmp_path / name).touch()

        with pytest.raises(ReaderFormatError, match="candidates"):
            discover_layout(tmp_path)

    @pytest.mark.parametrize("prefix", ["processed_Sample", "segm-Sample"])
    def test_run_prefix_in_export_names(self, tmp_path: Path, prefix: str) -> None:
        write_cim(tmp_path / f"{prefix}_reg001.qptiff")
        write_csv(tmp_path / f"{prefix}_reg001_compensated.csv")

        result = codex(tmp_path)
        assert list(result.images) == ["reg001_fullres_image"]
        assert list(result.tables) == ["reg001_table"]

    def test_raster_only_skips_cell_io(self, tmp_path: Path, mocker: MockerFixture) -> None:
        write_cim(tmp_path / "A_reg7.qptiff")
        directory = tmp_path / "segm" / "segm-4" / "fcs"
        directory.mkdir(parents=True)
        for suffix in ("compensated.csv", "compensated.fcs", "uncompensated.csv"):
            (directory / f"A_reg0007_{suffix}").write_text("unreadable header")

        opened = mocker.spy(type(tmp_path), "open")
        assert list(codex(tmp_path, elements=("fullres_image",)).images) == ["reg007_fullres_image"]
        assert all(call.args[0].parent != directory for call in opened.call_args_list)

    @pytest.mark.parametrize(
        "neighbor", ["cells.fcs", "report.csv", "Other_reg001_compensated.csv", "Sample-channels.csv"]
    )
    def test_unrelated_neighbor_cannot_establish_ownership(self, tmp_path: Path, neighbor: str) -> None:
        write_cim(tmp_path / "Sample_reg001.qptiff")
        (tmp_path / neighbor).touch()
        with pytest.raises(ReaderFormatError, match="akoya_qptiff"):
            codex(tmp_path, elements=("fullres_image",))

    @pytest.mark.parametrize(
        "owners",
        [
            ("Alice_reg017_compensated.csv", "Bob_reg017_compensated.csv"),
            (
                "segm/segm-1/fcs/compensated/reg017_compensated.csv",
                "segm/segm-2/fcs/compensated/reg017_compensated.fcs",
            ),
        ],
    )
    def test_ambiguous_owner_before_subsetting(self, tmp_path: Path, owners: tuple[str, str]) -> None:
        write_cim(tmp_path / "reg017.qptiff")
        for owner in owners:
            table = tmp_path / owner
            table.parent.mkdir(parents=True, exist_ok=True)
            table.touch()

        with pytest.raises(ReaderFormatError, match="2 candidates"):
            discover_layout(tmp_path, compensation="compensated")
        with pytest.raises(ReaderFormatError, match="ambiguous"):
            codex(tmp_path, elements=("fullres_image",), regions=("reg017",))

    def test_marker_evidence_requires_a_reference_choice(self, tmp_path: Path) -> None:
        scan = tmp_path / "Sample_reg004.qptiff"
        write_cim(scan)
        write_processor_markers(tmp_path, "reg004")
        with pytest.raises(ReaderFormatError, match="multiple image layouts"):
            codex(tmp_path)
        result = codex(tmp_path, elements=("fullres_image",), fullres_image_file=scan.name)
        assert list(result.images) == ["reg004_fullres_image"]

    def test_mask_requires_independent_run_evidence(self, tmp_path: Path) -> None:
        scan = tmp_path / "Sample_reg005.qptiff"
        write_cim(scan)
        tifffile.imwrite(tmp_path / "mask.tif", np.ones((32, 48), np.uint16))
        masks = {"reg005": "mask.tif"}
        table = tmp_path / "Sample_reg006_compensated.csv"
        table.touch()
        with pytest.raises(ReaderFormatError, match="akoya_qptiff"):
            codex(tmp_path, elements=("cell_labels",), label_files=masks)

        table.rename(tmp_path / "Sample_reg005_compensated.csv")
        assert list(codex(tmp_path, elements=("cell_labels",), label_files=masks).labels) == ["reg005_cell_labels"]

    def test_parent_constrains_filename_and_rows(self, tmp_path: Path) -> None:
        directory = tmp_path / "stitched" / "reg007"
        directory.mkdir(parents=True)
        scan = directory / "Sample_reg008.qptiff"
        write_cim(scan)
        with pytest.raises(ReaderFormatError, match="reg007"):
            codex(tmp_path)

        scan = scan.rename(directory / "Slide.qptiff")
        assert list(codex(tmp_path, elements=("fullres_image",)).images) == ["fullres_image"]

        with pytest.raises(ReaderFormatError, match="akoya_qptiff"):
            codex(scan)

        write_csv(tmp_path / "cells.csv")
        with pytest.raises(ReaderFormatError, match="reg007"):
            codex(tmp_path, fullres_image_file=scan, cell_table_file="cells.csv")

        write_processor_table(tmp_path, 7)
        (tmp_path / "cells.csv").unlink()
        result = codex(tmp_path)
        assert list(result.tables) == ["reg007_table"]
        assert set(result.coordinate_systems) == {"image_um", "table_pixels"}

    def test_explicit_pair_keeps_parent_constraint_across_input_roots(self, tmp_path: Path) -> None:
        folder = tmp_path / "stitched" / "reg007"
        folder.mkdir(parents=True)
        scan = folder / "Slide.qptiff"
        write_cim(scan)
        table = write_processor_table(tmp_path, 1)

        for root in (tmp_path, scan, table):
            with pytest.raises(ReaderFormatError, match=r"reg007.*reg001"):
                codex(
                    root,
                    cell_table_file=table if root != table else None,
                    fullres_image_file=scan if root != scan else None,
                )

    def test_parent_with_competing_scans_cannot_bind_by_subset(self, tmp_path: Path) -> None:
        folder = tmp_path / "stitched" / "reg002"
        folder.mkdir(parents=True)
        for stem in ("A", "B"):
            (folder / f"{stem}.qptiff").touch()
        write_processor_table(tmp_path, 2)
        with pytest.raises(ReaderFormatError, match="ambiguous regional"):
            discover_layout(tmp_path, regions=("B",))
