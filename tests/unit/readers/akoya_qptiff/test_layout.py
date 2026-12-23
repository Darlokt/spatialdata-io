"""Discovery and region identity for PhenoCycler layouts."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Literal

import pytest

from spatialdata_io import akoya_qptiff
from spatialdata_io.readers._akoya._images import QpiChannel
from spatialdata_io.readers._akoya._metadata import ProfileChannel
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.akoya_qptiff._layout import Element, QpiLayout, _channel_conflict, discover_layout
from tests.integration.readers.akoya_qptiff._fixtures import write_qptiff

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


def _discover(
    path: Path,
    *,
    regions: tuple[str, ...] | None = None,
    path_policy: Literal["strict", "relaxed"] = "strict",
    masks: dict[str, str] | None = None,
) -> QpiLayout:
    elements: set[Element] = {"fullres_image"}
    if masks is not None:
        elements.add("instance_labels")
    return discover_layout(
        path,
        elements=frozenset(elements),
        regions=regions,
        label_files=masks or {},
        labels_to_image={},
        path_policy=path_policy,
    )


class TestDiscoverLayout:
    @pytest.mark.parametrize("location", ["local", "hubmap"])
    def test_sidecars_belong_to_the_named_scan(self, tmp_path: Path, location: str) -> None:
        images = tmp_path if location == "local" else tmp_path / "raw/images"
        sidecars = images if location == "local" else tmp_path / "lab_processed/images"
        images.mkdir(parents=True, exist_ok=True)
        sidecars.mkdir(parents=True, exist_ok=True)
        first = images / "Tonsil.qptiff"
        repeat = images / "Tonsil_repeat.qptiff"
        protocol = sidecars / "Tonsil_repeat.xpd"
        channels = sidecars / "Tonsil_repeat.qptiff.channels.csv"
        write_qptiff(first)
        write_qptiff(repeat)
        protocol.touch()
        channels.touch()
        layout = _discover(tmp_path)
        assert [(r.xpd, r.channels_csv) for r in layout.regions] == [(None, None), (protocol, channels)]
        selected = _discover(tmp_path, regions=("Tonsil",))
        assert (selected.regions[0].xpd, selected.regions[0].channels_csv) == (None, None)
        if location == "local":
            direct = _discover(first)
            assert (direct.regions[0].xpd, direct.regions[0].channels_csv) == (None, None)

    def test_direct_relative_scan_keeps_its_name_and_parent_policy(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = tmp_path / "scans"
        root.mkdir()
        target = tmp_path / "payload"
        write_qptiff(target)
        scan = root / "sample.qptiff"
        scan.symlink_to(target)
        monkeypatch.chdir(tmp_path)
        relative = scan.relative_to(tmp_path)
        with pytest.raises(ReaderFormatError, match="outside"):
            _discover(relative)
        assert _discover(relative, path_policy="relaxed").regions[0].stem == "sample"
        assert _discover(scan).regions[0].stem == "sample"

    def test_inaccessible_scan_directory(self, tmp_path: Path, mocker: MockerFixture) -> None:
        failure = PermissionError("access denied")
        mocker.patch("spatialdata_io.readers.akoya_qptiff._layout.list_directory", side_effect=failure)
        with pytest.raises(PermissionError) as error:
            _discover(tmp_path)
        assert error.value is failure
        assert any("akoya_qptiff" in note and str(tmp_path) in note for note in failure.__notes__)

    def test_missing_mask_names_selected_role(self, tmp_path: Path) -> None:
        (tmp_path / "A.qptiff").touch()
        with pytest.raises(FileNotFoundError) as error:
            _discover(tmp_path, masks={"A": "mask.tif"})
        assert error.value.filename == str(tmp_path / "mask.tif")
        assert any("akoya_qptiff" in note and "mask" in note for note in error.value.__notes__)

    def test_invalid_mask_owner(self, tmp_path: Path) -> None:
        (tmp_path / "A.qptiff").touch()
        with pytest.raises(ValueError, match="Unknown regions"):
            akoya_qptiff(tmp_path, elements=["fullres_image", "instance_labels"], label_files={"B": "mask"})

    @pytest.mark.parametrize(
        ("dtype", "markers", "error"),
        [
            ("uint16", ("DAPI", "CD3"), "unsigned 8-bit"),
            ("uint8", ("DAPI",), "channel count"),
            ("uint8", ("CD3", "DAPI"), "biomarker"),
        ],
    )
    def test_wrong_ordinary_encoding(self, tmp_path: Path, dtype: str, markers: tuple[str, ...], error: str) -> None:
        write_qptiff(tmp_path / "S.er.qptiff")
        write_qptiff(tmp_path / "S.qptiff", dtype=dtype, markers=markers)
        with pytest.raises(ReaderFormatError, match=error) as exc:
            akoya_qptiff(tmp_path, elements=["companion_image"])
        assert "S.er.qptiff" in str(exc.value)
        assert any(str(tmp_path / "S.qptiff") in note for note in exc.value.__notes__)

    def test_hard_link_to_companion(self, tmp_path: Path) -> None:
        (tmp_path / "A.er.qptiff").touch()
        ordinary = tmp_path / "A.qptiff"
        ordinary.touch()
        (tmp_path / "mask.tif").hardlink_to(ordinary)
        with pytest.raises(ValueError, match="same file"):
            akoya_qptiff(tmp_path, elements=["instance_labels", "companion_image"], label_files={"A": "mask.tif"})

    def test_subset_cannot_disambiguate_panel_owners(self, tmp_path: Path) -> None:
        for name in ("A.qptiff", "A.qptiff.qptiff", "A.qptiff-channels.csv"):
            (tmp_path / name).touch()
        with pytest.raises(ReaderFormatError, match="competing scan owners"):
            _discover(tmp_path, regions=("A",))

    def test_complete_stems_and_sidecar_ownership(self, tmp_path: Path) -> None:
        for name in ("A.qptiff", "A.tif.qptiff", "A.er.qptiff", "A_8bit.qptiff", "My slide_REG1_Scan2.qptiff"):
            write_qptiff(tmp_path / name)
        sidecar = tmp_path / "A.tif.xpd"
        sidecar.touch()
        groups = _discover(tmp_path).regions
        assert [(g.stem, g.xpd) for g in groups] == [
            ("A", None),
            ("A.tif", sidecar),
            ("A_8bit", None),
            ("My slide_REG1_Scan2", None),
        ]
        with pytest.raises(ValueError, match="Unknown regions"):
            _discover(tmp_path, regions=("reg001",))

    @pytest.mark.parametrize(
        ("paths", "match"),
        [
            (("nothing.txt",), "no processed QPTIFF"),
            (("~private.qptiff",), "unsafe scan stem"),
            (("A.qptiff", "a.qptiff"), "ambiguous region"),
            (("A.qptiff", "A.QPTIFF"), "same bit-depth rank"),
            (("A.qptiff", "A.xpd", "A.qptiff.xpd"), "multiple sidecars"),
        ],
    )
    def test_ambiguous_candidates_fail(self, tmp_path: Path, paths: tuple[str, ...], match: str) -> None:
        for name in paths:
            (tmp_path / name).touch()
        with pytest.raises(ReaderFormatError, match=match):
            _discover(tmp_path)

    def test_reports_missing_file_wrong_suffix_directory_named_qpi(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError) as caught:
            _discover(tmp_path / "absent.qptiff")
        assert caught.value.filename == str(tmp_path / "absent.qptiff")
        unsupported = tmp_path / "unsupported.png"
        unsupported.touch()
        with pytest.raises(ReaderFormatError, match=r"QPI \.tif"):
            _discover(unsupported)
        (tmp_path / "image.qptiff").mkdir()
        with pytest.raises(IsADirectoryError) as error:
            _discover(tmp_path)
        assert error.value.filename == str(tmp_path / "image.qptiff")
        assert any("akoya_qptiff" in note and "QPI scan" in note for note in error.value.__notes__)

    def test_selection_error_has_available_names(self, tmp_path: Path) -> None:
        (tmp_path / "name.qptiff").touch()
        with pytest.raises(ValueError, match=r"Unknown regions.*Available regions.*name"):
            _discover(tmp_path, regions=("missing",))

    def test_path_policy_and_symlink_cycle(self, tmp_path: Path) -> None:
        external = tmp_path / "data"
        external.mkdir()
        write_qptiff(external / "sample.qptiff")
        root = tmp_path / "dataset"
        root.mkdir()
        (root / "linked").symlink_to(external, target_is_directory=True)
        with pytest.raises(ReaderFormatError, match="outside"):
            _discover(root)
        result = _discover(root, path_policy="relaxed")
        assert result.regions[0].stem == "sample"

        (root / "recursion").symlink_to(root, target_is_directory=True)
        with pytest.raises(ReaderFormatError, match="recursive directory symlink"):
            _discover(root, path_policy="relaxed")

    def test_use_symlink_name_to_find_sidecar(self, tmp_path: Path) -> None:
        target = tmp_path / "payload"
        write_qptiff(target)
        (tmp_path / "sample.qptiff").symlink_to(target)
        sidecar = tmp_path / "sample.xpd"
        sidecar.touch()
        result = _discover(tmp_path)
        assert result.regions[0].xpd == sidecar
        assert result.regions[0].stem == "sample"

    def test_documented_hubmap_sidecar_needs_one_corresponding_scan(self, tmp_path: Path) -> None:
        images = tmp_path / "raw" / "images"
        images.mkdir(parents=True)
        (images / "sample.qptiff").touch()
        write_qptiff(images / "sample.er.qptiff")
        processed = tmp_path / "lab_processed" / "images"
        processed.mkdir(parents=True)
        generic = processed / "qptiff.channels.csv"
        generic.touch()
        result = _discover(tmp_path)
        assert result.regions[0].channels_csv == generic

        mask = tmp_path / "mask.tif"
        mask.touch()
        (images / "another.qptiff").symlink_to(mask)
        with pytest.raises(ReaderFormatError, match="generic channels CSV for 2 scans"):
            _discover(tmp_path, regions=("sample",), masks={"sample": "mask.tif"})

        specific = processed / "sample.qptiff.channels.csv"
        specific.touch()
        scoped = _discover(tmp_path, regions=("sample",))
        assert scoped.regions[0].channels_csv == specific

        local = images / "sample.er.qptiff_CHANNELS.CSV"
        local.touch()
        scoped = _discover(tmp_path, regions=("sample",))
        assert scoped.regions[0].channels_csv == local

        masked = _discover(tmp_path, regions=("sample",), masks={"sample": "mask.tif"})
        assert masked.regions[0].acquisition_id == scoped.regions[0].acquisition_id == "region_002"
        assert masked.regions[0].images[0].key == scoped.regions[0].images[0].key == "region_002_fullres_image"
        assert masked.regions[0].mask is not None
        assert masked.regions[0].mask.key == "region_002_instance_labels"


class TestCompanionIdentity:
    @pytest.mark.parametrize(
        "field", ["cycle", "channel", "clone", "reporter", "reagent_barcode", "dye", "marker_class"]
    )
    def test_profile_fields(self, field: str) -> None:
        profile = ProfileChannel(
            "CD3", 1, 2, 20, clone="C", reporter="R", reagent_barcode="B", dye="D", marker_class="M"
        )
        channel = QpiChannel("CD3", 0, "CD3", "Cy5", None, None, None, profile, ())
        other = ProfileChannel(
            "CD3", 2, 3, 20, clone="other", reporter="other", reagent_barcode="other", dye="other", marker_class="other"
        )
        different = replace(channel, profile=replace(profile, **{field: getattr(other, field)}))
        assert _channel_conflict(channel, different) == f"profile_{field}"

    def test_one_sided_profile_and_rgb(self) -> None:
        high = QpiChannel("CD3", 0, "CD3", "Cy5", None, None, None, ProfileChannel("CD3", 1, 2, 20), ())
        assert _channel_conflict(high, replace(high, profile=None)) is None
        assert _channel_conflict(high, replace(high, band="Cy3")) == "band"
        assert _channel_conflict(high, replace(high, sample="r")) == "sample role"
