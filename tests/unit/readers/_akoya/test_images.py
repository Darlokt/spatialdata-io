"""Validate QPI IFD geometry and quantitative channel identity."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest
import tifffile
from xarray import DataArray

from spatialdata_io.readers._akoya._images import inspect_scan, read_scan
from spatialdata_io.readers._akoya._transforms import scan_placements
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.paths.artifacts import require_file
from tests.integration.readers.akoya_qptiff._fixtures import CIM_PROFILE, QpiPage, write_pages, write_qptiff

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.akoya_qptiff, pytest.mark.codex]
_CONTEXT = SourceIdentity("akoya_qptiff", "QPI scan")
_PIXELS = np.arange(32 * 48, dtype=np.uint16).reshape(32, 48)
_BASE = QpiPage(_PIXELS, name="Fluor", marker="CD3", stage_position=(1.0, 2.0))


class TestInspectScan:
    @pytest.mark.parametrize(
        ("pages", "message"),
        [
            ((_BASE, replace(_BASE, resolution_unit="INCH", resolution=(96, 96))), "mixed calibrated"),
            ((replace(_BASE, extra_xml="<ImageType>Thumbnail</ImageType>"),), "repeated ImageType"),
            ((replace(_BASE, extra_xml="<Biomarker>CD4</Biomarker>"),), "repeated Biomarker"),
            ((replace(_BASE, extra_xml="<SlideId>different</SlideId>"),), "conflicting SlideID"),
            ((replace(_BASE, marker="../secret"),), "unsafe Biomarker"),
            ((replace(_BASE, extra_xml="<ImagingCycle>-1</ImagingCycle>"),), "ImagingCycle"),
            ((replace(_BASE, image_type="Thumbnail"),), "no FullResolution pages"),
            ((_BASE, replace(_BASE, pixels=_PIXELS[:, :12])), "mismatched shape or dtype"),
            ((_BASE, replace(_BASE, pixels=_PIXELS.astype("uint8"))), "mismatched shape or dtype"),
            ((_BASE, replace(_BASE, resolution=(10000, 10000))), "conflicting pixel sizes"),
            ((_BASE, replace(_BASE, stage_position=(1.0, 1.9))), "conflicting stage positions"),
            ((replace(_BASE, resolution=(20000, 40000)),), "matching X and Y pixel sizes"),
            ((_BASE, replace(_BASE, pixels=np.zeros((32, 48, 3), dtype=np.uint8))), "one top-left RGB"),
            ((replace(_BASE, description="<wrong>bad</wrong>"),), "unrecognized QPI ImageDescription"),
        ],
    )
    def test_bad_metadata_raises(self, tmp_path: Path, pages: tuple[QpiPage, ...], message: str) -> None:
        path = tmp_path / "bad.qptiff"
        write_pages(path, pages)
        with pytest.raises(ReaderFormatError, match=message) as exc:
            inspect_scan(require_file(path), context=_CONTEXT)
        assert any(str(path) in note for note in exc.value.__notes__)

    def test_cim_baseline_slide_spelling(self, tmp_path: Path) -> None:
        path = tmp_path / "cim.qptiff"
        description = (
            "<PerkinElmer-QPI-ImageDescription><ImageType>FullResolution</ImageType>"
            "<SlideId>Slide A</SlideId></PerkinElmer-QPI-ImageDescription>"
        )
        write_pages(path, [replace(_BASE, description=description)])
        assert inspect_scan(require_file(path), context=_CONTEXT, grid_only=True).slide_id == "Slide A"

    def test_inconsistent_cim_evidence(self, tmp_path: Path) -> None:
        path = tmp_path / "conflict.qptiff"
        write_qptiff(
            path,
            software="CODEX Instrument Manager",
            scan_profile=CIM_PROFILE,
            extra_xml="<ImagingCycle>2</ImagingCycle>",
        )
        with pytest.raises(ReaderFormatError, match="page cycle 2, CIM profile cycle 1"):
            inspect_scan(require_file(path), context=_CONTEXT)

    def test_rejects_a_tiff_without_qpi_signature(self, tmp_path: Path) -> None:
        path = tmp_path / "ordinary.tif"
        tifffile.imwrite(path, _PIXELS)
        with pytest.raises(ReaderFormatError, match="QPI Software signature"):
            inspect_scan(require_file(path), context=_CONTEXT)

    def test_rejects_qpi_inverted_monochrome(self, tmp_path: Path) -> None:
        path = tmp_path / "inverted.tif"
        tifffile.imwrite(
            path,
            _PIXELS,
            photometric="miniswhite",
            software="PerkinElmer-QPI",
            description=(
                "<PerkinElmer-QPI-ImageDescription><ImageType>FullResolution</ImageType>"
                "</PerkinElmer-QPI-ImageDescription>"
            ),
        )
        with pytest.raises(ReaderFormatError, match="photometric 0"):
            inspect_scan(require_file(path), context=_CONTEXT)

    def test_conflicting_slide_identifiers_report_detected_version(self, tmp_path: Path) -> None:
        path = tmp_path / "different-slides.qptiff"
        second = replace(
            _BASE,
            description=(
                "<PerkinElmer-QPI-ImageDescription><ImageType>FullResolution</ImageType>"
                "<SlideID>another-slide</SlideID></PerkinElmer-QPI-ImageDescription>"
            ),
        )
        write_pages(path, [_BASE, second])
        with pytest.raises(ReaderFormatError, match="conflicting SlideID") as exc:
            inspect_scan(require_file(path), context=_CONTEXT)
        assert any("5" in note for note in exc.value.__notes__)

    def test_band_names_match_before_suffixing(self, tmp_path: Path) -> None:
        path = tmp_path / "bands.qptiff"
        bands = ("Band 01", "Band 01", "Band 01 (2)")
        write_qptiff(path, markers=(None, None, None), names=bands)
        scan = inspect_scan(require_file(path), context=_CONTEXT)
        assert scan.channel_ids == ("Band 01", "Band 01 (3)", "Band 01 (2)")
        assert tuple(ch.matching_name for ch in scan.channels) == bands
        assert all(ch.biomarker is None for ch in scan.channels)
        assert scan.pages == (0, 3, 4)

    def test_duplicate_name_resolution_reserves_source_names(self, tmp_path: Path) -> None:
        path = tmp_path / "duplicates.qptiff"
        expected = write_qptiff(
            path,
            markers=("CD3", "CD3", "CD3 (2)", None, "F4/80"),
            names=("Atto", "Atto", "Atto", "/private/path", "Atto"),
        )
        scan = inspect_scan(require_file(path), context=_CONTEXT)
        assert scan.channel_ids == ("CD3", "CD3 (3)", "CD3 (2)", "channel_3", "F4/80")
        assert scan.channels[1].band == "Atto"
        assert scan.channels[3].band is None
        data = read_scan(
            scan,
            options=make_raster_options((), chunks=(1, 16, 16)),
            channel_names=scan.channel_ids,
            placement=scan_placements({"": scan}, reader="akoya_qptiff")[""],
            context=_CONTEXT,
        )
        assert isinstance(data, DataArray)
        np.testing.assert_array_equal(data.data.compute(), expected)


class TestReadScan:
    def test_stacks_contiguous_full_resolution_ifds(self, tmp_path: Path) -> None:
        path = tmp_path / "channels.qptiff"
        write_pages(path, [_BASE, replace(_BASE, pixels=_PIXELS + 1, marker="CD4")])
        scan = inspect_scan(require_file(path), context=_CONTEXT)
        data = read_scan(
            scan,
            options=make_raster_options(),
            channel_names=scan.channel_ids,
            placement=scan_placements({"": scan}, reader="akoya_qptiff")[""],
            context=_CONTEXT,
        )
        assert isinstance(data, DataArray)
        np.testing.assert_array_equal(data.data.compute(), np.stack((_PIXELS, _PIXELS + 1)))

    def test_ignores_same_shape_auxiliary_ifd(self, tmp_path: Path) -> None:
        path = tmp_path / "interleaved.qptiff"
        other = replace(_BASE, pixels=_PIXELS + 1, marker="CD4")
        thumbnail = replace(_BASE, pixels=_PIXELS + 2, image_type="Thumbnail")
        write_pages(path, [_BASE, thumbnail, other])
        scan = inspect_scan(require_file(path), context=_CONTEXT)
        assert scan.pages == (0, 2)
        data = read_scan(
            scan,
            options=make_raster_options(),
            channel_names=scan.channel_ids,
            placement=scan_placements({"": scan}, reader="akoya_qptiff")[""],
            context=_CONTEXT,
        )
        assert isinstance(data, DataArray)
        np.testing.assert_array_equal(data.data.compute(), np.stack((_PIXELS, _PIXELS + 1)))
