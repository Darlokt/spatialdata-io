"""Validate QPI IFD geometry and quantitative channel identity."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING
from xml.sax.saxutils import escape

import numpy as np
import pytest
import tifffile
from xarray import DataArray

from spatialdata_io.readers._akoya._images import display_names, inspect_scan, read_scan, scan_attributes
from spatialdata_io.readers._akoya._transforms import scan_placements
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.paths.artifacts import require_file
from tests.integration.readers.phenocycler._fixtures import CIM_PROFILE, QpiPage, write_pages, write_qptiff

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.phenocycler, pytest.mark.codex]
_CONTEXT = ReaderErrorContext("phenocycler", "QPI scan")
_PIXELS = np.arange(32 * 48, dtype=np.uint16).reshape(32, 48)
_BASE = QpiPage(_PIXELS, name="Fluor", marker="CD3", stage_position=(1.0, 2.0))


class TestInspectScan:
    @pytest.mark.parametrize(
        ("pages", "message"),
        [
            ((_BASE, replace(_BASE, resolution_unit="INCH", resolution=(96, 96))), "mixed calibrated"),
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
            inspect_scan(require_file(path, context=_CONTEXT), context=_CONTEXT)
        assert exc.value.path == path

    def test_inconsistent_cim_evidence(self, tmp_path: Path) -> None:
        path = tmp_path / "conflict.qptiff"
        write_qptiff(
            path,
            software="CODEX Instrument Manager",
            scan_profile=CIM_PROFILE,
            extra_xml="<ImagingCycle>2</ImagingCycle>",
        )
        with pytest.raises(ReaderFormatError, match="page cycle 2, CIM profile cycle 1"):
            inspect_scan(require_file(path, context=_CONTEXT), context=_CONTEXT)

    def test_rejects_a_tiff_without_qpi_signature(self, tmp_path: Path) -> None:
        path = tmp_path / "ordinary.tif"
        tifffile.imwrite(path, _PIXELS)
        with pytest.raises(ReaderFormatError, match="QPI Software signature"):
            inspect_scan(require_file(path, context=_CONTEXT), context=_CONTEXT)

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
            inspect_scan(require_file(path, context=_CONTEXT), context=_CONTEXT)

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
            inspect_scan(require_file(path, context=_CONTEXT), context=_CONTEXT)
        assert exc.value.context.detected_version == "5"

    def test_duplicate_name_resolution_reserves_source_names(self, tmp_path: Path) -> None:
        path = tmp_path / "duplicates.qptiff"
        expected = write_qptiff(
            path,
            markers=("CD3", "CD3", "CD3 (2)", None, "F4/80"),
            names=("Atto", "Atto", "Atto", "/private/path", "Atto"),
        )
        scan = inspect_scan(require_file(path, context=_CONTEXT), context=_CONTEXT)
        assert scan.channel_ids == ("CD3", "CD3 (3)", "CD3 (2)", "channel_3", "F4/80")
        assert scan.channels[1].band == "Atto"
        assert scan.channels[3].band is None
        data = read_scan(
            scan,
            options=make_raster_options((), chunks=(1, 16, 16)),
            channel_names=scan.channel_ids,
            placement=scan_placements({"": scan}, reader="phenocycler")[""],
            context=_CONTEXT,
        )
        assert isinstance(data, DataArray)
        np.testing.assert_array_equal(data.data.compute(), expected)


class TestReadScan:
    def test_stacks_contiguous_full_resolution_ifds(self, tmp_path: Path) -> None:
        path = tmp_path / "channels.qptiff"
        write_pages(path, [_BASE, replace(_BASE, pixels=_PIXELS + 1, marker="CD4")])
        scan = inspect_scan(require_file(path, context=_CONTEXT), context=_CONTEXT)
        data = read_scan(
            scan,
            options=make_raster_options(),
            channel_names=scan.channel_ids,
            placement=scan_placements({"": scan}, reader="phenocycler")[""],
            context=_CONTEXT,
        )
        assert isinstance(data, DataArray)
        np.testing.assert_array_equal(data.data.compute(), np.stack((_PIXELS, _PIXELS + 1)))

    def test_ignores_same_shape_auxiliary_ifd(self, tmp_path: Path) -> None:
        path = tmp_path / "interleaved.qptiff"
        other = replace(_BASE, pixels=_PIXELS + 1, marker="CD4")
        thumbnail = replace(_BASE, pixels=_PIXELS + 2, image_type="Thumbnail")
        write_pages(path, [_BASE, thumbnail, other])
        scan = inspect_scan(require_file(path, context=_CONTEXT), context=_CONTEXT)
        assert scan.pages == (0, 2)
        data = read_scan(
            scan,
            options=make_raster_options(),
            channel_names=scan.channel_ids,
            placement=scan_placements({"": scan}, reader="phenocycler")[""],
            context=_CONTEXT,
        )
        assert isinstance(data, DataArray)
        np.testing.assert_array_equal(data.data.compute(), np.stack((_PIXELS, _PIXELS + 1)))


class TestScanAttributes:
    def test_reagent_metadata_only_enriches_matched_measured_channels(self, tmp_path: Path) -> None:
        profile = escape(
            json.dumps(
                {
                    "experimentDescription": {
                        "operatorName": "private-operator",
                        "wells": [
                            {
                                "items": [
                                    {"markerName": "CD4", "clone": "EPR6855", "barcode": "BX003", "dye": "CY5"},
                                    {"markerName": "CD3", "clone": "../private", "reporter": "RX002", "exposure": 20},
                                    {"markerName": "Other", "clone": "unmatched-clone"},
                                ]
                            },
                        ],
                    },
                }
            )
        )
        path = tmp_path / "channels.qptiff"
        write_pages(
            path,
            [
                replace(_BASE, scan_profile=profile, extra_xml="<ExposureTime>12000</ExposureTime>"),
                replace(_BASE, marker="CD4"),
                replace(_BASE, marker="CD8"),
            ],
        )
        scan = inspect_scan(require_file(path, context=_CONTEXT), context=_CONTEXT)
        attrs = scan_attributes(scan, ("first", "second", "third"))
        assert attrs["channels"] == [
            {
                "id": "CD3",
                "source_name": "CD3",
                "name": "first",
                "page_index": 0,
                "biomarker": "CD3",
                "band_name": "Fluor",
                "exposure_us": 12000,
                "profile_cycle": 1,
                "profile_channel": 2,
                "profile_exposure_ms": 20.0,
                "profile_reporter": "RX002",
            },
            {
                "id": "CD4",
                "source_name": "CD4",
                "name": "second",
                "page_index": 1,
                "biomarker": "CD4",
                "band_name": "Fluor",
                "profile_cycle": 1,
                "profile_channel": 1,
                "profile_clone": "EPR6855",
                "profile_reagent_barcode": "BX003",
                "profile_dye": "CY5",
            },
            {
                "id": "CD8",
                "source_name": "CD8",
                "name": "third",
                "page_index": 2,
                "biomarker": "CD8",
                "band_name": "Fluor",
            },
        ]
        assert "private" not in repr(attrs)

    def test_rejects_override_with_incorrect_length(self, tmp_path: Path) -> None:
        path = tmp_path / "channels.qptiff"
        write_pages(path, [_BASE])
        scan = inspect_scan(require_file(path, context=_CONTEXT), context=_CONTEXT)
        with pytest.raises(ValueError, match="has 2 entries"):
            display_names(scan, ("first", "second"))
