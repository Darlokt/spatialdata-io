"""QPI XML and acquisition profile metadata contracts."""

from __future__ import annotations

import pytest

from spatialdata_io.readers._akoya._metadata import (
    ProfileChannel,
    fusion_protocol,
    match_profile,
    nominal_pixel_size_um,
    page_quantities,
    parse_description,
    portable_text,
    profile_channels,
    scan_acquisition,
)
from spatialdata_io.readers._utils.errors import ReaderFormatError
from tests.integration.readers.akoya_qptiff._fixtures import CIM_PROFILE, FUSION_PROFILE

pytestmark = [pytest.mark.akoya_qptiff, pytest.mark.codex]
_ROOT = "PerkinElmer-QPI-ImageDescription"


def _description(content: str) -> str:
    return f"<{_ROOT}><ImageType>FullResolution</ImageType>{content}</{_ROOT}>"


class TestParseDescription:
    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("<invalid", "malformed ImageDescription XML"),
            ("<Other/>", "unrecognized"),
            (f"<{_ROOT}><ImageType>Raw</ImageType></{_ROOT}>", "unrecognized"),
            (f"<!DOCTYPE foo [<!ENTITY x 'ignored'>]>{_description('')}", "document type"),
        ],
    )
    def test_bad_description_is_contextual(self, text: str, message: str) -> None:

        with pytest.raises(ReaderFormatError, match=message) as exc:
            parse_description(text, page_index=1)
        assert "IFD 1" in str(exc.value)


class TestScanAcquisition:
    def test_later_producer_and_unfamiliar_release(self) -> None:
        first, _ = parse_description(_description(""), page_index=0)
        later, _ = parse_description(
            _description("<AcquisitionSoftware>Fusion 12.7.4</AcquisitionSoftware>"), page_index=1
        )
        assert scan_acquisition((first, later)) == ("fusion", "fusion12", "Fusion 12.7.4")

    def test_cim_profile_conflicts_with_fusion_even_on_one_page(self) -> None:
        description = _description(
            f"<AcquisitionSoftware>Fusion 2.4</AcquisitionSoftware><ScanProfile>{CIM_PROFILE}</ScanProfile>"
        )
        document, _ = parse_description(description, page_index=0)
        with pytest.raises(ReaderFormatError, match="conflicting acquisition families"):
            scan_acquisition((document,))


class TestProfileChannels:
    def test_cim_cycles_wavelengths_and_resolution(self) -> None:
        description = _description(f"<ScanProfile>{CIM_PROFILE}</ScanProfile>")
        document, _ = parse_description(description, page_index=0)
        assert scan_acquisition([document]) == ("cim", "cim_qptiff", None)
        assert nominal_pixel_size_um(document) == 0.5
        assert profile_channels(document) == (
            ProfileChannel("DAPI", 1, 1, 20.0, 458.0),
            ProfileChannel("CD3", 1, 2, 100.0, 520.0),
        )

    def test_cim_rejects_repeated_acquisition_slot(self) -> None:
        duplicate = CIM_PROFILE.replace("<Index>2</Index>", "<Index>1</Index>")
        document, _ = parse_description(_description(f"<ScanProfile>{duplicate}</ScanProfile>"), page_index=0)
        with pytest.raises(ReaderFormatError, match="cycle 1, channel 1"):
            profile_channels(document)

    def test_cim_dye_and_marker_class_from_named_fields(self) -> None:
        profile = (
            "<ScanProfile><ExperimentV4><Cycles><Cycle><Index>2</Index><Channels>"
            "<Channel><Index>1</Index><MarkerName>DAPI-01</MarkerName><MarkerClass>Nuclear</MarkerClass>"
            "<DyeName>CH1 Fluor DAPI</DyeName></Channel>"
            "<Channel><MarkerName>Unused</MarkerName><MarkerClass>Blank</MarkerClass><DyeName>CY5</DyeName></Channel>"
            "<Channel><Index>3</Index><MarkerName>CD20</MarkerName><MarkerClass>Marker</MarkerClass>"
            "<DyeName>CH2 Fluor FITC/CY7</DyeName></Channel>"
            "</Channels></Cycle></Cycles></ExperimentV4></ScanProfile>"
        )
        document, _ = parse_description(_description(profile), page_index=0)
        assert profile_channels(document) == (
            ProfileChannel("DAPI-01", 2, 1, None, dye="CH1 Fluor DAPI", marker_class="Nuclear"),
            ProfileChannel("CD20", 2, 3, None, dye="CH2 Fluor FITC/CY7", marker_class="Marker"),
        )

    def test_fusion_preserves_one_based_order_after_excluding_blanks(self) -> None:
        description = _description(f"<ScanProfile>{FUSION_PROFILE}</ScanProfile>")
        document, _ = parse_description(description, page_index=0)
        assert profile_channels(document) == (
            ProfileChannel("DAPI", 1, 1, 88.0),
            ProfileChannel("CD3", 2, 1, 120.0),
        )


class TestFusionProtocol:
    def test_well_and_slot_positions_survive_invalid_and_blank_items(self) -> None:
        content: dict[str, object] = {
            "formatVersion": 3,
            "wells": [
                None,
                {"items": [None, {"markerName": "BLANK"}, {"markerName": " CD3 ", "exposure": True}]},
            ],
        }
        protocol = fusion_protocol(content)
        assert protocol.version == 3
        assert protocol.cycles == 2
        assert protocol.channels == (ProfileChannel("CD3", 2, 3, None),)

    @pytest.mark.parametrize(
        "value",
        [
            "/private/panel",
            "../panel",
            r"C:\private\panel",
            "file:///private/panel",
            "https://example.test/panel",
            "first\nsecond",
        ],
    )
    def test_unsafe_text(self, value: str) -> None:
        assert portable_text(value) is None

    def test_reagent_fields_use_named_text_only(self) -> None:
        protocol = fusion_protocol(
            {
                "wells": [
                    {
                        "items": [
                            {
                                "markerName": "DAPI",
                                "clone": ["ignored"],
                                "barcode": "None",
                                "reporter": 12,
                                "dye": "DAPI",
                            },
                            {
                                "markerName": "F4/80",
                                "clone": " EPR6855 ",
                                "barcode": "BX003",
                                "reporter": "RX003",
                                "dye": "CY5",
                            },
                        ]
                    }
                ]
            }
        )
        assert protocol.channels == (
            ProfileChannel("DAPI", 1, 1, None, dye="DAPI"),
            ProfileChannel("F4/80", 1, 2, None, clone="EPR6855", reporter="RX003", reagent_barcode="BX003", dye="CY5"),
        )


class TestMatchProfile:
    def test_cim_cycle_precedes_occurrence(self) -> None:
        first = ProfileChannel("CD3", 1, 1, None)
        second = ProfileChannel("CD3", 2, 1, None)
        assert match_profile(("CD3", "CD3"), (first, second), cim_cycles=(1, 0)) == (second, first)
        assert match_profile(("CD3",), (first, second), cim_cycles=(0,)) == (first,)

    def test_match_by_marker_then_occurrence_leaves_missing_markers_unassigned(self) -> None:
        first = ProfileChannel("CD3", 1, 2, 10)
        second = ProfileChannel("CD3", 2, 1, 20)
        third = ProfileChannel("F4/80", 1, 3, 30)
        extra = ProfileChannel("F4/80", 2, 3, 30)
        assert match_profile(("CD3", "F4-80", "CD3", "DAPI"), (third, first, second)) == (first, third, second, None)
        assert match_profile(("F4-80",), (third, extra)) == (None,)

    def test_ambiguous_punctuation_keeps_exact_matches(self) -> None:
        first = ProfileChannel("F4/80", 1, 2, 10)
        second = ProfileChannel("F480", 2, 1, 20)
        assert match_profile(("F4-80", "F480"), (first, second)) == (None, second)

    def test_unmatched_names_are_never_assigned_by_position(self) -> None:
        first = ProfileChannel("CD3", 1, 2, 10, clone="BC3")
        second = ProfileChannel("CD4", 2, 1, 20, clone="BC4")
        assert match_profile(("CD8", "CD3"), (first, second)) == (None, first)


class TestPageQuantities:
    def test_limits_and_optional_values(self) -> None:
        body = (
            "<Color>4,10,999</Color><SignalUnits>256</SignalUnits><ExposureTime>5.5</ExposureTime>"
            "<ScaleFactor>inf</ScaleFactor><NormalizedUnitsFactor>NULL</NormalizedUnitsFactor>"
            "<AutofluorescenceSubtracted>Unknown</AutofluorescenceSubtracted>"
        )
        document, _ = parse_description(_description(body), page_index=0)
        assert page_quantities(document) == {}
