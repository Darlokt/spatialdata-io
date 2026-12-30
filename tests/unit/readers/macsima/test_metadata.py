"""Owner-specific annotations and self-contained OME plane checks."""

from __future__ import annotations

import re
import warnings
from typing import TYPE_CHECKING

import numpy as np
import pytest
import tifffile
from spatialdata.models import get_channel_names

from spatialdata_io import macsima
from spatialdata_io.readers._utils.errors import RasterFormatError, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.macsima import _metadata
from tests._assertions import json_object, json_records
from tests.integration.readers.macsima._fixtures import (
    MICS_CHANNELS,
    SCAN_CHANNELS,
    channel_ome_xml,
    channel_pixels,
    full_resolution,
    scan_xml,
    write_xml,
)

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


def _header(path: Path) -> _metadata.Header:
    header = _metadata.read_channel(ArtifactFile(path), path)
    assert header is not None
    return header


def test_stray_biomarker(tmp_path: Path) -> None:
    xml = scan_xml().replace('K="Biomarker">CD3', 'K="Biomarker">')
    stray = '<MapAnnotation ID="Annotation:88"><Value><M K="Biomarker">CD4</M></Value></MapAnnotation>'
    write_xml(tmp_path / "0.tif", xml.replace("</StructuredAnnotations>", stray + "</StructuredAnnotations>"))
    header = _header(tmp_path / "0.tif")
    assert header.marker_and_image_type() == ("CD3", "stain")
    annotations = header.annotations()
    assert annotations.fluorophore == "APC"
    assert annotations.clone == "REA1151"


def test_multiple_referenced_maps_keep_all_declarations(tmp_path: Path) -> None:
    path = tmp_path / "0.tif"
    linked = (
        '<CommentAnnotation ID="Annotation:7"><Value>comment</Value></CommentAnnotation>'
        '<MapAnnotation ID="Annotation:8"><Value><M K="Biomarker">CD3</M></Value></MapAnnotation>'
    )
    refs = '<AnnotationRef ID="Annotation:7"/><AnnotationRef ID="Annotation:8"/>'
    xml = (
        scan_xml()
        .replace("</Reagent>", refs * 2 + "</Reagent>")
        .replace("</StructuredAnnotations>", linked + "</StructuredAnnotations>")
    )
    write_xml(path, xml)
    assert _header(path).marker_and_image_type() == ("CD3", "stain")
    write_xml(path, xml.replace('K="Biomarker">CD3', 'K="Biomarker">other', 1))
    with pytest.raises(ReaderFormatError, match="Biomarker"):
        _header(path).marker_and_image_type()


def test_preview_and_damaged_ome(tmp_path: Path) -> None:
    write_xml(tmp_path / "1.tif", scan_xml(1), 1)
    path = tmp_path / "0.tif"
    write_xml(path, "preview")
    with pytest.warns(UserWarning, match=r"0\.tif"):
        assert get_channel_names(macsima(tmp_path).images["fullres_image"]) == ["DAPI"]
    write_xml(path, scan_xml())
    assert get_channel_names(macsima(tmp_path).images["fullres_image"]) == ["CD3", "DAPI"]
    write_xml(path, scan_xml().removesuffix("</OME>"))
    with pytest.raises(ReaderFormatError, match=r"0\.tif"):
        macsima(tmp_path, cycles=[1])


@pytest.mark.parametrize(
    ("old", "new", "field"),
    [
        ('TheC="0"', 'TheC="2"', "TheC"),
        ('Type="uint16"', 'Type="uint8"', "uint8"),
        ("<TiffData ", '<Channel ID="Channel:2" SamplesPerPixel="1"/><TiffData ', "Channel"),
        ('<AnnotationRef ID="Annotation:0:reagent"/>', '<AnnotationRef ID="Annotation:0:88"/>', "Annotation:0:88"),
    ],
)
def test_bad_declaration(tmp_path: Path, old: str, new: str, field: str) -> None:
    xml = scan_xml()
    assert old in xml
    write_xml(tmp_path / "0.tif", xml.replace(old, new))
    with pytest.raises(ReaderFormatError, match=field):
        _header(tmp_path / "0.tif")


def test_unreferenced_maps_and_duplicate_targets(tmp_path: Path) -> None:
    path = tmp_path / "0.tif"
    xml = scan_xml()
    write_xml(path, re.sub(r"<AnnotationRef [^>]+/>", "", xml))
    with pytest.raises(ReaderFormatError, match="discriminator"):
        _header(tmp_path / "0.tif")
    write_xml(path, xml.replace("Annotation:0:objective", "Annotation:0:reagent"))
    with pytest.raises(ReaderFormatError, match="unique declared annotation"):
        _header(tmp_path / "0.tif")


@pytest.mark.parametrize(
    ("change", "field"),
    [
        (('<ExperimentRef ID="{7', '<ExperimentRef ID="{8'), "ExperimentRef"),
        (("<TiffData ", "<MetadataOnly/><TiffData "), "TiffData"),
        (("<Pixels ID=", '<InstrumentRef ID="Instrument:99"/><Pixels ID='), "InstrumentRef"),
        (("</Screen>", '<Reagent ID="Reagent:1"/></Screen>'), "Reagent"),
        (("</Plate>", '<Well ID="Well:1" Row="4" Column="2"/></Plate>'), "Well"),
        (("</Pixels>", '<Plane TheC="0" TheZ="0" TheT="0"/></Pixels>'), "Plane"),
        ((">001<", ">18446744073709551616<"), "uint64"),
        ((">S</M>", ">   </M>"), "discriminator"),
        ((">S</M>", '>S</M><M K="MICS cycle type">BleachCycle</M>'), "discriminator"),
        (('>1</M><M K="ScanType"', '>3</M><M K="ScanType"'), "acquisition cycle"),
        ((">1.1.1</M>", '>1.1.1</M><M K="Software version">v1.0</M>'), "producer version"),
        (('PlaneCount="1"', 'PlaneCount="2"'), "one plane"),
    ],
)
def test_conflicting_declarations(tmp_path: Path, change: tuple[str, str], field: str) -> None:
    xml = scan_xml()
    assert change[0] in xml
    write_xml(tmp_path / "0.tif", xml.replace(*change))
    with pytest.raises(ReaderFormatError, match=field):
        _header(tmp_path / "0.tif")


def test_missing_owner_and_reference_ids_do_not_match(tmp_path: Path) -> None:
    xml = scan_xml().replace(' ID="{72175bdd-a242-40fc-a960-0f991dd761fc}"', "")
    write_xml(tmp_path / "0.tif", xml)
    with pytest.raises(ReaderFormatError, match="ExperimentRef"):
        _header(tmp_path / "0.tif")


def test_missing_marker_and_unused_dye(tmp_path: Path) -> None:
    path = tmp_path / "0.tif"
    xml = (
        scan_xml()
        .replace('<M K="Fluorochrome">APC</M>', "")
        .replace('K="Dye">CD3</M>', 'K="Dye">CD3</M><M K="Dye">other</M>')
    )
    write_xml(path, xml)
    header = _header(path)
    assert header.marker_and_image_type() == ("CD3", "stain")
    assert header.annotations().fluorophore is None
    write_xml(path, scan_xml().replace(">CD3</M>", "></M>"))
    with pytest.raises(ReaderFormatError, match="no marker") as caught:
        _header(path).marker_and_image_type()
    assert any("v1.1" in note for note in caught.value.__notes__)


def test_mics_reagent_and_cycle_fallback(tmp_path: Path) -> None:
    path = tmp_path / "0.tif"
    xml = channel_ome_xml(MICS_CHANNELS[0], profile="MICS", file_name=path.name, index=0)
    write_xml(path, xml.replace(">CD15</M>", ">unrelated</M>").replace(">VIMC6</M>", ">unrelated</M>"))
    header = _header(path)
    first = header.annotations()
    assert header.marker_and_image_type() == ("CD15", "stain")
    assert first.clone == "VIMC6"
    write_xml(path, re.sub(r'<M K="(?:Clone|Dye|Cycle)">[^<]*</M>', "", xml))
    header = _header(path)
    assert header.marker_and_image_type() == ("CD15", "stain")
    assert header.annotations() == first
    write_xml(path, xml.replace("CD15__VIMC6", "CD15__VIM__C6"))
    header = _header(path)
    assert header.annotations().clone == "VIM__C6"
    write_xml(path, xml.replace('K="MICS cycle ID">1', 'K="MICS cycle ID">2'))
    with pytest.raises(ReaderFormatError, match="cycle"):
        _header(path)


def test_only_selected_cycles_require_unambiguous_markers(tmp_path: Path) -> None:
    write_xml(tmp_path / "0.tif", scan_xml())
    xml = scan_xml(2).replace('K="Biomarker">CD279</M>', 'K="Biomarker">CD279</M><M K="Biomarker">CD8</M>')
    write_xml(tmp_path / "2.tif", xml, 2)
    assert get_channel_names(macsima(tmp_path, cycles=(1,)).images["fullres_image"]) == ["CD3"]
    with pytest.raises(ReaderFormatError, match="Biomarker") as error:
        macsima(tmp_path, cycles=(2,))
    assert any("2.tif" in note and "v1.1" in note for note in error.value.__notes__)


def test_exposure_units_only_apply_to_declared_exposure(tmp_path: Path) -> None:
    path = tmp_path / "0.tif"
    xml = scan_xml().replace('K="ExposureTimeUnit">ms</M>', 'K="ExposureTimeUnit">ms</M><M K="ExposureTimeUnit">s</M>')
    write_xml(path, xml.replace(">1212.52</M>", "> </M>"))
    assert _header(path).annotations().exposure_ms is None
    write_xml(path, xml)
    with pytest.raises(ReaderFormatError, match="ExposureTimeUnit"):
        macsima(tmp_path)


def test_reconcile_known_spellings_on_the_same_owner(tmp_path: Path) -> None:
    path = tmp_path / "0.tif"
    xml = scan_xml().replace(">001</M>", '>001</M><M K="ROI ID">1</M>')
    xml = xml.replace(">1212.52</M>", '>1212.52</M><M K="Exposure time">1212.520</M>')
    write_xml(path, xml)
    assert _header(path).annotations().exposure_ms == 1212.52
    write_xml(path, xml.replace("1212.520", "1"))
    with pytest.raises(ReaderFormatError, match="ExposureTime"):
        _header(path).annotations()
    write_xml(path, xml.replace('K="ROI ID">1', 'K="ROI ID">2'))
    with pytest.raises(ReaderFormatError, match="RoiId"):
        _header(path)
    write_xml(path, xml.replace('K="ExposureTimeUnit">ms', 'K="Exposure time unit">s'))
    with pytest.raises(ReaderFormatError, match="exposure unit"):
        _header(path).annotations()


def test_equivalent_repeated_values_and_instrument(tmp_path: Path) -> None:
    xml = scan_xml().replace(">1.1.1</M>", '>1.1.1</M><M K="Software version">v1.1.1</M>')
    xml = xml.replace('K="Cycle">1', 'K="Cycle">01', 1).replace(
        "<Pixels ID=", '<InstrumentRef ID="Instrument:"/><Pixels ID='
    )
    xml = xml.replace(">001</M>", '>001</M><M K="RoiId">1</M>')
    write_xml(tmp_path / "0.tif", xml)
    header = _header(tmp_path / "0.tif")
    assert header.acquisition.roi_id == 1
    assert header.software_version == "1.1.1"
    assert header.cycle == 1


def test_original_ids_and_vendor_fields_survive_reordering(tmp_path: Path) -> None:
    # MACS iQ View also uses MapAnnotation:... IDs that ome-types rewrites.
    xml = scan_xml().replace("Annotation:0:", "MapAnnotation:").replace("v1.1", "v1.9")
    maps = re.findall("<MapAnnotation .*?</MapAnnotation>", xml)
    xml = xml.replace("".join(maps), "".join(reversed(maps)))
    write_xml(tmp_path / "0.tif", xml)
    header = _header(tmp_path / "0.tif")
    assert header.metadata_version == "v1.9"
    assert header.cycle == 1
    assert header.marker_and_image_type() == ("CD3", "stain")
    assert header.annotations().exposure_ms == 1212.52


def test_foreign_uuid_and_repeated_blocks(tmp_path: Path) -> None:
    path = tmp_path / "0.tif"
    write_xml(tmp_path / "1.tif", scan_xml(1), 1)
    xml = scan_xml()
    write_xml(
        path, xml.replace('FileName="0.tif"', 'FileName="1.tif"').replace("000000000001</UUID>", "000000000002</UUID>")
    )
    with pytest.raises(ReaderFormatError, match="foreign UUID"):
        _header(tmp_path / "0.tif")
    write_xml(path, xml.replace("</TiffData>", "</TiffData><TiffData/>"))
    with pytest.raises(ReaderFormatError, match="TiffData"):
        _header(tmp_path / "0.tif")


@pytest.mark.parametrize(
    "xml",
    [
        scan_xml().replace('TheC="0"', ""),
        re.sub(r"<TiffData .*?</TiffData>", "", scan_xml()),
        scan_xml().replace("</Image>", '</Image><Image ID="Image:2"/>'),
    ],
)
def test_malformed_ome(tmp_path: Path, xml: str) -> None:
    write_xml(tmp_path / "0.tif", xml)
    with pytest.raises((ReaderFormatError, RasterFormatError)):
        _header(tmp_path / "0.tif")


def test_physical_ifds(tmp_path: Path) -> None:
    path = tmp_path / "0.tif"
    pixels = channel_pixels(SCAN_CHANNELS[0], 0)
    with tifffile.TiffWriter(path, bigtiff=True) as writer:
        writer.write(pixels, description=scan_xml().encode(), metadata=None, subifds=1)
        writer.write(np.zeros((6, 7), dtype=np.uint16), metadata=None, subfiletype=1)
    image = full_resolution(macsima(tmp_path).images["fullres_image"])
    np.testing.assert_array_equal(image.data.compute(), pixels[None])
    with tifffile.TiffWriter(path) as writer:
        writer.write(pixels, description=scan_xml().encode(), metadata=None)
        writer.write(pixels, metadata=None)
    with pytest.raises(ReaderFormatError, match="IFD"):
        _header(tmp_path / "0.tif")
    tifffile.imwrite(path, pixels, description=scan_xml().encode(), metadata=None, extratags=[(274, "H", 1, 3, False)])
    with pytest.raises(ReaderFormatError, match="orientation"):
        _header(tmp_path / "0.tif")


def test_inspection_warnings_and_failures(tmp_path: Path, mocker: MockerFixture) -> None:
    inspect = mocker.spy(_metadata, "inspect_tiff")
    path = tmp_path / "0.tif"
    write_xml(path, scan_xml())
    before = list(warnings.filters)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        macsima(tmp_path)
    inspect.assert_called_once()
    path.write_bytes(b"broken")
    with pytest.raises((ValueError, OSError)) as failure:
        macsima(tmp_path)
    assert "macsima" in str(failure.value.__notes__)
    assert warnings.filters == before


def test_mics_cycle_requires_correct_owner(tmp_path: Path) -> None:
    xml = channel_ome_xml(MICS_CHANNELS[0], profile="MICS", file_name="0.tif", index=0)
    swapped = (
        xml.replace('K="Cycle"', 'K="wrong"')
        .replace('K="MICS cycle ID"', 'K="Cycle"')
        .replace('K="wrong"', 'K="MICS cycle ID"')
    )
    write_xml(tmp_path / "0.tif", swapped)
    with pytest.raises(ReaderFormatError, match="one acquisition cycle"):
        _header(tmp_path / "0.tif")


def test_absent_optional_owners_and_local_counter(tmp_path: Path) -> None:
    xml = re.sub(r"<Plate .*?</Plate>|<Screen .*?</Screen>|<Instrument .*?</Instrument>|<Plane [^>]+/>", "", scan_xml())
    xml = xml.replace("{72175bdd-a242-40fc-a960-0f991dd761fc}", "Experiment:0")
    write_xml(tmp_path / "0.tif", xml)
    result = macsima(tmp_path)
    image = json_object(result.attrs, "spatialdata_io", "elements", "fullres_image")
    (channel,) = json_records(image["channels"])
    assert channel["name"] == "CD3"
    source = json_object(channel, "source")
    assert source["well"] is None
    assert source["software"] is None


def test_rejects_oversize_description(tmp_path: Path) -> None:
    xml = scan_xml().replace("</OME>", "<!--" + "x" * (2**20) + "--></OME>")
    write_xml(tmp_path / "0.tif", xml)
    with pytest.raises(RasterFormatError, match="ImageDescription"):
        _header(tmp_path / "0.tif")


def test_float_plane_uses_ome_precision(tmp_path: Path) -> None:
    path = tmp_path / "0.tif"
    xml = scan_xml().replace('Type="uint16"', 'Type="float"')
    pixels = channel_pixels(SCAN_CHANNELS[0], 0).astype(np.float32) / 7
    tifffile.imwrite(path, pixels, description=xml.encode(), metadata=None)
    image = full_resolution(macsima(tmp_path).images["fullres_image"])
    np.testing.assert_array_equal(image.data.compute(), pixels[None], strict=True)
    tifffile.imwrite(path, pixels, description=xml.replace('Type="float"', 'Type="double"').encode(), metadata=None)
    with pytest.raises(ReaderFormatError, match="double"):
        macsima(tmp_path)
