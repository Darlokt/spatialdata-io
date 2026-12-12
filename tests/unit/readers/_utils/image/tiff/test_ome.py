"""Source channel identity must survive XML normalization."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

import pytest

from spatialdata_io.readers._utils.errors import RasterFormatError
from spatialdata_io.readers._utils.image.tiff._ome import _member_uuid, parse_ome_xml


def _document(second: str, version: str = "2016-06") -> str:
    images = "".join(
        f'<Image ID="Image:{i}"><Pixels ID="Pixels:{i}" DimensionOrder="XYZCT" Type="uint8" '
        f'SizeX="4" SizeY="3" SizeZ="1" SizeC="1" SizeT="1"><Channel {channel} Name="marker{i}"/>'
        f'<TiffData IFD="{i}"/></Pixels></Image>'
        for i, channel in enumerate(('ID="Channel:unique"', second))
    )
    return f'<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/{version}">{images}</OME>'


@pytest.mark.parametrize("second", ["", 'ID="bad"', 'ID="Channel:unique"'])
def test_channel_identity_precedes_model_repair(second: str) -> None:
    for _ in range(2):
        with pytest.raises(RasterFormatError, match="OME Channel ID"):
            parse_ome_xml(Path("markers.ome.tif"), _document(second))


@pytest.mark.parametrize("version", ["2015-01", "2016-06"])
def test_accepts_lsid_in_normalized_xml(version: str) -> None:
    identifier = "urn:lsid:example.org:Channel:marker-2"
    if version == "2015-01" and find_spec("lxml") is None:
        with pytest.raises(RasterFormatError, match="Cannot parse OME") as caught:
            parse_ome_xml(Path("markers.ome.tif"), _document(f'ID="{identifier}"', version))
        assert isinstance(caught.value.__cause__, ImportError)
        return
    ome = parse_ome_xml(Path("markers.ome.tif"), _document(f'ID="{identifier}"', version))
    assert ome is not None
    assert ome.images[1].pixels.channels[0].id == identifier


@pytest.mark.parametrize("xml", ["<OME>", "<!DOCTYPE OME><OME/>"])
def test_invalid_member_declaration_has_source_context(xml: str) -> None:
    with pytest.raises(RasterFormatError, match=r"peer.ome.tif"):
        _member_uuid(Path("peer.ome.tif"), xml)
