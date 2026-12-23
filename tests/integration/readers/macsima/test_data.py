"""Downloaded OMAP-10 (MACSiQView 0.x) and OMAP-23 (1.x) exports."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import tifffile
from spatialdata.models import get_channel_names
from spatialdata.transformations import Scale, get_transformation

from spatialdata_io.readers.macsima import macsima
from tests._assertions import json_object, json_records
from tests.integration.readers.macsima._fixtures import full_resolution

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from spatialdata import SpatialData
    from xarray import DataArray

_OMAP10_FILES = (
    "C-001_S-000_S_APC_R-01_W-C-1_ROI-01_A-CD15_C-VIMC6.tif",
    "C-001_S-000_S_DAPI_R-01_W-C-1_ROI-01_A-DAPI.tif",
    "C-002_S-000_S_FITC_R-01_W-C-1_ROI-01_A-Bcl2_C-REA872.tif",
    "C-002_S-000_S_PE_R-01_W-C-1_ROI-01_A-CD1c_C-REA694.tif",
)
_OMAP23_FILES = (
    "C-001_S-000_S_APC_R-01_W-D01_ROI-01_A-CD3_C-REA1151.tif",
    "C-001_S-000_S_DAPI_R-01_W-D01_ROI-01_A-DAPI.tif",
    "C-002_S-000_S_PE_R-01_W-D01_ROI-01_A-CD279_C-REA1165.tif",
    "C-004_S-000_S_FITC_R-01_W-D01_ROI-01_A-CD66b_C-REA306.tif",
    "C-015_S-000_B_DAPI_R-01_W-D01_ROI-01_A-DAPI.tif",
)
_LABELS = {
    "macsima_omap10": ["CD15", "DAPI", "Bcl 2", "CD1c"],
    "macsima_omap23": ["CD3", "DAPI", "CD279", "CD66b", "DAPI_background"],
}
_FILES = {"macsima_omap10": _OMAP10_FILES, "macsima_omap23": _OMAP23_FILES}
_SOFTWARE = {"macsima_omap10": "v0.15.3", "macsima_omap23": "1.1.1"}
_FORMATS = {"macsima_omap10": None, "macsima_omap23": "v1.1"}


def _image(result: SpatialData, name: str) -> DataArray:
    return full_resolution(result.images[name])


class TestMacsimaData:
    """Check independent expectations for the two released annotation profiles."""

    @pytest.mark.parametrize("dataset", ["macsima_omap10", "macsima_omap23"])
    def test_exact_metadata_pixels_and_physical_frame(
        self, dataset: str, require_test_dataset: Callable[[str], Path]
    ) -> None:
        root = require_test_dataset(dataset)

        result = macsima(root)

        name = root.name
        image = _image(result, "fullres_image")
        expected = np.stack([tifffile.imread(root / file) for file in _FILES[dataset]])
        np.testing.assert_array_equal(image.data.compute(), expected)
        assert get_channel_names(result.images["fullres_image"]) == _LABELS[dataset]
        transformation = get_transformation(result.images["fullres_image"], to_coordinate_system="global")
        assert isinstance(transformation, Scale)
        np.testing.assert_array_equal(transformation.scale, [17.0, 17.0])
        assert not result.tables
        mics = dataset == "macsima_omap10"
        metadata = json_object(result.attrs, "spatialdata_io")
        assert metadata.get("format_version") == _FORMATS[dataset]
        region = json_object(metadata, "acquisitions", "region_001")
        assert region["spacing_xy_um"] == [17.0, 17.0]
        assert region["source"] == {
            "folder": name,
            "profile": "MICS cycle type" if mics else "ScanType",
            "well": "C-1" if mics else "D01",
            "roi_id": "1",
        }
        channels = json_records(json_object(metadata, "elements", "fullres_image")["channels"])
        assert [c["name"] for c in channels] == _LABELS[dataset]
        assert [c["marker"] for c in channels] == (
            _LABELS[dataset] if mics else ["CD3", "DAPI", "CD279", "CD66b", "DAPI"]
        )
        assert [c["image_type"] for c in channels] == (["stain"] * 4 if mics else ["stain"] * 4 + ["bleach"])
        assert [c["exposure_ms"] for c in channels] == (
            [2304, 40, 96, 144] if mics else [1212.52, 51, 322.12, 856.68, 51]
        )
        assert [c["fluorophore"] for c in channels] == (
            ["APC", "DAPI", "FITC", "PE"] if mics else ["APC", "DAPI", "PE", "FITC", "DAPI"]
        )
        assert [c["clone"] for c in channels] == (
            ["VIMC6", None, "REA872", "REA694"] if mics else ["REA1151", None, "REA1165", "REA306", None]
        )
        sources = [json_object(c, "source") for c in channels]
        assert [s["cycle"] for s in sources] == (["1", "1", "2", "2"] if mics else ["1", "1", "2", "4", "15"])
        for source, file in zip(sources, _FILES[dataset], strict=True):
            with tifffile.TiffFile(root / file) as tif:
                xml = tif.ome_metadata
                assert xml is not None
                document = ET.fromstring(xml)  # noqa: S314 - Published, checksum-verified test data.
            assert source["file_uuid"] == document.get("UUID")
            assert source["software"] == _SOFTWARE[dataset]
            assert source["metadata_version"] == _FORMATS[dataset]
            assert source["preprocessor"] == ("MACSiQView" if mics else "QiPreprocessor")
            assert source["preprocessor_version"] == ("1.1.1 (git revision: v1.1.0-71-g55729a352)" if mics else "1.3.2")

    def test_renamed_release(self, tmp_path: Path, require_test_dataset: Callable[[str], Path]) -> None:
        source = require_test_dataset("macsima_omap23") / _OMAP23_FILES[0]
        shutil.copyfile(source, tmp_path / "renamed.tif")
        image = _image(macsima(tmp_path), "fullres_image")
        assert image.c.to_numpy().tolist() == ["CD3"]
        np.testing.assert_array_equal(image.data[0].compute(), tifffile.imread(source))
