"""Downloaded OMAP-10 (MACSiQView 0.x) and OMAP-23 (1.x) exports."""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
import pytest
import tifffile
from spatialdata.models import get_channel_names
from spatialdata.transformations import Scale, get_transformation

from spatialdata_io.readers.macsima import macsima
from tests._assertions import json_object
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
_EXPECTED = {
    "macsima_omap10": pd.DataFrame(
        {
            "marker": ["CD15", "DAPI", "Bcl 2", "CD1c"],
            "cycle": [1, 1, 2, 2],
            "image_type": ["stain"] * 4,
            "well": ["C-1"] * 4,
            "roi_id": [1] * 4,
            "fluorophore": ["APC", "DAPI", "FITC", "PE"],
            "clone": ["VIMC6", pd.NA, "REA872", "REA694"],
            "exposure_ms": [2304.0, 40.0, 96.0, 144.0],
        },
        index=["CD15", "DAPI", "Bcl 2", "CD1c"],
    ),
    "macsima_omap23": pd.DataFrame(
        {
            "marker": ["CD3", "DAPI", "CD279", "CD66b", "DAPI"],
            "cycle": [1, 1, 2, 4, 15],
            "image_type": ["stain", "stain", "stain", "stain", "bleach"],
            "well": ["D01"] * 5,
            "roi_id": [1] * 5,
            "fluorophore": ["APC", "DAPI", "PE", "FITC", "DAPI"],
            "clone": ["REA1151", pd.NA, "REA1165", "REA306", pd.NA],
            "exposure_ms": [1212.52, 51.0, 322.12, 856.68, 51.0],
        },
        index=["CD3", "DAPI", "CD279", "CD66b", "DAPI_background"],
    ),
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
        assert get_channel_names(result.images["fullres_image"]) == _EXPECTED[dataset].index.tolist()
        transformation = get_transformation(result.images["fullres_image"], to_coordinate_system="global")
        assert isinstance(transformation, Scale)
        np.testing.assert_array_equal(transformation.scale, [17.0, 17.0])
        table = result.tables["channel_table"]
        assert isinstance(table.var, pd.DataFrame)
        pd.testing.assert_frame_equal(table.var, _EXPECTED[dataset], check_dtype=False, check_index_type=False)
        format_version = _FORMATS[dataset]
        assert json_object(result.attrs, "spatialdata_io").get("format_version") == format_version
        metadata = json_object(result.attrs, "macsima", "regions", "region_001")
        assert metadata["folder"] == name
        assert metadata["software_versions"] == [_SOFTWARE[dataset]]
        assert metadata["format_versions"] == ([format_version] if format_version else [])
        assert metadata["preprocessors"] == (["MACSiQView"] if dataset == "macsima_omap10" else ["QiPreprocessor"])
        sources = []
        for label, file in zip(_EXPECTED[dataset].index, _FILES[dataset], strict=True):
            with tifffile.TiffFile(root / file) as tif:
                xml = tif.ome_metadata
                assert xml is not None
                document = ET.fromstring(xml)  # noqa: S314 - Published, checksum-verified test data.
                sources.append({"name": label, "file_uuid": document.get("UUID")})
        assert metadata["products"] == {key: {"channels": sources} for key in ("fullres_image", "channel_table")}

    def test_renamed_release(self, tmp_path: Path, require_test_dataset: Callable[[str], Path]) -> None:
        source = require_test_dataset("macsima_omap23") / _OMAP23_FILES[0]
        shutil.copyfile(source, tmp_path / "renamed.tif")
        image = _image(macsima(tmp_path), "fullres_image")
        assert image.c.to_numpy().tolist() == ["CD3"]
        np.testing.assert_array_equal(image.data[0].compute(), tifffile.imread(source))
