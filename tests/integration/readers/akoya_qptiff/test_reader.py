"""Synthetic public workflows for every supported QPI family."""

from __future__ import annotations

import json
import subprocess
import sys
from typing import TYPE_CHECKING

import dask.array as da
import numpy as np
import pytest
import tifffile
from cloudpickle import dumps, loads
from spatialdata import read_zarr
from spatialdata.models import get_channel_names
from spatialdata.transformations import Affine, Identity, Scale, get_transformation
from xarray import DataArray, DataTree

from spatialdata_io import akoya_qptiff
from spatialdata_io._cli import cli
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.image.tiff import read as tiff_dask
from tests._assertions import json_object, json_records
from tests.integration._coordinates import before_and_after, check_grid
from tests.integration._elements import check_all_products
from tests.integration.readers.akoya_qptiff._fixtures import (
    CIM_PROFILE,
    FUSION_PROFILE,
    OPAL_PROFILE,
    QpiPage,
    write_pages,
    write_qptiff,
)

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner
    from pytest_mock import MockerFixture

    from tests.integration._docstrings import RunDocstring


class TestAkoyaQptiff:
    @pytest.mark.parametrize(
        ("software", "profile", "generation", "dtype", "rgb", "filename"),
        [
            ("Fusion 1.0.5", FUSION_PROFILE, "fusion1", "uint8", False, "Tonsil_Scan1.qptiff"),
            ("Fusion 2.3.1", FUSION_PROFILE, "fusion2", "uint16", False, "Tonsil_Scan1.qptiff"),
            ("Fusion 12.4.0", FUSION_PROFILE, "fusion12", "uint16", False, "Tonsil_Scan1.qptiff"),
            ("Fusion 2.3.1", OPAL_PROFILE, "fusion2", "uint8", False, "Tonsil_Scan1.qptiff"),
            ("CODEX Instrument Manager", CIM_PROFILE, "cim_qptiff", "uint16", False, "Tonsil_Scan1.qptiff"),
            ("VectraPolaris 1.1", None, "qpi_other", "uint8", True, "Tonsil_Scan1.qptiff"),
            ("PhenoImager HT 2.2", OPAL_PROFILE, "qpi_other", "uint16", False, "Tonsil_Scan1.qptiff"),
            ("inForm 2.2.1", None, "qpi_other", "float32", False, "Tonsil_Scan1.tif"),
        ],
        ids=[
            "fusion1",
            "fusion2",
            "future-fusion",
            "fusion-opal",
            "cim",
            "vectra-rgb",
            "phenoimager-fl",
            "inform-components",
        ],
    )
    def test_full_resolution_workflow(  # noqa: PLR0913 - each parameter names a source format fact.
        self,
        tmp_path: Path,
        *,
        software: str,
        profile: str | None,
        generation: str,
        dtype: str,
        rgb: bool,
        filename: str,
    ) -> None:
        source = tmp_path / filename
        expected = write_qptiff(source, software=software, scan_profile=profile, dtype=dtype, rgb=rgb)
        result = akoya_qptiff(source, chunks=(1, 16, 16), scale_factors=())
        assert list(result.images) == ["fullres_image"]
        assert not result.labels
        assert not result.shapes
        assert not result.tables
        assert not result.points
        image = result.images["fullres_image"]
        assert isinstance(image, DataArray)
        assert image.dims == ("c", "y", "x")
        assert image.dtype == expected.dtype
        assert get_channel_names(image) == (["r", "g", "b"] if rgb else ["DAPI", "CD3"])
        np.testing.assert_array_equal(image.data.compute(), expected)
        assert get_transformation(image, get_all=True) == {"global": Scale([0.5, 0.5], axes=("x", "y"))}
        assert "akoya" not in result.attrs
        provenance = json_object(result.attrs, "spatialdata_io")
        assert provenance["reader"] == "akoya_qptiff"
        assert "format_version" not in provenance
        product = json_object(provenance, "elements", "fullres_image")
        assert product["acquisition_id"] == "region_001"
        scan = json_object(product, "source")
        assert scan["generation"] == generation
        assert scan["acquisition_software"] == software
        assert scan["description_version"] == "5"
        acquisition = json_object(provenance, "acquisitions", "region_001")
        assert acquisition["spacing_xy_um"] == [0.5, 0.5]
        assert acquisition["slide_id"] == "sample"
        assert json_object(acquisition, "source") == {
            "scan_stem": "Tonsil_Scan1",
            "reference_encoding": "component" if filename.endswith(".tif") else "ordinary",
            "shape_yx": [32, 48],
        }
        channels = json_records(product["channels"])
        assert [ch["name"] for ch in channels] == get_channel_names(image)
        assert [json_object(ch, "source")["page_index"] for ch in channels] == ([0, 0, 0] if rgb else [0, 3])
        if rgb:
            assert [json_object(ch, "source")["sample"] for ch in channels] == ["r", "g", "b"]
            assert all("marker" not in ch for ch in channels)

    def test_rejects_override_with_incorrect_length(self, tmp_path: Path) -> None:
        path = tmp_path / "channels.qptiff"
        write_qptiff(path, markers=("CD3",))
        with pytest.raises(ValueError, match="has 2 entries"):
            akoya_qptiff(path, channel_names=("first", "second"))

    def test_bands_and_display_overrides_are_not_markers(self, tmp_path: Path) -> None:
        bands = ["Band 01", "Band 01", "Band 01 (2)"]
        path = tmp_path / "bands.qptiff"
        expected = write_qptiff(path, markers=(None, None, None), names=bands)
        (tmp_path / "bands.channels.csv").write_text("Marker\nBand 01\nBand 01 (2)\n")
        names = ["Red", "Green", "Blue"]
        result = akoya_qptiff(path, channel_names=names)
        names.clear()
        for data in before_and_after(result, tmp_path / "bands.zarr"):
            image = data.images["fullres_image"]
            np.testing.assert_array_equal(image.values, expected, strict=True)
            record = json_object(data.attrs, "spatialdata_io")
            assert (
                json_object(record, "acquisitions", "region_001", "source", "channels_csv")["matching_marker_count"]
                == 2
            )
            channels = json_records(json_object(record, "elements", "fullres_image")["channels"])
            assert [ch["name"] for ch in channels] == get_channel_names(image) == ["Red", "Green", "Blue"]
            assert [ch["source_name"] for ch in channels] == bands
            assert [ch["channel_id"] for ch in channels] == ["Band 01", "Band 01 (3)", "Band 01 (2)"]
            assert all("marker" not in ch for ch in channels)

    def test_profile_can_identify_a_band_without_a_page_biomarker(self, tmp_path: Path) -> None:
        path = tmp_path / "profile.qptiff"
        profile = json.dumps(
            {"experimentDescription": {"wells": [{"items": [{"markerName": "F4/80", "clone": "A1"}]}]}}
        )
        write_qptiff(path, markers=(None,), names=("F4-80",), scan_profile=profile)
        result = akoya_qptiff(path)
        image = json_object(result.attrs, "spatialdata_io", "elements", "fullres_image")
        (channel,) = json_records(image["channels"])
        assert channel["source_name"] == "F4-80"
        assert channel["marker"] == "F4/80"
        assert channel["clone"] == "A1"
        write_qptiff(path, markers=("F4-80",), scan_profile=profile)
        image = json_object(akoya_qptiff(path).attrs, "spatialdata_io", "elements", "fullres_image")
        (channel,) = json_records(image["channels"])
        assert channel["marker"] == "F4-80"
        assert json_object(channel, "source")["profile_marker"] == "F4/80"

    def test_rgb_with_and_without_page_annotations(self, tmp_path: Path) -> None:
        pixels = np.zeros((16, 16, 3), dtype=np.uint8)
        write_pages(tmp_path / "A.qptiff", [QpiPage(pixels)])
        write_pages(tmp_path / "B.qptiff", [QpiPage(pixels, name="Brightfield")])
        with pytest.warns(UserWarning, match="stage positions"):
            data = akoya_qptiff(tmp_path, channel_names=("Red", "Green", "Blue"))
        for result in before_and_after(data, tmp_path / "rgb.zarr"):
            elements = json_object(result.attrs, "spatialdata_io", "elements")
            assert "channels" not in json_object(elements, "region_001_fullres_image")
            channels = json_records(json_object(elements, "region_002_fullres_image")["channels"])
            assert [ch["name"] for ch in channels] == ["Red", "Green", "Blue"]
            assert [json_object(ch, "source")["sample"] for ch in channels] == ["r", "g", "b"]
            assert all(ch["source_name"] == "Brightfield" and "marker" not in ch for ch in channels)

    @pytest.mark.parametrize(("compression", "tile"), [("deflate", (16, 16)), (None, None)])
    def test_lazy_selection_and_graph_serialization(
        self, tmp_path: Path, mocker: MockerFixture, compression: str | None, tile: tuple[int, int] | None
    ) -> None:
        path = tmp_path / "tiled.qptiff"
        expected = write_qptiff(path, shape=(64, 96), compression=compression, tile=tile)
        mocker.patch.object(tiff_dask, "STRIP_BAND_BYTES", 16 * 96 * expected.dtype.itemsize)
        reads = mocker.spy(tiff_dask, "_read_tiff_selection")
        image = akoya_qptiff(path, chunks=(1, 16, 16), scale_factors=()).images["fullres_image"]
        assert isinstance(image, DataArray)
        assert isinstance(image.data, da.Array)
        assert image.data.chunks == ((1, 1), (16,) * 4, (16,) * 6)
        assert reads.call_count == 0
        graph = loads(dumps(image.data))
        np.testing.assert_array_equal(graph[1:, 34:36, 68:71].compute(), expected[1:, 34:36, 68:71])
        assert reads.call_count == 1

    @pytest.mark.parametrize("suffix", [".channels.csv", "_channels.csv", "-channels.csv"])
    def test_panel_beside_cell_export(self, tmp_path: Path, suffix: str) -> None:
        write_qptiff(tmp_path / "Sample_reg001.qptiff", software="CODEX Instrument Manager", scan_profile=CIM_PROFILE)
        (tmp_path / f"Sample_reg001{suffix}").write_text("Marker\nCD3\nDAPI\n")
        (tmp_path / "Sample_reg001_compensated.csv").write_text("invalid cell export")

        result = akoya_qptiff(tmp_path)

        assert not result.tables
        assert get_channel_names(result.images["fullres_image"]) == ["DAPI", "CD3"]
        scan = json_object(result.attrs, "spatialdata_io", "acquisitions", "region_001", "source")
        assert scan["channels_csv"] == {"marker_count": 2, "matching_marker_count": 2}

    def test_hubmap_sidecars_and_round_trip(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw" / "images"
        (raw / "phenocycler").mkdir(parents=True)
        (raw / "phenocycler" / "intermediate.qptiff").touch()
        (raw / "throwaway.raw.qptiff").touch()
        (tmp_path / ".hidden").mkdir()
        (tmp_path / ".hidden" / "hidden.qptiff").touch()
        (tmp_path / "external.zarr").mkdir()
        (tmp_path / "external.zarr" / "stray.qptiff").touch()
        processed = tmp_path / "lab_processed" / "images"
        processed.mkdir(parents=True)
        (processed / "Slide_Scan1.qptiff.CHANNELS.CSV").write_text("Marker,Note\nDAPI,foo\nCD3,/private/token\n")
        (raw / "Slide_Scan1.xpd").write_text(
            json.dumps(
                {
                    "formatVersion": 2,
                    "wells": [{"items": [{"markerName": "DAPI"}, {"markerName": "CD3"}]}],
                    "token": "/private/key",
                }
            ),
            encoding="utf-8-sig",
        )
        expected = write_qptiff(raw / "Slide_Scan1.qptiff", scan_profile=FUSION_PROFILE)
        result = akoya_qptiff(tmp_path, scale_factors=(2,), channel_names=("Nuclei", "T cells"))
        image = result.images["fullres_image"]
        assert isinstance(image, DataTree)
        assert list(image.children) == ["scale0", "scale1"]
        assert list(image["scale0"].data_vars) == ["image"]
        assert image["scale1"]["image"].shape == (2, 16, 24)
        attrs = json_object(result.attrs, "spatialdata_io", "acquisitions", "region_001", "source")
        assert attrs["channels_csv"] == {"marker_count": 2, "matching_marker_count": 2}
        assert attrs["xpd"] == {"marker_count": 2, "matching_marker_count": 2, "cycle_count": 1, "format_version": 2}
        product = json_object(result.attrs, "spatialdata_io", "elements", "fullres_image")
        first = json_records(product["channels"])[0]
        assert first["source_name"] == first["marker"] == "DAPI"
        assert first["name"] == "Nuclei"
        assert json_object(first, "source")["profile_cycle"] == "1"
        assert "/private/" not in json.dumps(result.attrs)
        assert "private-host" not in json.dumps(result.attrs)
        assert str(tmp_path) not in json.dumps(result.attrs)

        dest = tmp_path / "image.zarr"
        result.write(dest)
        reread = read_zarr(dest)
        assert reread.attrs == result.attrs
        tree = reread.images["fullres_image"]
        assert isinstance(tree, DataTree)
        np.testing.assert_array_equal(tree["scale0"]["image"].data.compute(), expected)

        explicit = akoya_qptiff(raw / "Slide_Scan1.qptiff")
        assert "channels_csv" not in json_object(
            explicit.attrs, "spatialdata_io", "acquisitions", "region_001", "source"
        )

    def test_extended_range_and_physical_region_placement(self, tmp_path: Path) -> None:
        first = tmp_path / "A_Scan1.qptiff"
        second = tmp_path / "B_Scan1.qptiff"
        extended = tmp_path / "A_Scan1.er.qptiff"
        normal = write_qptiff(
            first, dtype="uint8", stage_position=(1.0, 2.0), scan_id="00000000-0000-0000-0000-000000000001"
        )
        high = write_qptiff(
            extended, dtype="uint16", stage_position=(1.0, 2.0), scan_id="00000000-0000-0000-0000-000000000002"
        )
        write_qptiff(second, stage_position=(1.02, 2.01), resolution=(40000, 40000))
        result = akoya_qptiff(tmp_path, regions=["B_Scan1", "A_Scan1"])
        assert list(result.images) == ["region_001_fullres_image", "region_002_fullres_image"]
        # Centimetre stage positions anchor the outer corners of the two scans.
        for data in before_and_after(result, tmp_path / "slide.zarr"):
            check_grid(
                data.images["region_001_fullres_image"], "global", first=(10000.25, 20000.25), spacing=(0.5, 0.5)
            )
            check_grid(
                data.images["region_002_fullres_image"], "global", first=(10200.125, 20100.125), spacing=(0.25, 0.25)
            )
        subset = akoya_qptiff(tmp_path, regions=["B_Scan1"])
        check_grid(
            subset.images["region_002_fullres_image"], "global", first=(10200.125, 20100.125), spacing=(0.25, 0.25)
        )
        with pytest.raises(ReaderFormatError, match="incomplete pair"):
            akoya_qptiff(tmp_path, elements=["companion_image"])
        with pytest.raises(ValueError, match="explicit"):
            akoya_qptiff(first, elements=["companion_image"])
        assert akoya_qptiff(first).images["fullres_image"].dtype == np.dtype("uint8")
        pair = akoya_qptiff(extended, elements=["companion_image", "fullres_image"])
        assert list(pair.images) == ["fullres_image", "companion_image"]
        ordinary, preferred = pair.images["companion_image"], pair.images["fullres_image"]
        assert isinstance(ordinary, DataArray)
        assert isinstance(preferred, DataArray)
        np.testing.assert_array_equal(ordinary.data.compute(), normal, strict=True)
        np.testing.assert_array_equal(preferred.data.compute(), high, strict=True)
        for data in before_and_after(pair, tmp_path / "paired.zarr"):
            for image in data.images.values():
                check_grid(image, "global", first=(10000.25, 20000.25), spacing=(0.5, 0.5))
        product = akoya_qptiff(tmp_path, elements=["companion_image"], regions=["A_Scan1"])
        assert list(product.images) == ["region_001_companion_image"]
        metadata = json_object(product.attrs, "spatialdata_io")
        assert list(json_object(metadata, "elements")) == ["region_001_companion_image"]
        assert json_object(metadata, "elements", "region_001_companion_image")["acquisition_id"] == "region_001"
        reference = json_object(metadata, "acquisitions", "region_001", "source", "reference")
        assert reference["description_version"] == "5"

    def test_unrelated_and_uncalibrated_frames(self, tmp_path: Path) -> None:
        write_qptiff(tmp_path / "A.qptiff", slide_id="A")
        write_qptiff(
            tmp_path / "B.qptiff", slide_id="B", resolution_unit="INCH", resolution=(96.0, 96.0), stage_position=(1, 2)
        )
        data = akoya_qptiff(tmp_path)
        for result in before_and_after(data, tmp_path / "independent.zarr"):
            calibrated = result.images["region_001_fullres_image"]
            pixels = result.images["region_002_fullres_image"]
            assert set(get_transformation(calibrated, get_all=True)) == {"region_001_um"}
            assert set(get_transformation(pixels, get_all=True)) == {"region_002_pixels"}
            check_grid(calibrated, "region_001_um", first=(0.25, 0.25), spacing=(0.5, 0.5))
            check_grid(pixels, "region_002_pixels", first=(0.5, 0.5), spacing=(1, 1))
        with pytest.warns(UserWarning, match="akoya_qptiff.*QPTIFF spacing.*image_pixels"):
            single = akoya_qptiff(tmp_path, regions=["B"])
        assert get_transformation(single.images["region_002_fullres_image"], get_all=True) == {
            "image_pixels": Identity()
        }

    def test_nominal_calibration_and_quantitative_fields(self, tmp_path: Path) -> None:
        values = np.full((16, 16), -0.4, dtype=np.float32)
        source = tmp_path / "component.tif"
        write_pages(
            source,
            [
                QpiPage(
                    values,
                    name="Alexa 594",
                    scan_profile=OPAL_PROFILE,
                    resolution=(96.0, 96.0),
                    resolution_unit="INCH",
                    minimum=-0.4,
                    maximum=10.1,
                    extra_xml=(
                        "<ExposureTime>2000</ExposureTime><ExposureTimeArray>1, 2</ExposureTimeArray>"
                        "<SignalUnits>33</SignalUnits><ScaleFactor>4.2</ScaleFactor>"
                        "<NormalizedUnitsFactor>0.75</NormalizedUnitsFactor><ImagingCycle>0</ImagingCycle>"
                        "<IsUnmixedComponent>True</IsUnmixedComponent><Color>255, 128, 0</Color>"
                        "<AutofluorescenceSubtracted>false</AutofluorescenceSubtracted>"
                        "<CameraSettings><Gain>2.5</Gain><Binning>2</Binning><BitDepth>14</BitDepth>"
                        "<OffsetCounts>0</OffsetCounts></CameraSettings>"
                    ),
                ),
            ],
            software="inForm",
        )
        result = akoya_qptiff(source)
        im = result.images["fullres_image"]
        assert isinstance(im, DataArray)
        np.testing.assert_array_equal(im.data.compute(), values[None])
        metadata = json_object(result.attrs, "spatialdata_io")
        assert "spacing_xy_um" not in json_object(metadata, "acquisitions", "region_001")
        scan = json_object(metadata, "elements", "fullres_image")
        assert json_object(scan, "source")["nominal_pixel_size_um"] == 0.5
        channel = json_object(json_records(scan["channels"])[0], "source")
        assert channel["sample_min"] == pytest.approx(-0.4)
        assert channel["sample_max"] == pytest.approx(10.1)
        assert channel["exposure_us"] == 2000
        assert channel["exposure_times_us"] == [1, 2]
        assert channel["signal_units_code"] == 33
        assert channel["scale_factor"] == 4.2
        assert channel["normalized_units_factor"] == 0.75
        assert channel["imaging_cycle_zero_based"] == "0"
        assert channel["autofluorescence_subtracted"] is False
        assert channel["is_unmixed_component"] is True
        assert channel["color_rgb"] == [255, 128, 0]
        assert channel["camera_gain"] == 2.5
        assert channel["camera_binning"] == 2
        assert channel["camera_bit_depth"] == 14
        assert channel["camera_offset_counts"] == 0

    @pytest.mark.parametrize("version", ["6", None])
    def test_mixed_versions_and_portable_fields(self, tmp_path: Path, version: str | None) -> None:
        path = tmp_path / "mixed.qptiff"
        pixels = np.ones((16, 16), dtype="uint16")
        profile = json.dumps(
            {"experimentDescription": {"wells": [{"items": [{"markerName": "channel_0", "clone": "spurious"}]}]}}
        )
        declaration = f"<DescriptionVersion>{version}</DescriptionVersion>" if version else ""
        second = (
            f"<PerkinElmer-QPI-ImageDescription>{declaration}"
            "<ImageType>FullResolution</ImageType><Biomarker>F4/80</Biomarker></PerkinElmer-QPI-ImageDescription>"
        )
        first = QpiPage(pixels, name="../secret", scan_profile=profile)
        write_pages(path, [first, QpiPage(pixels, description=second)], software="https://example.test/secret")
        result = akoya_qptiff(path)
        assert "format_version" not in json_object(result.attrs, "spatialdata_io")
        store = tmp_path / "safe.zarr"
        result.write(store)
        reopened = read_zarr(store)
        assert get_channel_names(reopened.images["fullres_image"]) == ["channel_0", "F4/80"]
        info = json_object(reopened.attrs, "spatialdata_io")
        assert "format_version" not in info
        product = json_object(info, "elements", "fullres_image")
        assert json_object(product, "source")["page_versions"] == ["5", version]
        first_record = json_records(product["channels"])[0]
        assert "source_name" not in first_record
        assert "marker" not in first_record
        assert "spurious" not in json.dumps(info)
        assert "secret" not in json.dumps(info)
        other = second.replace("<ImageType>", "<AcquisitionSoftware>Fusion 1.0</AcquisitionSoftware><ImageType>")
        write_pages(path, [first, QpiPage(pixels, description=other)])
        with pytest.raises(ReaderFormatError, match="conflicting acquisition generations"):
            akoya_qptiff(path)

    def test_invalid_companion_is_not_registered(self, tmp_path: Path) -> None:
        write_qptiff(tmp_path / "sample.qptiff", dtype="uint8", stage_position=(1.0, 0.0))
        write_qptiff(tmp_path / "sample.er.qptiff", stage_position=(1.1, 0.0))
        assert list(akoya_qptiff(tmp_path).images) == ["fullres_image"]
        with pytest.raises(ReaderFormatError, match="stage position"):
            akoya_qptiff(tmp_path, elements=["companion_image"])

    def test_distinct_fusion_generations_cannot_be_bit_depth_variants(self, tmp_path: Path) -> None:
        write_qptiff(tmp_path / "sample.qptiff", dtype="uint8", software="Fusion 14.2")
        write_qptiff(tmp_path / "sample.er.qptiff", dtype="uint16", software="Fusion 12.8")
        with pytest.raises(ReaderFormatError, match="generation"):
            akoya_qptiff(tmp_path, elements=["companion_image"])

    def test_region_selection_defers_path_validation(self, tmp_path: Path) -> None:
        write_qptiff(tmp_path / "selected.er.qptiff")
        (tmp_path / "selected.qptiff").mkdir()
        (tmp_path / "other.qptiff").symlink_to(tmp_path / "missing")

        chosen = akoya_qptiff(tmp_path, regions=["selected"])
        assert list(chosen.images) == ["region_002_fullres_image"]
        with pytest.raises(IsADirectoryError) as caught:
            akoya_qptiff(tmp_path, regions=["selected"], elements=["companion_image"])
        assert caught.value.filename == str(tmp_path / "selected.qptiff")
        with pytest.raises(FileNotFoundError) as caught:
            akoya_qptiff(tmp_path, regions=["other"])
        assert caught.value.filename == str(tmp_path / "other.qptiff")

    def test_mask_cannot_replace_the_preferred_reference(self, tmp_path: Path) -> None:
        high = tmp_path / "B.er.qptiff"
        write_qptiff(high)
        write_qptiff(tmp_path / "B.qptiff", dtype="uint8")
        (tmp_path / "mask.tif").symlink_to(high)
        assert next(iter(akoya_qptiff(tmp_path).images.values())).dtype == np.dtype("uint16")
        with pytest.raises(ValueError, match="same file"):
            akoya_qptiff(tmp_path, elements=["fullres_image", "instance_labels"], label_files={"B": "mask.tif"})

    def test_masks_require_readable_grids(self, tmp_path: Path) -> None:
        reference = tmp_path / "A.qptiff"
        mask = tmp_path / "mask.tif"
        tifffile.imwrite(mask, np.zeros((32, 48), dtype=np.uint16))
        write_pages(reference, [QpiPage(np.zeros((32, 48), dtype=np.uint16), description="<bad")])
        with pytest.raises(ReaderFormatError, match="malformed ImageDescription"):
            akoya_qptiff(tmp_path, elements=["instance_labels"], label_files={"A": mask})
        with pytest.raises(ValueError, match="same file"):
            akoya_qptiff(tmp_path, elements=["instance_labels"], label_files={"A": reference})
        write_qptiff(reference, resolution_unit="INCH", resolution=(96, 96))
        result = akoya_qptiff(reference, elements=["instance_labels"], label_files={"A": mask})
        assert get_transformation(result.labels["instance_labels"], get_all=True) == {"image_pixels": Identity()}

    def test_cim_cycle_across_sources(self, tmp_path: Path) -> None:
        high = tmp_path / "S.er.qptiff"
        low = tmp_path / "S.qptiff"
        software = "CODEX Instrument Manager"
        write_qptiff(high, software=software, markers=["CD3"], extra_xml="<ImagingCycle>3</ImagingCycle>")
        write_qptiff(low, software=software, markers=["CD3"], dtype="uint8", scan_profile=CIM_PROFILE)
        with pytest.raises(ReaderFormatError, match="cycle"):
            akoya_qptiff(tmp_path, elements=["companion_image"])
        for profile in (CIM_PROFILE.replace("<Index>1", "<Index>4", 1), None):
            write_qptiff(low, software=software, markers=["CD3"], dtype="uint8", scan_profile=profile)
            result = akoya_qptiff(tmp_path, elements=["companion_image"])
            assert list(result.images) == ["companion_image"]

    def test_channel_ids_segmentation_roles_and_qpi_channel_order(self, tmp_path: Path) -> None:
        raw = tmp_path / "raw" / "images"
        processed = tmp_path / "lab_processed" / "images"
        raw.mkdir(parents=True)
        processed.mkdir(parents=True)
        write_qptiff(raw / "Sample.qptiff", markers=("CD3", "CD3", None))
        (processed / "Sample.qptiff.channels.csv").write_text(
            "channel id,is channel used for nuclei segmentation,"
            "is channel used for cell segmentation,is antibody,notes\n"
            "Channel:0:2,No,Yes,Yes,extra\nChannel:0:1,No,Yes,Yes,extra\n"
            'Channel:0:0,Yes,No,No,"multi\nline"\n'
        )
        (raw / "Sample.xpd").write_text(
            json.dumps({"wells": [{"items": [{"markerName": name} for name in ("CD3", "CD3", "--", "channel_2")]}]})
        )
        with pytest.warns(UserWarning, match="2 distinct markers.*1 match"):
            sdata = akoya_qptiff(tmp_path)
        output = tmp_path / "out.zarr"
        sdata.write(output)
        stored = read_zarr(output)
        assert stored.images["fullres_image"].c.values.tolist() == ["CD3", "CD3 (2)", "channel_2"]
        assert json_object(stored.attrs, "spatialdata_io", "acquisitions", "region_001", "source", "channels_csv")[
            "annotations"
        ] == [
            {
                "channel id": "Channel:0:2",
                "is channel used for nuclei segmentation": False,
                "is channel used for cell segmentation": True,
                "is antibody": True,
            },
            {
                "channel id": "Channel:0:1",
                "is channel used for nuclei segmentation": False,
                "is channel used for cell segmentation": True,
                "is antibody": True,
            },
            {
                "channel id": "Channel:0:0",
                "is channel used for nuclei segmentation": True,
                "is channel used for cell segmentation": False,
                "is antibody": False,
            },
        ]
        assert not stored.labels

    def test_labels_only_skips_unrelated_declarations(self, tmp_path: Path, mocker: MockerFixture) -> None:
        write_qptiff(tmp_path / "Tonsil Scan 2.er.qptiff", stage_position=(1, 2), scan_profile="{bad")
        (tmp_path / "Tonsil Scan 2.qptiff").touch()
        (tmp_path / "Tonsil Scan 2.channels.csv").write_text("wrong")
        (tmp_path / "A.qptiff").touch()
        mask = np.arange(16 * 24, dtype=np.uint64).reshape(16, 24) + 2**40
        tifffile.imwrite(tmp_path / "mask.tif", mask, tile=(16, 16), compression="deflate")
        region = "Tonsil Scan 2"
        xy = ("x", "y")
        affine = Affine(np.array([[-2.0, 0, 48], [0, -2.0, 32], [0, 0, 1.0]]), xy, xy)
        reads = mocker.spy(tiff_dask, "_read_tiff_selection")
        data = akoya_qptiff(
            tmp_path,
            elements=["instance_labels"],
            label_files={region: "mask.tif"},
            labels_to_image={region: affine},
            scale_factors=(),
            chunks=(1, 16, 16),
        )
        key = "region_002_instance_labels"
        assert not data.images
        assert list(data.labels) == [key]
        assert reads.call_count == 0
        labels = data.labels[key]
        assert isinstance(labels, DataArray)
        np.testing.assert_array_equal(loads(dumps(labels.data))[4:7, 18:21].compute(), mask[4:7, 18:21], strict=True)
        assert reads.call_count == 1
        with pytest.raises(ReaderFormatError, match="malformed JSON"):
            akoya_qptiff(tmp_path, regions=[region])
        store = tmp_path / "labels.zarr"
        data.write(store)
        stored = read_zarr(store)
        assert stored.attrs == data.attrs
        info = json_object(stored.attrs, "spatialdata_io")
        assert info["acquisitions"] == {
            "region_002": {
                "source": {
                    "scan_stem": region,
                    "reference_encoding": "extended",
                    "reference": {
                        "generation": "fusion2",
                        "acquisition_software": "Fusion 2.3.1",
                        "description_version": "5",
                    },
                    "shape_yx": [32, 48],
                    "stage_position_um": [10000.0, 20000.0],
                },
                "frame": "global",
                "units": "micrometer",
                "slide_id": "sample",
                "spacing_xy_um": [0.5, 0.5],
            }
        }
        assert info["elements"] == {key: {"acquisition_id": "region_002", "labels_to_image": affine.matrix.tolist()}}
        for result in (data, stored):
            check_grid(result.labels[key], "global", first=(10023.5, 20015.5), spacing=(-1, -1))

    @pytest.mark.cli
    def test_cli_rejects_blank_mask_before_discovery(self, tmp_path: Path, runner: CliRunner) -> None:
        output = tmp_path / "out.zarr"
        result = runner.invoke(
            cli,
            [
                "akoya-qptiff",
                "-i",
                str(tmp_path),
                "-o",
                str(output),
                "--elements",
                "instance_labels",
                "--label-files",
                "A",
                "",
            ],
        )
        assert result.exit_code == 1
        assert "label_files paths must be nonblank" in str(result.exception)
        assert not output.exists()

    @pytest.mark.cli
    def test_cli_pair_and_mask(self, tmp_path: Path) -> None:
        scans = tmp_path / "scans"
        scans.mkdir()
        target = tmp_path / "payload"
        high = write_qptiff(target, stage_position=(1, 2))
        (scans / "Tonsil_Scan1.er.qptiff").symlink_to(target)
        mask = np.arange(16 * 24, dtype=np.uint32).reshape(16, 24)
        tifffile.imwrite(scans / "cells.tif", mask)
        tifffile.imwrite(tmp_path / "cells.tif", np.zeros_like(mask))
        store = tmp_path / "tonsil.zarr"
        args = [
            sys.executable,
            "-m",
            "spatialdata_io",
            "akoya-qptiff",
            "-i",
            "scans",
            "-o",
            "tonsil.zarr",
            "--elements",
            "fullres_image",
            "--elements",
            "companion_image",
            "--elements",
            "instance_labels",
            "--regions",
            "Tonsil_Scan1",
            "--label-files",
            "Tonsil_Scan1",
            "cells.tif",
            "--labels-to-image",
            "Tonsil_Scan1",
            "-2",
            "0",
            "48",
            "0",
            "-2",
            "32",
            "--scale-factors",
            "none",
        ]
        relaxed = [*args, "--path-policy", "relaxed"]
        for command, reason in ((args, "outside"), (relaxed, "incomplete pair")):
            failed = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, check=False)  # noqa: S603 - Fixed local command.
            assert failed.returncode != 0
            assert reason in failed.stderr
            assert not store.exists()
        low = write_qptiff(scans / "Tonsil_Scan1.qptiff", dtype="uint8", stage_position=(1, 2))
        subprocess.run(relaxed, cwd=tmp_path, check=True)  # noqa: S603 - Fixed local command.
        scans.rename(tmp_path / "retired")
        target.unlink()
        data = read_zarr(store)
        assert set(data.images) == {"fullres_image", "companion_image"}
        assert list(data.labels) == ["instance_labels"]
        metadata = json_object(data.attrs, "spatialdata_io")
        products = json_object(metadata, "elements")
        assert set(products) == {"fullres_image", "companion_image", "instance_labels"}
        assert {json_object(products, key)["acquisition_id"] for key in products} == {"region_001"}
        assert json_object(metadata, "acquisitions", "region_001", "source")["scan_stem"] == "Tonsil_Scan1"
        for name, expected in (("fullres_image", high), ("companion_image", low), ("instance_labels", mask)):
            raster = data[name]
            assert isinstance(raster, DataArray)
            np.testing.assert_array_equal(raster.values, expected, strict=True)
        t = get_transformation(data.labels["instance_labels"], "global")
        assert not isinstance(t, dict)
        np.testing.assert_allclose(
            t.to_affine_matrix(("x", "y"), ("x", "y")) @ [5.5, 9.5, 1.0], [10018.5, 20006.5, 1.0]
        )

    @pytest.mark.cli
    def test_cli_regional_pyramids(self, tmp_path: Path, runner: CliRunner) -> None:
        scans = tmp_path / "scans"
        scans.mkdir()
        for region in ("A", "B", "C"):
            write_qptiff(scans / f"{region}.qptiff", stage_position=(1, 2))
        full = np.full((32, 48), 65533, dtype=np.uint16)
        crop = np.arange(80, dtype=np.int32).reshape(8, 10)
        tifffile.imwrite(scans / "full.tif", full)
        tifffile.imwrite(scans / "crop.tif", crop)
        output = tmp_path / "segmented.zarr"
        result = runner.invoke(
            cli,
            [
                "akoya-qptiff",
                "-i",
                str(scans),
                "-o",
                str(output),
                "--elements",
                "fullres_image",
                "--elements",
                "instance_labels",
                "--label-files",
                "B",
                "crop.tif",
                "--label-files",
                "A",
                "full.tif",
                "--labels-to-image",
                "B",
                "2",
                "0",
                "8",
                "0",
                "2",
                "6",
                "--scale-factors",
                "2",
                "--channel-names",
                "Nuclei",
                "--channel-names",
                "T cells",
            ],
        )
        assert result.exit_code == 0, (result.output, result.exception)
        scans.rename(tmp_path / "retired")
        stored = read_zarr(output)
        assert set(stored.labels) == {"region_001_instance_labels", "region_002_instance_labels"}
        assert set(stored.images) == {f"region_{k:03d}_fullres_image" for k in (1, 2, 3)}
        assert get_channel_names(stored.images["region_003_fullres_image"]) == ["Nuclei", "T cells"]
        channels = json_records(
            json_object(stored.attrs, "spatialdata_io", "elements", "region_003_fullres_image")["channels"]
        )
        assert [ch["source_name"] for ch in channels] == ["DAPI", "CD3"]
        for rank, expected, centre in ((1, full, [10000.25, 20000.25, 1]), (2, crop, [10004.5, 20003.5, 1])):
            tree = stored.labels[f"region_{rank:03d}_instance_labels"]
            assert isinstance(tree, DataTree)
            assert set(tree.children) == {"scale0", "scale1"}
            np.testing.assert_array_equal(tree["scale0"]["image"].values, expected, strict=True)
            assert tree["scale1"]["image"].shape == tuple(d // 2 for d in expected.shape)
            transform = get_transformation(tree, "global")
            assert not isinstance(transform, dict)
            np.testing.assert_allclose(transform.to_affine_matrix(("x", "y"), ("x", "y")) @ [0.5, 0.5, 1], centre)


def test_all_available_products(tmp_path: Path) -> None:
    root = tmp_path / "input"
    root.mkdir()
    high = write_qptiff(root / "A.er.qptiff")
    ordinary = write_qptiff(
        root / "A.qptiff", dtype="uint8", software="Fusion 2.8", extra_xml="<ExposureTime>0</ExposureTime>"
    )
    expected = akoya_qptiff(root, elements=("fullres_image", "companion_image"))
    stored = check_all_products("akoya-qptiff", root, tmp_path / "available.zarr", expected)
    root.rename(tmp_path / "offline")
    np.testing.assert_array_equal(stored.images["fullres_image"].values, high, strict=True)
    np.testing.assert_array_equal(stored.images["companion_image"].values, ordinary, strict=True)
    metadata = json_object(stored.attrs, "spatialdata_io")
    assert "reference" not in json_object(metadata, "acquisitions", "region_001", "source")
    for key, release, exposure in (("fullres_image", "Fusion 2.3.1", 12000), ("companion_image", "Fusion 2.8", 0)):
        product = json_object(metadata, "elements", key)
        assert product["acquisition_id"] == "region_001"
        assert json_object(product, "source")["acquisition_software"] == release
        assert json_object(json_records(product["channels"])[0], "source")["exposure_us"] == exposure


def test_all_mixed_companions(tmp_path: Path) -> None:
    write_qptiff(tmp_path / "A.er.qptiff")
    write_qptiff(tmp_path / "A.qptiff", dtype="uint8")
    write_qptiff(tmp_path / "B.er.qptiff")
    assert list(akoya_qptiff(tmp_path, elements="all").images) == [
        "region_001_fullres_image",
        "region_001_companion_image",
        "region_002_fullres_image",
    ]
    assert list(akoya_qptiff(tmp_path / "A.qptiff", elements="all").images) == ["fullres_image"]


def test_docstring_akoya_qptiff(tmp_path: Path, run_docstring: RunDocstring) -> None:
    scans = tmp_path / "scans"
    scans.mkdir()
    write_qptiff(scans / "Tonsil_Scan1.qptiff")
    run_docstring(akoya_qptiff)
