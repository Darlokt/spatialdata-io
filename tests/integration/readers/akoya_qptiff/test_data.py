"""Check real QPI scans against the TIFFs distributed by their producers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

import dask.array as da
import numpy as np
import pytest
import tifffile
from spatialdata import read_zarr
from spatialdata.models import get_channel_names
from spatialdata.transformations import BaseTransformation, get_transformation
from xarray import DataArray

from spatialdata_io import akoya_qptiff, codex
from spatialdata_io._cli import cli
from spatialdata_io.readers._utils.errors import ReaderFormatError
from tests._assertions import json_object, json_records
from tests.integration.readers.codex._fixtures import write_csv

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from click.testing import CliRunner
    from numpy.typing import NDArray
    from spatialdata import SpatialData


@dataclass(frozen=True, slots=True)
class _PublicScan:
    filename: str
    region: str
    generation: str
    version: str
    shape: tuple[int, int, int]
    first_channels: tuple[str, ...]
    pixels_per_cm: tuple[int, int]
    stage_position_cm: tuple[float, float]
    window_origin: tuple[int, int]
    reagent: tuple[int, dict[str, str | int | float]] | None = None

    @property
    def pixel_um(self) -> float:
        numerator, denominator = self.pixels_per_cm
        return 10000 * denominator / numerator

    @property
    def stage_um(self) -> tuple[float, float]:
        x, y = self.stage_position_cm
        return x * 10000, y * 10000

    def check_image(self, data: SpatialData, frame: str, expected: NDArray[np.generic]) -> list[str]:
        """Check native pixels and placement against the scan's TIFF pages and tags."""
        assert list(data.images) == ["fullres_image"]
        image = data.images["fullres_image"]
        assert isinstance(image, DataArray)
        assert isinstance(image.data, da.Array)
        assert image.dims == ("c", "y", "x")
        assert image.shape == self.shape
        assert image.dtype == np.uint8
        names = get_channel_names(image)
        assert tuple(names[: len(self.first_channels)]) == self.first_channels
        assert len(set(names)) == self.shape[0]

        stage_x, stage_y = self.stage_um
        transform = get_transformation(image, to_coordinate_system=frame)
        assert isinstance(transform, BaseTransformation)
        np.testing.assert_allclose(
            transform.to_affine_matrix(("x", "y"), ("x", "y")),
            [[self.pixel_um, 0, stage_x], [0, self.pixel_um, stage_y], [0, 0, 1]],
        )

        # A full RGB page would occupy about 2.5 GB.
        y, x = self.window_origin
        crop = image.data[:, y : y + 8, x : x + 8].compute(scheduler="synchronous")
        np.testing.assert_array_equal(crop, expected, strict=True)
        return names


class TestAkoyaQptiffPublicScans:
    @pytest.mark.parametrize(
        ("dataset", "scan"),
        [
            (
                "phenocycler_fusion1_aml",
                _PublicScan(
                    "AML2_183_Scan1.qptiff",
                    "AML2_183_Scan1",
                    "fusion1",
                    "4",
                    (54, 10800, 7680),
                    ("DAPI", "NPM1C"),
                    (4294967295, 217731),
                    (4294967295 / 2404900755, 4294967295 / 885749082),
                    (5120, 3584),
                    (
                        1,
                        {
                            "profile_cycle": 2,
                            "profile_channel": 2,
                            "profile_exposure_ms": 200.0,
                            "profile_reporter": "RX002",
                            "profile_reagent_barcode": "BX002",
                            "profile_dye": "ATTO550",
                        },
                    ),
                ),
            ),
            (
                "phenocycler_fusion2_opal",
                _PublicScan(
                    "Tonsil-ctrl_Scan1.qptiff",
                    "Tonsil-ctrl_Scan1",
                    "fusion2",
                    "6",
                    (6, 11520, 19200),
                    ("DAPI", "Opal 690", "Opal 620", "Opal 780", "Opal 520", "Sample AF"),
                    (4294967295, 214482),
                    (3778371071 / 4294967295, 4294967295 / 1040289779),
                    (5632, 6656),
                ),
            ),
            (
                "phenocycler_cim_tonsil",
                _PublicScan(
                    "Arlene_Tonsil_9x9.qptiff",
                    "Arlene_Tonsil_9x9",
                    "cim_qptiff",
                    "3",
                    (43, 9508, 12672),
                    ("DAPI-01", "HLA-A"),
                    (4294967295, 162093),
                    (0.0, 0.0),
                    (4608, 6144),
                    (
                        0,
                        {
                            "profile_cycle": 1,
                            "profile_channel": 1,
                            "profile_exposure_ms": 10.0,
                            "profile_wavelength_nm": 358.0,
                            "profile_dye": "CH1 Fluor DAPI",
                            "profile_marker_class": "Nuclear",
                        },
                    ),
                ),
            ),
            (
                "phenocycler_vectra_brightfield",
                _PublicScan(
                    "HandEcompressed_Scan1.qptiff",
                    "HandEcompressed_Scan1",
                    "qpi_other",
                    "2",
                    (3, 26640, 30720),
                    ("r", "g", "b"),
                    (4294967295, 214273),
                    (2291731967 / 4294967295, 4294967295 / 883248388),
                    (13312, 15360),
                ),
            ),
        ],
        ids=["fusion1", "fusion2-opal", "cim", "brightfield"],
    )
    @pytest.mark.codex
    def test_public_scan(
        self, tmp_path: Path, require_test_dataset: Callable[[str], Path], dataset: str, scan: _PublicScan
    ) -> None:
        source = require_test_dataset(dataset).absolute() / scan.filename
        # Decode an interior tile from each measured IFD once, independently of both readers.
        expected, expected_channels = _reference_window(source, *scan.window_origin)

        sdata = akoya_qptiff(source, scale_factors=(), chunks=(1, 512, 512))
        names = scan.check_image(sdata, "global", expected)
        provenance = json_object(sdata.attrs, "spatialdata_io")
        assert provenance["reader"] == "akoya_qptiff"
        assert "format_version" not in provenance
        product = json_object(provenance, "elements", "fullres_image")
        metadata = json_object(product, "source")
        grid = json_object(provenance, "acquisitions", "region_001")
        assert json_object(grid, "source")["scan_stem"] == scan.region
        assert metadata["generation"] == scan.generation
        assert metadata["description_version"] == scan.version
        assert grid["spacing_xy_um"] == pytest.approx([scan.pixel_um, scan.pixel_um])
        assert json_object(grid, "source")["stage_position_um"] == pytest.approx(scan.stage_um)

        channels = json_records(product.get("channels", []))
        if scan.reagent is not None:
            position, reagent = scan.reagent
            channel = channels[position]
            source_fields = json_object(channel, "source")
            assert {field: source_fields[field] for field in reagent} == reagent
            if scan.generation == "fusion1":
                assert channel["clone"] == "x"

        if channels:
            assert [channel["name"] for channel in channels] == names
            assert [
                (json_object(ch, "source")["page_index"], ch.get("marker"), json_object(ch, "source").get("band_name"))
                for ch in channels
            ] == expected_channels
        else:
            assert names == ["r", "g", "b"]
            assert all(marker is None and band is None for _, marker, band in expected_channels)

        # The synthetic cells exercise association only. They have no measured registration to this slide.
        table = tmp_path / "cells.csv"
        write_csv(table)
        if scan.generation == "qpi_other":
            with pytest.raises(ReaderFormatError, match="CIM or Fusion"):
                codex(table, fullres_image_file=source)
            return

        run = codex(table, fullres_image_file=source, scale_factors=(), chunks=(1, 512, 512))
        provenance = json_object(run.attrs, "spatialdata_io")
        assert provenance["reader"] == "codex"
        assert "format_version" not in provenance
        region = json_object(run.attrs, "akoya", "regions", scan.region)
        assert region["generation"] == scan.generation
        assert region["description_version"] == scan.version
        assert region["stage_position_um"] == pytest.approx(scan.stage_um)
        assert region["pixel_size_um"] == pytest.approx([scan.pixel_um, scan.pixel_um])
        pages = json_records(region["channels"])
        assert [page["name"] for page in pages] == names
        assert [page["page_index"] for page in pages] == [index for index, _, _ in expected_channels]

        assert set(run.coordinate_systems) == {"image_um", "table_pixels"}
        assert scan.check_image(run, "image_um", expected) == names


def _reference_window(
    path: Path, y: int, x: int
) -> tuple[NDArray[np.generic], list[tuple[int, str | None, str | None]]]:
    """Find measured IFDs from QPI XML and independently decode one tile of each."""
    windows = []
    channels = []
    with tifffile.TiffFile(path) as tiff:
        for index, entry in enumerate(tiff.pages):
            page = entry.aspage() if isinstance(entry, tifffile.TiffFrame) else entry
            description = page.description[page.description.index("<PerkinElmer-") :]
            xml = ET.fromstring(description)  # noqa: S314 - starts at the root, after any declarations.
            if xml.findtext("ImageType") != "FullResolution":
                continue
            assert page.is_tiled
            assert page.tilelength == page.tilewidth == 512
            tiles_per_row = (page.imagewidth + page.tilewidth - 1) // page.tilewidth
            tile_index = y // page.tilelength * tiles_per_row + x // page.tilewidth
            tiff.filehandle.seek(page.dataoffsets[tile_index])
            raw = tiff.filehandle.read(page.databytecounts[tile_index])
            tile, _, _ = page.decode(raw, tile_index, jpegtables=page.jpegtables)
            assert tile is not None
            windows.append(tile[0, :8, :8, :])
            channels.extend(
                (index, xml.findtext("Biomarker") or None, xml.findtext("Name") or None)
                for _ in range(page.samplesperpixel)
            )
    return np.concatenate(windows, axis=-1).transpose(2, 0, 1), channels


@pytest.mark.cli
class TestAkoyaQptiffDataset:
    def test_akoya_inform_component_image(
        self, require_test_dataset: Callable[[str], Path], tmp_path: Path, runner: CliRunner
    ) -> None:
        root = require_test_dataset("phenocycler_inform")
        source = root / "FIHC4__0929309_HP_IM3_2_component_data.tif"
        output = tmp_path / "components.zarr"
        result = runner.invoke(cli, ["akoya-qptiff", "-i", str(source), "-o", str(output)])
        assert result.exit_code == 0, (result.output, result.exception)

        stored = read_zarr(output)
        assert json_object(stored.attrs, "spatialdata_io")["reader"] == "akoya_qptiff"
        assert len(stored.images) == 1
        image = next(iter(stored.images.values()))
        assert image.dims == ("c", "y", "x")
        assert image.shape == (5, 260, 348)
        assert image.dtype == np.float32
        assert image.coords["c"].values.tolist() == ["Alexa 594", "Cy3", "Cy5", "DAPI", "FITC"]
        with tifffile.TiffFile(source) as tiff:
            for channel in range(5):
                expected = tiff.pages[channel].asarray()
                np.testing.assert_array_equal(image.data[channel].compute(), expected)
        # The fixture's known resolution is 4294967295/213523 pixels/cm on both axes.
        pixel_um = 10000 * 213523 / 4294967295
        transform = get_transformation(image, to_coordinate_system="global")
        assert isinstance(transform, BaseTransformation)
        np.testing.assert_allclose(transform.to_affine_matrix(("x", "y"), ("x", "y")), np.diag([pixel_um, pixel_um, 1]))
