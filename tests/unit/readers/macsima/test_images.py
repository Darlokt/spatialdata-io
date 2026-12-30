"""Lazy registered channel stacks, transformations, pyramids, and chunks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import cloudpickle
import numpy as np
import pytest
import tifffile
from dask.callbacks import Callback
from spatialdata.models import get_channel_names
from spatialdata.transformations import Scale, get_transformation
from xarray import DataTree

import spatialdata_io.readers._utils.image.tiff.read as tiff_dask
from spatialdata_io import macsima
from spatialdata_io.readers._utils.errors import ReaderFormatError
from tests._assertions import json_object, json_records
from tests.integration.readers.macsima._fixtures import (
    SCAN_CHANNELS,
    ChannelSpec,
    channel_ome_xml,
    channel_pixels,
    default_file_name,
    full_resolution,
    scan_xml,
    write_channel,
    write_stack,
    write_xml,
)

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray
    from pytest_mock import MockerFixture

    from spatialdata_io.readers._utils.image.tiff.read import _TiffArray


def _write_planes(
    directory: Path,
    specs: tuple[ChannelSpec, ...],
    *,
    storage: Literal["rows", "strip", "tiles"] = "rows",
) -> tuple[Path, list[NDArray[np.uint16]]]:
    pixels = [channel_pixels(spec, index) for index, spec in enumerate(specs)]
    for index, (spec, plane) in enumerate(zip(specs, pixels, strict=True)):
        file_name = default_file_name(spec)
        tifffile.imwrite(
            directory / file_name,
            plane,
            description=channel_ome_xml(spec, file_name=file_name, index=index).encode(),
            metadata=None,
            photometric="minisblack",
            compression=None if storage == "rows" else "deflate",
            rowsperstrip=None if storage == "tiles" else spec.shape[0] if storage == "strip" else 1,
            tile=(16, 16) if storage == "tiles" else None,
        )
    return directory / default_file_name(specs[1]), pixels


def _record_selections(mocker: MockerFixture) -> list[tuple[Path, tuple[slice, ...], int]]:
    reads: list[tuple[Path, tuple[slice, ...], int]] = []
    read_selection = tiff_dask._read_tiff_selection

    def record(spec: _TiffArray, selection: tuple[slice, ...]) -> NDArray[np.generic]:
        result = read_selection(spec, selection)
        reads.append((spec.path, selection, result.nbytes))
        return result

    mocker.patch.object(tiff_dask, "_read_tiff_selection", side_effect=record)
    return reads


class TestMakeImage:
    """Build one lazy CYX image without executing pixel tasks."""

    def test_crop_respects_requested_row_band(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path, pixels = _write_planes(
            tmp_path, (ChannelSpec("A", 1, "APC", shape=(128, 32)), ChannelSpec("B", 2, "PE", shape=(128, 32)))
        )
        reads = _record_selections(mocker)
        result = macsima(tmp_path, chunks=(1, 8, 32), scale_factors=())
        data = full_resolution(result.images["fullres_image"]).data
        np.testing.assert_array_equal(data[1, 35:39, 2:5].compute(scheduler="synchronous"), pixels[1][35:39, 2:5])
        assert reads == [(path, (slice(32, 40), slice(0, 32)), 8 * 32 * 2)]

    def test_default_rechunking_reads_neighboring_bands_of_selected_channel(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        # Three 600-row source bands straddle the default 1024-row output boundary.
        mocker.patch.object(tiff_dask, "STRIP_BAND_BYTES", 600 * 17 * 2)
        path, pixels = _write_planes(
            tmp_path,
            (ChannelSpec("CD3", 1, "APC", shape=(1800, 17)), ChannelSpec("CD4", 2, "PE", shape=(1800, 17))),
        )
        reads = _record_selections(mocker)
        executed: list[object] = []

        with Callback(posttask=lambda *args: executed.append(args)):
            element = macsima(tmp_path).images["fullres_image"]
            restored = cloudpickle.loads(cloudpickle.dumps(full_resolution(element).data))

        assert not executed
        assert not reads
        assert restored.chunks == ((1, 1), (1024, 776), (17,))
        assert get_channel_names(element) == ["CD3", "CD4"]
        np.testing.assert_array_equal(
            restored[1, 1100:1106, 2:5].compute(scheduler="synchronous"), pixels[1][1100:1106, 2:5]
        )

        assert sorted(reads, key=lambda read: read[1][0].start) == [
            (path, (slice(600, 1200), slice(0, 17)), 600 * 17 * 2),
            (path, (slice(1200, 1800), slice(0, 17)), 600 * 17 * 2),
        ]
        assert sum(read[2] for read in reads) == 40_800

    @pytest.mark.parametrize(
        ("storage", "expected_selection", "decoded_bytes"),
        [
            ("strip", (slice(0, 48), slice(0, 32)), 48 * 32 * 2),
            ("tiles", (slice(16, 32), slice(16, 32)), 16 * 16 * 2),
        ],
    )
    def test_compressed_storage_composes_serializable_lazy_channels(
        self,
        tmp_path: Path,
        mocker: MockerFixture,
        storage: Literal["strip", "tiles"],
        expected_selection: tuple[slice, slice],
        decoded_bytes: int,
    ) -> None:
        # A 3072-byte native strip remains indivisible above the 1024-byte target.
        mocker.patch.object(tiff_dask, "STRIP_BAND_BYTES", 1024)
        path, pixels = _write_planes(
            tmp_path,
            (ChannelSpec("CD3", 1, "APC", shape=(48, 32)), ChannelSpec("CD4", 2, "PE", shape=(48, 32))),
            storage=storage,
        )
        reads = _record_selections(mocker)
        executed: list[object] = []

        with Callback(posttask=lambda *args: executed.append(args)):
            element = macsima(tmp_path, chunks=(1, 16, 16), scale_factors=()).images["fullres_image"]
            restored = cloudpickle.loads(cloudpickle.dumps(full_resolution(element).data))

        assert not executed
        assert not reads
        assert restored.chunks == ((1, 1), (16, 16, 16), (16, 16))
        np.testing.assert_array_equal(
            restored[1, 18:20, 18:21].compute(scheduler="synchronous"), pixels[1][18:20, 18:21]
        )

        assert reads == [(path, expected_selection, decoded_bytes)]


def test_native_grid_with_pyramid(tmp_path: Path) -> None:
    pixels = write_stack(
        tmp_path, [ChannelSpec("A", 1, "PE", shape=(16, 20)), ChannelSpec("B", 1, "APC", shape=(16, 20))]
    )
    image = macsima(tmp_path, scale_factors=(2, 2), chunks=(2, 8, 8)).images["fullres_image"]
    assert isinstance(image, DataTree)
    assert list(image.children) == ["scale0", "scale1", "scale2"]
    assert full_resolution(image).data.chunks == ((2,), (8, 8), (8, 8, 4))
    np.testing.assert_array_equal(full_resolution(image).data.compute(), np.stack(pixels))
    with pytest.raises(ValueError, match="extent"):
        macsima(tmp_path, scale_factors=(2, 16))


@pytest.mark.parametrize(
    ("size", "unit", "reason"),
    [("1e308", "µm", "finite extent"), ("5e-324", "µm", "finite extent"), ("0.17", "pixel", "physical length")],
)
def test_invalid_calibration(tmp_path: Path, size: str, unit: str, reason: str) -> None:
    write_channel(tmp_path, SCAN_CHANNELS[0], index=0, physical_size=(size, unit))
    with pytest.raises(ReaderFormatError, match=reason):
        macsima(tmp_path)


@pytest.mark.parametrize(
    ("old", "new", "field"),
    [
        ('PhysicalSizeY="0.17"', 'PhysicalSizeY="0.2"', "pixel size"),
        ('TheC="0"', 'TheC="0" PositionX="0" PositionXUnit="pixel"', "PositionX"),
        ('TheC="0"', 'TheC="0" PositionX="0" PositionY="0"', "pixel units"),
        (
            'TheC="0"',
            'TheC="0" PositionX="1.0000000000000001" PositionY="0" PositionXUnit="pixel" PositionYUnit="pixel"',
            "integral",
        ),
        ('TheC="0"', 'TheC="0" PositionX="1.5" PositionY="0" PositionXUnit="pixel" PositionYUnit="pixel"', "integral"),
        (
            'TheC="0"',
            'TheC="0" PositionX="9007199254740993" PositionY="0" PositionXUnit="pixel" PositionYUnit="pixel"',
            "magnitude",
        ),
    ],
)
def test_invalid_plane_geometry(tmp_path: Path, old: str, new: str, field: str) -> None:
    write_xml(tmp_path / "0.tif", scan_xml().replace(old, new))
    with pytest.raises(ReaderFormatError, match=field):
        macsima(tmp_path)


def test_different_sizes_without_positions_keep_top_left(tmp_path: Path) -> None:
    planes = write_stack(
        tmp_path, [ChannelSpec("A", 1, "PE", shape=(8, 15)), ChannelSpec("B", 1, "APC", shape=(12, 10))]
    )
    with pytest.warns(UserWarning, match="zero-padding"):
        result = macsima(tmp_path, scale_factors=(2,))
    expected = np.zeros((2, 12, 15), dtype=np.uint16)
    expected[0, :8, :] = planes[0]
    expected[1, :, :10] = planes[1]
    image = result.images["fullres_image"]
    assert isinstance(image, DataTree)
    np.testing.assert_array_equal(full_resolution(image).data.compute(), expected, strict=True)


def test_offset_tiles_stay_lazy_and_bounded(tmp_path: Path, mocker: MockerFixture) -> None:
    path, pixels = _write_planes(
        tmp_path,
        (
            ChannelSpec("A", 1, "PE", shape=(48, 32), offset=(-2, -3)),
            ChannelSpec("B", 2, "APC", shape=(48, 32), offset=(14, 13)),
        ),
        storage="tiles",
    )
    reads = _record_selections(mocker)
    executed: list[object] = []
    with Callback(posttask=lambda *args: executed.append(args)):
        with pytest.warns(UserWarning, match="zero-padding"):
            result = macsima(tmp_path, chunks=(1, 16, 16), scale_factors=())
        data = cloudpickle.loads(cloudpickle.dumps(full_resolution(result.images["fullres_image"]).data))
    assert not executed
    assert data.shape == (2, 64, 48)
    assert data.chunks == ((1, 1), (16, 16, 16, 16), (16, 16, 16))
    np.testing.assert_array_equal(data[1, :16, :16].compute(scheduler="synchronous"), 0)
    assert not reads
    np.testing.assert_array_equal(data[1, 34:36, 34:37].compute(scheduler="synchronous"), pixels[1][18:20, 18:21])
    assert reads == [(path, (slice(16, 32), slice(16, 32)), 16 * 16 * 2)]


def test_mixed_positions_and_nuclear_only_selection(tmp_path: Path) -> None:
    pixels = write_stack(tmp_path, [ChannelSpec("CD3", 1, "PE"), ChannelSpec("DAPI", 1, "DAPI", offset=(0, 2))])
    with pytest.warns(UserWarning, match="missing.*position|zero-padding") as warnings:
        result = macsima(tmp_path)
    assert any("missing plane positions" in str(w.message) for w in warnings)
    expected = np.zeros((2, 12, 17), dtype=np.uint16)
    expected[0, :, :15] = pixels[0]
    expected[1, :, 2:] = pixels[1]
    np.testing.assert_array_equal(full_resolution(result.images["fullres_image"]).data.compute(), expected)
    alone = macsima(tmp_path, elements=["nuclei_image"])
    np.testing.assert_array_equal(full_resolution(alone.images["nuclei_image"]).data.compute(), pixels[1][None])


def test_dtype_mismatch_precedes_graph(tmp_path: Path, mocker: MockerFixture) -> None:
    write_channel(tmp_path, SCAN_CHANNELS[0], index=0)
    xml = scan_xml(1).replace('Type="uint16"', 'Type="uint8"')
    tifffile.imwrite(tmp_path / "1.tif", np.zeros((12, 15), dtype=np.uint8), description=xml.encode(), metadata=None)
    build = mocker.patch("spatialdata_io.readers.macsima._images.read_tiff", wraps=tiff_dask.read_tiff)
    with pytest.raises(ReaderFormatError, match="dtype"):
        macsima(tmp_path)
    build.assert_not_called()


def test_common_position_and_equivalent_units(tmp_path: Path) -> None:
    write_channel(tmp_path, ChannelSpec("CD3", 1, "APC", offset=(-4, 2)), index=0, physical_size=("170", "nm"))
    spec = ChannelSpec("DAPI", 1, "DAPI", offset=(-4, 2))
    write_channel(tmp_path, spec, index=1, physical_size=("0.00017", "mm"))
    result = macsima(tmp_path)
    image = full_resolution(result.images["fullres_image"])
    metadata = json_object(result.attrs, "spatialdata_io")
    assert json_object(metadata, "acquisitions", "region_001")["spacing_xy_um"] == [0.17, 0.17]
    channels = json_records(json_object(metadata, "elements", "fullres_image")["channels"])
    for channel in channels:
        assert json_object(channel, "source")["position_yx_px"] == [-4, 2]
        assert "padding_yx" not in channel
    scale = get_transformation(image, to_coordinate_system="global")
    assert isinstance(scale, Scale)
    np.testing.assert_allclose(scale.scale, [0.17, 0.17])
    np.testing.assert_array_equal(image.x.to_numpy(), np.arange(15) + 0.5)
    write_channel(tmp_path, spec, index=1, physical_size=("175", "nm"))
    with pytest.raises(ReaderFormatError, match="pixel size"):
        macsima(tmp_path)
