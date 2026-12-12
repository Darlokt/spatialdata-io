"""Integration tests for generic reader, converter, and CLI workflows."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, cast

import imagecodecs
import numpy as np
import pyarrow.parquet as pq
import pytest
import tifffile
import zarr
from anndata import AnnData
from dask.callbacks import Callback
from shapely.geometry import MultiPolygon, Polygon, box
from spatialdata import SpatialData, match_table_to_element, read_zarr
from spatialdata.transformations import Identity, get_transformation
from xarray import DataArray, DataTree
from zarr.codecs import BloscCodec, ZstdCodec

import spatialdata_io.readers._utils.image.tiff.read as tiff_read
from spatialdata_io._cli.commands.generic import generic_command
from spatialdata_io.converters.generic_to_zarr import generic_to_zarr
from spatialdata_io.readers._utils.errors import RasterFormatError, ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.membership import TableLinkage
from spatialdata_io.readers.generic import generic, image
from tests.integration.readers.generic._fixtures import write_geojson

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal

    from click.testing import CliRunner
    from pytest_mock import MockerFixture

type AxisCase = tuple[str, tuple[int, ...], tuple[int, ...] | None, tuple[str, ...]]
type ChannelCase = tuple[tuple[int, ...], str, list[str] | None, str, list[str]]
type ReinterpretedCase = tuple[str, str, tuple[str, ...], list[int]]


def _write_tiff(
    path: Path,
    data: np.ndarray,
    axes: str,
    *,
    compression: str | None = None,
) -> None:
    tifffile.imwrite(
        path,
        data,
        compression=compression,
        photometric="minisblack",
        metadata={"axes": axes},
        tile=(16, 16),
        bigtiff=path.suffix.lower() == ".btf",
    )


def _write_geojson(path: Path) -> None:
    write_geojson(path, [Polygon([(0, 0), (1, 0), (1, 1), (0, 0)])])


class TestImage:
    """Exercise exact lazy image-model composition."""

    def test_rejects_contradictory_ome_grid_when_axes_are_reinterpreted(self, tmp_path: Path) -> None:
        path = tmp_path / "contradictory.ome.tif"
        tifffile.imwrite(
            path,
            np.zeros((3, 4), dtype=np.uint8),
            photometric="minisblack",
            metadata={"axes": "YX", "PhysicalSizeX": 0.5, "PhysicalSizeY": 2.0},
        )
        description = tifffile.tiffcomment(path)
        assert isinstance(description, str)
        tifffile.tiffcomment(path, description.replace('SizeX="4"', 'SizeX="5"'))

        with pytest.raises(ReaderFormatError, match=r"OME X dimension 5.*base raster") as caught:
            image(path, "xy", "sample")
        assert caught.value.context.reader == "generic"
        assert caught.value.path == path

    @pytest.mark.parametrize(("unit", "factor"), [("µm", 1.0), ("nm", 0.001), ("mm", 1000.0)])
    def test_base_ome_calibration_preserves_pixels_and_maps_landmarks(
        self, tmp_path: Path, unit: str, factor: float
    ) -> None:
        path = tmp_path / "calibrated.ome.tif"
        source = np.arange(16 * 24, dtype=np.uint16).reshape(16, 24)
        tifffile.imwrite(
            path,
            source,
            photometric="minisblack",
            metadata={
                "axes": "YX",
                "PhysicalSizeX": 0.5,
                "PhysicalSizeY": 2.0,
                "PhysicalSizeXUnit": unit,
                "PhysicalSizeYUnit": unit,
            },
        )
        executed: list[object] = []

        with Callback(pretask=lambda key, *_: executed.append(key)):
            result = image(path, "yx", "sample")

        assert not executed
        transform = get_transformation(result, to_coordinate_system="sample")
        assert not isinstance(transform, dict)
        affine = transform.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))
        np.testing.assert_allclose(affine @ [6, 7, 1], [3 * factor, 14 * factor, 1])
        np.testing.assert_array_equal(result.data.compute(), source[None])

    @pytest.mark.parametrize("physical_z", [None, 3.0])
    def test_volume_requires_calibration_of_every_retained_spatial_axis(
        self, tmp_path: Path, physical_z: float | None
    ) -> None:
        path = tmp_path / "volume.ome.tif"
        metadata: dict[str, object] = {"axes": "ZYX", "PhysicalSizeX": 0.5, "PhysicalSizeY": 2.0}
        if physical_z is not None:
            metadata["PhysicalSizeZ"] = physical_z
        source = np.zeros((2, 16, 24), dtype=np.uint8)
        tifffile.imwrite(path, source, photometric="minisblack", metadata=metadata)

        result = image(path, "zyx", "sample")

        transform = get_transformation(result, to_coordinate_system="sample")
        assert not isinstance(transform, dict)
        expected = np.diag([0.5, 2, 3, 1]) if physical_z is not None else np.eye(4)
        np.testing.assert_array_equal(
            transform.to_affine_matrix(input_axes=("x", "y", "z"), output_axes=("x", "y", "z")), expected
        )

    def test_ome_calibration_uses_selected_series(self, tmp_path: Path) -> None:
        path = tmp_path / "series.ome.tif"
        with tifffile.TiffWriter(path, ome=True) as writer:
            for size in (0.5, 2.0):
                writer.write(
                    np.zeros((16, 24), dtype=np.uint8),
                    photometric="minisblack",
                    metadata={"axes": "YX", "PhysicalSizeX": size, "PhysicalSizeY": size},
                )

        result = image(path, "yx", "sample", tiff_series=1)

        transform = get_transformation(result, to_coordinate_system="sample")
        assert not isinstance(transform, dict)
        np.testing.assert_array_equal(
            transform.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")), np.diag([2, 2, 1])
        )

    def test_ome_axis_reinterpretation_retains_pixels(self, tmp_path: Path) -> None:
        path = tmp_path / "image.ome.tif"
        tifffile.imwrite(
            path,
            np.zeros((16, 24), dtype=np.uint8),
            photometric="minisblack",
            metadata={"axes": "YX", "PhysicalSizeX": 0.5, "PhysicalSizeY": 2.0},
        )

        result = image(path, "xy", "sample")

        transform = get_transformation(result, to_coordinate_system="sample")
        assert not isinstance(transform, dict)
        np.testing.assert_array_equal(
            transform.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")), np.eye(3)
        )

    def test_calibrated_stored_ome_level_with_rounded_dimensions_retains_pixel_identity(self, tmp_path: Path) -> None:
        path = tmp_path / "rounded.ome.tif"
        source = np.arange(35 * 49, dtype=np.uint16).reshape(35, 49)
        reduced = source[1::2, 1::2]
        with tifffile.TiffWriter(path, ome=True) as writer:
            writer.write(
                source,
                subifds=1,
                tile=(16, 16),
                photometric="minisblack",
                metadata={"axes": "YX", "PhysicalSizeX": 0.5, "PhysicalSizeY": 2.0},
            )
            writer.write(reduced, tile=(16, 16), subfiletype=1, photometric="minisblack")
        executed: list[object] = []

        with Callback(pretask=lambda key, *_: executed.append(key)):
            result = image(path, "yx", "sample", tiff_level=1)

        assert not executed
        assert isinstance(result, DataArray)
        assert result.dims == ("c", "y", "x")
        assert result.shape == (1, 17, 24)
        assert result.dtype == np.dtype(np.uint16)
        transform = get_transformation(result, to_coordinate_system="sample")
        assert isinstance(transform, Identity)
        np.testing.assert_array_equal(
            transform.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")), np.eye(3)
        )
        np.testing.assert_array_equal(result.data.compute(), reduced[None])

    def test_calibrated_generated_ome_pyramid_maps_landmark_at_every_level_and_roundtrips(self, tmp_path: Path) -> None:
        path = tmp_path / "calibrated_pyramid.ome.tif"
        source = np.arange(3 * 40 * 48, dtype=np.uint16).reshape(3, 40, 48)
        tifffile.imwrite(
            path,
            source,
            photometric="minisblack",
            metadata={"axes": "CYX", "PhysicalSizeX": 0.5, "PhysicalSizeY": 2.0},
            tile=(16, 16),
        )
        executed: list[object] = []

        with Callback(pretask=lambda key, *_: executed.append(key)):
            result = generic(path, data_axes="cyx", scale_factors=(2, 2), chunks=(1, 8, 8))

        assert not executed
        assert isinstance(result, DataTree)
        target = tmp_path / "pyramid.zarr"
        SpatialData(images={"image": result}).write(target)
        restored = read_zarr(target).images["image"]
        assert isinstance(restored, DataTree)

        for pyramid in (result, restored):
            assert list(pyramid.children) == ["scale0", "scale1", "scale2"]
            for index, (factor, y_chunks, x_chunks) in enumerate(
                [(1, (8, 8, 8, 8, 8), (8, 8, 8, 8, 8, 8)), (2, (8, 8, 4), (8, 8, 8)), (4, (8, 2), (8, 4))]
            ):
                level = cast("DataArray", pyramid[f"scale{index}"]["image"])
                assert level.dims == ("c", "y", "x")
                assert level.shape == (3, 40 // factor, 48 // factor)
                assert level.dtype == np.dtype(np.uint16)
                assert level.chunksizes == {"c": (1, 1, 1), "y": y_chunks, "x": x_chunks}
                # Unnamed OME channels are identified by their OME IDs.
                np.testing.assert_array_equal(level.coords["c"], ["Channel:0:0", "Channel:0:1", "Channel:0:2"])
                transform = get_transformation(level, to_coordinate_system="global")
                assert not isinstance(transform, dict)
                affine = transform.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))
                np.testing.assert_array_equal(affine, np.diag([0.5 * factor, 2.0 * factor, 1]))
                # This base-raster landmark has the same micrometre position
                # after composing each level's reduction with OME calibration.
                np.testing.assert_array_equal(affine @ [24 / factor, 16 / factor, 1], [12, 32, 1])
            np.testing.assert_array_equal(pyramid["scale0"]["image"].data.compute(), source)

    @pytest.mark.parametrize("dtype", [np.int64, np.uint64])
    def test_64bit_image_store_roundtrip(self, tmp_path: Path, dtype: type[np.int64 | np.uint64]) -> None:
        path = tmp_path / "image.tif"
        source = np.asarray([[0, 2**53 + 1], [3, np.iinfo(dtype).max]], dtype=dtype)
        tifffile.imwrite(path, source, photometric="minisblack")
        result = SpatialData(images={"image": image(path, "yx", "global")})

        target = tmp_path / "image.zarr"
        result.write(target)

        restored = read_zarr(target)
        np.testing.assert_array_equal(restored.images["image"].data.compute(), source[None])

    @pytest.mark.parametrize("shape", [(1, 32, 40), (1, 1, 40), (1, 32, 1)])
    def test_shaped_singleton_channel_preserves_spatial_dimensions(
        self, tmp_path: Path, shape: tuple[int, int, int]
    ) -> None:
        path = tmp_path / "singleton.tif"
        source = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
        # Explicit planar storage keeps a singleton X axis from being written
        # as a trailing sample dimension.
        tifffile.imwrite(
            path,
            source,
            photometric="minisblack",
            planarconfig="separate",
            metadata={"axes": "CYX"},
            compression="deflate",
            tile=(16, 16),
        )

        result = image(path, "yx", "global")

        assert isinstance(result, DataArray)
        assert result.dims == ("c", "y", "x")
        np.testing.assert_array_equal(result.data.compute(), source)

    @pytest.mark.parametrize("compression", [None, "deflate"])
    @pytest.mark.parametrize(
        "axis_case",
        [
            ("YX", (19, 23), None, ("c", "y", "x")),
            ("YXC", (19, 23, 3), (2, 0, 1), ("c", "y", "x")),
            ("ZYX", (2, 19, 23), None, ("c", "z", "y", "x")),
            ("XYCZ", (23, 19, 3, 2), (2, 3, 1, 0), ("c", "z", "y", "x")),
        ],
    )
    def test_preserves_values_and_normalizes_2d_and_3d_axes(
        self,
        tmp_path: Path,
        compression: str | None,
        axis_case: AxisCase,
    ) -> None:
        source_axes, shape, transpose, expected_dims = axis_case
        path = tmp_path / "image.tif"
        source = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
        _write_tiff(path, source, source_axes, compression=compression)

        result = image(path, source_axes.lower(), "cells")

        expected = source if transpose is None else source.transpose(transpose)
        if "C" not in source_axes:
            expected = expected[None]

        assert isinstance(result, DataArray)
        assert result.dims == expected_dims
        assert result.dtype == source.dtype
        assert get_transformation(result, to_coordinate_system="cells") is not None
        np.testing.assert_array_equal(result.data.compute(), expected)

    def test_constructs_without_executing_pixel_tasks(self, tmp_path: Path) -> None:
        path = tmp_path / "lazy.btf"
        source = np.arange(3 * 19 * 23, dtype=np.uint16).reshape(3, 19, 23)
        _write_tiff(path, source, "CYX", compression="deflate")
        executed: list[object] = []

        with Callback(pretask=lambda key, *_: executed.append(key)):
            result = image(path, "cyx", "global")

        assert not executed
        assert result.chunksizes == {"c": (1, 1, 1), "y": (19,), "x": (23,)}

    def test_small_selection_does_not_decode_complete_large_tiff(self, tmp_path: Path) -> None:
        path = tmp_path / "bounded.tif"
        source = np.arange(1100 * 1100, dtype=np.uint16).reshape(1100, 1100)
        tifffile.imwrite(
            path,
            source,
            compression="deflate",
            photometric="minisblack",
            metadata={"axes": "YX"},
            tile=(256, 256),
        )
        result = image(path, "yx", "global")

        tasks: list[str] = []
        with Callback(pretask=lambda key, *_: tasks.append(str(key))):
            computed = result.data[0, :8, :8].compute(scheduler="synchronous")

        np.testing.assert_array_equal(computed, source[:8, :8])
        # The requested region belongs to one 1024-pixel chunk spanning 4x4 tiles.
        assert sum("spatialdata-io-tiff" in key for key in tasks) == 16

    @pytest.mark.parametrize(
        "case",
        [
            ((2, 16, 24), "CYX", ["DAPI", "CD3"], "cyx", ["DAPI", "CD3"]),
            ((2, 16, 24), "CYX", None, "cyx", ["Channel:0:0", "Channel:0:1"]),
            ((16, 24), "YX", ["DAPI"], "yx", ["DAPI"]),
            ((2, 3, 16, 24), "ZCYX", ["a", "b", "c"], "zcyx", ["a", "b", "c"]),
        ],
        ids=["named", "unnamed", "grayscale", "volume"],
    )
    def test_ome_channel_axis_is_named(self, tmp_path: Path, case: ChannelCase) -> None:
        shape, axes, names, data_axes, expected = case
        path = tmp_path / "channels.ome.tif"
        metadata: dict[str, object] = {"axes": axes}
        if names is not None:
            metadata["Channel"] = {"Name": names}
        tifffile.imwrite(path, np.zeros(shape, dtype=np.uint8), photometric="minisblack", metadata=metadata)

        result = image(path, data_axes, "global")

        assert result.coords["c"].values.tolist() == expected

    @pytest.mark.parametrize(
        ("photometric", "expected"),
        [("rgb", ["r", "g", "b"]), ("minisblack", [f"Channel:0:0:sample:{index}" for index in range(3)])],
    )
    @pytest.mark.parametrize("data_axes", ["yxc", "YXC"])
    def test_ome_samples_are_named_by_colour_or_channel_record(
        self, tmp_path: Path, data_axes: str, photometric: str, expected: list[str]
    ) -> None:
        path = tmp_path / "samples.ome.tif"
        source = np.arange(16 * 24 * 3, dtype=np.uint8).reshape(16, 24, 3)
        tifffile.imwrite(path, source, photometric=photometric, planarconfig="contig", metadata={"axes": "YXS"})
        with tifffile.TiffFile(path) as tiff:
            assert tiff.series[0].axes == "YXS"

        result = image(path, data_axes, "global")

        assert result.dims == ("c", "y", "x")
        assert result.coords["c"].values.tolist() == expected
        np.testing.assert_array_equal(result.data.compute(), source.transpose(2, 0, 1))

    @pytest.mark.parametrize(
        ("extrasamples", "expected"), [(["assocalpha"], ["r", "g", "b", "a"]), (["unspecified"], [0, 1, 2, 3])]
    )
    def test_plain_rgb_extra_sample_is_named_only_when_declared_alpha(
        self, tmp_path: Path, extrasamples: list[str], expected: list[str | int]
    ) -> None:
        path = tmp_path / "rgba.tif"
        tifffile.imwrite(path, np.zeros((16, 24, 4), dtype=np.uint8), photometric="rgb", extrasamples=extrasamples)

        result = image(path, "yxc", "global")

        assert result.coords["c"].values.tolist() == expected

    def test_rgb_samples_next_to_a_channel_axis_keep_their_colour(self, tmp_path: Path) -> None:
        # OME records describe the C axis read as Z, so only the declared colour names the samples.
        path = tmp_path / "stack.ome.tif"
        source = np.arange(2 * 16 * 24 * 3, dtype=np.uint8).reshape(2, 16, 24, 3)
        tifffile.imwrite(path, source, photometric="rgb", metadata={"axes": "CYXS"})

        result = image(path, "zyxc", "global")

        assert result.dims == ("c", "z", "y", "x")
        assert result.coords["c"].values.tolist() == ["r", "g", "b"]
        np.testing.assert_array_equal(result.data.compute(), source.transpose(3, 0, 1, 2))

    def test_non_ome_tiff_channels_are_positional(self, tmp_path: Path) -> None:
        path = tmp_path / "plain.tif"
        _write_tiff(path, np.zeros((3, 16, 16), dtype=np.uint8), "CYX")

        result = image(path, "cyx", "global")

        assert result.coords["c"].values.tolist() == [0, 1, 2]

    @pytest.mark.parametrize(
        "case",
        [
            # The OME channel axis is read as Z, so the added channel is positional.
            ("CYX", "zyx", ("c", "z", "y", "x"), [0]),
            # A declared Z axis read as channels is not described by OME channel records.
            ("ZYX", "cyx", ("c", "y", "x"), [0, 1]),
        ],
        ids=["channel-as-z", "z-as-channel"],
    )
    def test_reinterpreted_channel_axis_is_positional(self, tmp_path: Path, case: ReinterpretedCase) -> None:
        axes, data_axes, expected_dims, expected_channels = case
        path = tmp_path / "reinterpreted.ome.tif"
        tifffile.imwrite(path, np.zeros((2, 16, 24), dtype=np.uint8), photometric="minisblack", metadata={"axes": axes})

        result = image(path, data_axes, "global")

        assert result.dims == expected_dims
        assert result.coords["c"].values.tolist() == expected_channels

    @pytest.mark.parametrize(
        ("old", "new", "found"),
        [
            ('ID="Channel:0:1"', 'ID="Channel:0:0"', "duplicate OME channel names and IDs"),
            ('SizeC="2"', 'SizeC="2"', "1 OME channels for 2 raster channels"),
        ],
        ids=["duplicate-ids", "missing-record"],
    )
    def test_corrupt_ome_channels_on_the_channel_axis_raise(
        self, tmp_path: Path, old: str, new: str, found: str
    ) -> None:
        path = tmp_path / "corrupt.ome.tif"
        tifffile.imwrite(
            path, np.zeros((2, 16, 24), dtype=np.uint8), photometric="minisblack", metadata={"axes": "CYX"}
        )
        description = tifffile.tiffcomment(path)
        assert isinstance(description, str)
        if old == new:
            # Drop the second channel record while SizeC still declares two.
            start = description.index('<Channel ID="Channel:0:1"')
            end = description.index("</Channel>", start) + len("</Channel>")
            description = description[:start] + description[end:]
        tifffile.tiffcomment(path, description.replace(old, new))

        with pytest.raises(ReaderFormatError, match=found) as error:
            image(path, "cyx", "global")

        assert error.value.context == ReaderErrorContext("generic", "image")

    def test_multiple_series_require_an_explicit_selection(self, tmp_path: Path) -> None:
        path = tmp_path / "series.tif"
        with tifffile.TiffWriter(path) as writer:
            writer.write(np.zeros((5, 7), dtype=np.uint8), photometric="minisblack", metadata={"axes": "YX"})
            writer.write(np.ones((9, 11), dtype=np.uint8), photometric="minisblack", metadata={"axes": "YX"})

        with pytest.raises(ReaderFormatError, match="found 2 TIFF series") as error:
            image(path, "yx", "global")

        assert error.value.expected == "one TIFF series or an explicit tiff_series selection"
        np.testing.assert_array_equal(image(path, "yx", "global", tiff_series=0).data.compute(), np.zeros((1, 5, 7)))

    def test_selects_tiff_series(self, tmp_path: Path) -> None:
        path = tmp_path / "series.tif"
        first = np.arange(35, dtype=np.uint8).reshape(5, 7)
        second = np.arange(99, dtype=np.uint16).reshape(9, 11)
        with tifffile.TiffWriter(path) as writer:
            writer.write(first, photometric="minisblack", metadata={"axes": "YX"})
            writer.write(second, photometric="minisblack", metadata={"axes": "YX"})

        result = image(path, "yx", "global", tiff_series=1)

        np.testing.assert_array_equal(result.data.compute(), second[None])

    def test_applies_custom_3d_chunks(self, tmp_path: Path) -> None:
        path = tmp_path / "volume.tif"
        source = np.arange(2 * 3 * 19 * 23, dtype=np.uint16).reshape(2, 3, 19, 23)
        _write_tiff(path, source, "CZYX", compression="deflate")

        result = generic(path, data_axes="czyx", chunks=(1, 2, 8, 9), scale_factors=())

        assert isinstance(result, DataArray)
        assert result.chunksizes == {
            "c": (1, 1),
            "z": (2, 1),
            "y": (8, 8, 3),
            "x": (9, 9, 5),
        }
        np.testing.assert_array_equal(result.data.compute(), source)

    def test_default_3d_chunks_hold_one_channel_and_up_to_eight_planes(self, tmp_path: Path) -> None:
        path = tmp_path / "volume.tif"
        source = np.arange(2 * 19 * 23 * 3, dtype=np.uint16).reshape(2, 19, 23, 3)
        # Interleaved samples store all channels of a plane in each storage chunk.
        _write_tiff(path, source, "ZYXC", compression="deflate")

        result = image(path, "zyxc", "global")

        assert isinstance(result, DataArray)
        assert result.chunksizes == {
            "c": (1, 1, 1),
            "z": (2,),
            "y": (19,),
            "x": (23,),
        }
        np.testing.assert_array_equal(result.data.compute(), source.transpose(3, 0, 1, 2))

    def test_scale_factors_build_pyramid_with_exact_scale0_and_chunks_at_every_level(self, tmp_path: Path) -> None:
        path = tmp_path / "pyramid.tif"
        source = np.arange(3 * 40 * 48, dtype=np.uint16).reshape(3, 40, 48)
        _write_tiff(path, source, "CYX")

        result = generic(path, data_axes="cyx", scale_factors=(2, 2), chunks=(1, 8, 8))

        assert isinstance(result, DataTree)
        assert list(result.children) == ["scale0", "scale1", "scale2"]
        levels = [cast("DataArray", result[f"scale{index}"]["image"]) for index in range(3)]
        assert [level.shape for level in levels] == [(3, 40, 48), (3, 20, 24), (3, 10, 12)]
        assert [level.chunksizes["c"] for level in levels] == [(1, 1, 1)] * 3
        assert [max(level.chunksizes["y"] + level.chunksizes["x"]) for level in levels] == [8, 8, 8]
        np.testing.assert_array_equal(levels[0].data.compute(), source)

    def test_auto_pyramid_uses_per_axis_volume_chunks(self, tmp_path: Path) -> None:
        path = tmp_path / "volume.tif"
        source = np.arange(2 * 3 * 8 * 32, dtype=np.uint16).reshape(2, 3, 8, 32)
        _write_tiff(path, source, "CZYX")
        executed: list[object] = []

        with Callback(pretask=lambda key, *_: executed.append(key)):
            result = image(path, "czyx", "global", scale_factors="auto", chunks=(1, 2, 6, 8))

        assert not executed
        assert isinstance(result, DataTree)
        assert list(result.children) == ["scale0", "scale1", "scale2"]
        levels = [level["image"] for level in result.children.values()]
        assert [level.shape for level in levels] == [(2, 3, 8, 32), (2, 3, 8, 16), (2, 3, 8, 8)]
        assert levels[-1].chunksizes == {"c": (1, 1), "z": (2, 1), "y": (6, 2), "x": (8,)}
        np.testing.assert_array_equal(levels[0].data.compute(), source)
        np.testing.assert_array_equal(levels[-1].data.compute(), source[..., 1::4])
        transform = get_transformation(levels[-1], to_coordinate_system="global")
        assert not isinstance(transform, dict)
        np.testing.assert_array_equal(
            transform.to_affine_matrix(input_axes=("x", "y", "z"), output_axes=("x", "y", "z")),
            np.diag([4, 1, 1, 1]),
        )

    def test_selects_tiff_pyramid_level_before_model_pyramid(self, tmp_path: Path) -> None:
        path = tmp_path / "pyramid.btf"
        base = np.arange(32 * 32, dtype=np.uint16).reshape(32, 32)
        reduced = base[::2, ::2]
        with tifffile.TiffWriter(path, bigtiff=True) as writer:
            writer.write(
                base,
                tile=(16, 16),
                subifds=1,
                photometric="minisblack",
                metadata={"axes": "YX"},
            )
            writer.write(reduced, tile=(16, 16), subfiletype=1, photometric="minisblack")

        result = image(path, "yx", "global", tiff_level=1, scale_factors=[2])

        assert isinstance(result, DataTree)
        base_level = result["scale0"]["image"]
        assert base_level.shape == (1, 16, 16)
        np.testing.assert_array_equal(base_level.data.compute(), reduced[None])

    @pytest.mark.parametrize("suffix", [".png", ".jpg"])
    def test_reads_encoded_images_lazily_and_exactly(self, tmp_path: Path, suffix: str) -> None:
        path = tmp_path / f"encoded{suffix}"
        source = np.arange(9 * 11 * 3, dtype=np.uint8).reshape(9, 11, 3)
        if suffix == ".png":
            path.write_bytes(imagecodecs.png_encode(source))
            expected = imagecodecs.png_decode(path.read_bytes())
        else:
            path.write_bytes(imagecodecs.jpeg8_encode(source, level=90))
            expected = imagecodecs.jpeg8_decode(path.read_bytes())
        executed: list[object] = []

        with Callback(pretask=lambda key, *_: executed.append(key)):
            result = image(path, "yxc", "global")

        assert not executed
        # The encoded frame is one source chunk; the default splits its channels.
        assert result.chunksizes == {"c": (1, 1, 1), "y": (9,), "x": (11,)}
        assert result.coords["c"].values.tolist() == ["r", "g", "b"]
        np.testing.assert_array_equal(result.data.compute(), expected.transpose(2, 0, 1))

    @pytest.mark.parametrize(
        ("name", "samples", "data_axes", "expected"),
        [
            ("rgba.png", 4, "yxc", ["r", "g", "b", "a"]),
            ("gray-alpha.png", 2, "yxc", [0, 1]),
            ("gray.png", 1, "yx", [0]),
            ("gray.jpg", 1, "yx", [0]),
            ("rgb-as-volume.png", 3, "zyx", [0]),
        ],
    )
    def test_encoded_channels_follow_the_declared_colour_type(
        self, tmp_path: Path, name: str, samples: int, data_axes: str, expected: list[str | int]
    ) -> None:
        path = tmp_path / name
        shape = (9, 11) if samples == 1 else (9, 11, samples)
        source = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
        encode = imagecodecs.png_encode if path.suffix == ".png" else imagecodecs.jpeg8_encode
        path.write_bytes(encode(source))

        result = image(path, data_axes, "global")

        assert result.coords["c"].values.tolist() == expected

    def test_rejects_suffix_signature_mismatch(self, tmp_path: Path) -> None:
        path = tmp_path / "wrong.png"
        path.write_bytes(imagecodecs.jpeg8_encode(np.zeros((5, 7), dtype=np.uint8)))

        with pytest.raises(RasterFormatError, match="PNG signature"):
            image(path, "yx", "global")


class TestGeneric:
    """Exercise the public mixed-format reader."""

    @pytest.mark.parametrize("suffix", [".tif", ".geojson"])
    def test_preserves_literal_frame_name(self, tmp_path: Path, suffix: str) -> None:
        path = tmp_path / f"source{suffix}"
        if suffix == ".tif":
            _write_tiff(path, np.zeros((4, 5), dtype=np.uint8), "YX")
        else:
            _write_geojson(path)

        result = generic(path, data_axes="yx" if suffix == ".tif" else None, coordinate_system=" source pixels ")

        frames = get_transformation(result, get_all=True)
        assert isinstance(frames, dict)
        assert set(frames) == {" source pixels "}

    def test_reads_geojson_with_transformation(self, tmp_path: Path) -> None:
        path = tmp_path / "shapes.geojson"
        _write_geojson(path)

        result = generic(path, coordinate_system="cells")

        assert len(result) == 1
        assert get_transformation(result, to_coordinate_system="cells") is not None


class TestGenericToZarr:
    """Exercise silent library persistence."""

    def test_appending_requires_explicit_frame_and_preserves_existing_store(self, tmp_path: Path) -> None:
        path = tmp_path / "image.ome.tif"
        output = tmp_path / "output.zarr"
        source = np.arange(16 * 24, dtype=np.uint16).reshape(16, 24)
        tifffile.imwrite(
            path,
            source,
            photometric="minisblack",
            metadata={"axes": "YX", "PhysicalSizeX": 0.5, "PhysicalSizeY": 2.0},
        )
        shapes_path = tmp_path / "shapes.geojson"
        _write_geojson(shapes_path)
        generic_to_zarr(path, output, name="image", data_axes="yx")

        for frame in (None, "", " \t"):
            with pytest.raises(ValueError, match="coordinate_system"):
                generic_to_zarr(shapes_path, output, coordinate_system=frame)

            restored = SpatialData.read(output)
            assert set(restored.images) == {"image"}
            assert not restored.shapes
            existing = restored.images["image"]
            np.testing.assert_array_equal(existing.data.compute(), source[None])
            transform = get_transformation(existing, to_coordinate_system="global")
            assert not isinstance(transform, dict)
            np.testing.assert_array_equal(
                transform.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")), np.diag([0.5, 2, 1])
            )

        generic_to_zarr(shapes_path, output, coordinate_system=" source pixels ")
        restored = SpatialData.read(output)
        image_frames = get_transformation(restored.images["image"], get_all=True)
        shape_frames = get_transformation(restored.shapes["shapes"], get_all=True)
        assert isinstance(image_frames, dict)
        assert isinstance(shape_frames, dict)
        assert set(image_frames) == {"global"}
        assert set(shape_frames) == {" source pixels "}

        generic_to_zarr(shapes_path, output, name="shared", coordinate_system="global")
        restored = SpatialData.read(output)
        shared = restored.shapes["shared"]
        transform = get_transformation(shared, to_coordinate_system="global")
        assert isinstance(transform, Identity)
        polygon = shared.geometry.iloc[0]
        assert isinstance(polygon, Polygon)
        np.testing.assert_array_equal(np.asarray(polygon.exterior.coords), [[0, 0], [1, 0], [1, 1], [0, 0]])
        image_transform = get_transformation(restored.images["image"], to_coordinate_system="global")
        assert not isinstance(image_transform, dict)
        np.testing.assert_array_equal(
            image_transform.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")), np.diag([0.5, 2, 1])
        )

    @pytest.mark.parametrize(("frame", "error"), [("", ValueError), (1, TypeError)])
    def test_invalid_frame_does_not_create_store(self, tmp_path: Path, frame: object, error: type[Exception]) -> None:
        output = tmp_path / "output.zarr"

        with pytest.raises(error, match="coordinate_system"):
            generic_to_zarr(tmp_path / "missing.geojson", output, coordinate_system=cast("str", frame))

        assert not output.exists()

    def test_polygon_drop_surviving_ids_round_trip(self, tmp_path: Path) -> None:
        valid = Polygon([(0, 0), (2, 0), (0, 2)])
        invalid = Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])
        path = write_geojson(tmp_path / "shapes.geojson", [valid, invalid, valid])
        output = tmp_path / "output.zarr"

        generic_to_zarr(path, output, invalid_geometries="drop")

        assert SpatialData.read(output).shapes["shapes"].index.tolist() == [0, 2]

    @pytest.mark.parametrize(
        ("identifiers", "dtype"),
        [(["NA", "dropped", "007", "細胞"], "str"), ([2**63 - 1, 8, -(2**63), 2**53 + 1], "int64")],
    )
    def test_feature_ids_round_trip_and_link_to_a_table(
        self, tmp_path: Path, identifiers: list[str | int], dtype: str
    ) -> None:
        left = Polygon([(8, 0), (9, 0), (8, 1)])
        invalid = Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])
        middle = Polygon([(4, 0), (5, 0), (4, 1)])
        right = Polygon([(2, 0), (3, 0), (2, 1)])
        path = write_geojson(tmp_path / "shapes.geojson", [left, invalid, middle, right], feature_ids=identifiers)
        output = tmp_path / "output.zarr"
        retained = [identifiers[0], *identifiers[2:]]

        generic_to_zarr(path, output, use_feature_ids=True, invalid_geometries="drop")
        stored = SpatialData.read(output)
        frame = stored.shapes["shapes"]
        assert frame.index.tolist() == retained
        assert frame.index.dtype == dtype
        np.testing.assert_array_equal(frame.bounds["minx"], [8, 4, 2])

        table = AnnData(obs={"region": ["shapes"] * 3, "feature_id": retained[::-1], "score": [30, 20, 10]})
        table.strings_to_categoricals()
        stored.tables["table"] = parse_linked_table(
            table,
            TableLinkage(("shapes",), "region", "feature_id"),
            context=ReaderErrorContext("generic", "linkage test"),
            expected_instance_ids={"shapes": frame.index},
        )
        stored.write_element("table")

        reopened = SpatialData.read(output)
        matched = match_table_to_element(reopened, "shapes")
        assert matched.obs["feature_id"].tolist() == retained
        assert matched.obs["score"].tolist() == [10, 20, 30]

    def test_duplicate_feature_ids_do_not_create_a_store(self, tmp_path: Path) -> None:
        valid = Polygon([(0, 0), (2, 0), (0, 2)])
        path = write_geojson(tmp_path / "shapes.geojson", [valid, valid], feature_ids=["same", "same"])
        output = tmp_path / "output.zarr"

        with pytest.raises(ReaderFormatError, match="duplicate Feature id"):
            generic_to_zarr(path, output, use_feature_ids=True)

        assert not output.exists()

    def test_round_trips_exact_pixels_without_stdout(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        path = tmp_path / "image.png"
        output = tmp_path / "output.zarr"
        source = np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3)
        path.write_bytes(imagecodecs.png_encode(source))

        generic_to_zarr(path, output, data_axes="yxc")

        assert capsys.readouterr().out == ""

        spatial_data = SpatialData.read(output)
        result = cast("DataArray", spatial_data["image"])
        np.testing.assert_array_equal(result.data.compute(), source.transpose(2, 0, 1))

    def test_writes_explicit_codecs_when_creating_and_appending(self, tmp_path: Path) -> None:
        path = tmp_path / "image.png"
        output = tmp_path / "output.zarr"
        source = np.full((6, 8), 37, dtype=np.uint16)
        path.write_bytes(imagecodecs.png_encode(source))

        generic_to_zarr(path, output, data_axes="yx", scale_factors=(2,), raster_compressor={"zstd": 3})
        generic_to_zarr(
            path,
            output,
            name="append",
            data_axes="yx",
            coordinate_system="global",
            scale_factors=(),
            raster_compressor={"lz4": 5},
        )

        for level in ("s0", "s1"):
            array = zarr.open_array(output, path=f"images/image/{level}", mode="r")
            (compressor,) = array.compressors
            assert isinstance(compressor, ZstdCodec)
            assert compressor.level == 3
        array = zarr.open_array(output, path="images/append/s0", mode="r")
        (compressor,) = array.compressors
        assert isinstance(compressor, BloscCodec)
        assert compressor.cname == "lz4"
        assert compressor.clevel == 5

        reopened = SpatialData.read(output)
        pyramid, appended = reopened.images["image"], reopened.images["append"]
        assert isinstance(pyramid, DataTree)
        assert isinstance(appended, DataArray)
        for level in (pyramid["scale0"]["image"], appended):
            assert level.dtype == source.dtype
            np.testing.assert_array_equal(level.to_numpy(), source[None])

    @pytest.mark.parametrize("encoding", [None, "WKB", "geoarrow"])
    def test_writes_geometry_encoding_when_creating_and_appending(
        self, tmp_path: Path, encoding: Literal["WKB", "geoarrow"] | None
    ) -> None:
        geometries = [box(0, 0, 1, 1), MultiPolygon([box(2, 0, 3, 1), box(4, 0, 5, 1)])]
        source = write_geojson(tmp_path / "shapes.geojson", geometries, feature_ids=["007", "alpha"])
        output = tmp_path / "output.zarr"

        generic_to_zarr(source, output, use_feature_ids=True, shapes_geometry_encoding=encoding)
        generic_to_zarr(
            source,
            output,
            name="append",
            coordinate_system="global",
            use_feature_ids=True,
            shapes_geometry_encoding=encoding,
        )

        reopened = SpatialData.read(output)
        expected_encoding = "multipolygon" if encoding == "geoarrow" else "WKB"
        expected_types = ["MultiPolygon" if encoding == "geoarrow" else "Polygon", "MultiPolygon"]
        for name in ("shapes", "append"):
            parquet = next((output / "shapes" / name).glob("*.parquet"))
            metadata = pq.read_metadata(parquet).metadata
            assert metadata is not None
            assert json.loads(metadata[b"geo"])["columns"]["geometry"]["encoding"] == expected_encoding
            shapes = reopened.shapes[name]
            assert shapes.index.tolist() == ["007", "alpha"]
            assert shapes.geom_type.tolist() == expected_types
            assert all(actual.equals(expected) for actual, expected in zip(shapes.geometry, geometries, strict=True))
            assert get_transformation(shapes, get_all=True) == {"global": Identity()}

    @pytest.mark.parametrize("duplicate", ["regions", "REGIONS"])
    def test_appends_geojson_and_rejects_duplicate_before_parsing(
        self,
        tmp_path: Path,
        mocker: MockerFixture,
        duplicate: str,
    ) -> None:
        image_path = tmp_path / "image.png"
        shapes_path = tmp_path / "shapes.geojson"
        output = tmp_path / "output.zarr"
        image_path.write_bytes(imagecodecs.png_encode(np.zeros((5, 7), dtype=np.uint8)))
        _write_geojson(shapes_path)
        generic_to_zarr(image_path, output, data_axes="yx")

        generic_to_zarr(shapes_path, output, name="regions", coordinate_system="global")

        spatial_data = SpatialData.read(output)
        assert set(spatial_data.images) == {"image"}
        assert set(spatial_data.shapes) == {"regions"}

        parse = mocker.patch("spatialdata_io.converters.generic_to_zarr.generic")
        with pytest.raises(ValueError, match="already exists"):
            generic_to_zarr(tmp_path / "missing.png", output, name=duplicate, data_axes="yx")

        parse.assert_not_called()


@pytest.mark.cli
class TestReadGenericWrapper:
    """Exercise CLI validation and TIFF selection forwarding."""

    def test_writes_auto_pyramid(self, tmp_path: Path, runner: CliRunner) -> None:
        path = tmp_path / "slide.tif"
        output = tmp_path / "output.zarr"
        source = np.arange(8 * 32, dtype=np.uint16).reshape(8, 32)
        _write_tiff(path, source, "YX")

        result = runner.invoke(
            generic_command,
            ["-i", str(path), "-o", str(output), "--data-axes", "yx", "--scale-factors", "auto", "--chunks", "8"],
        )

        assert result.exit_code == 0, (result.output, result.exception)
        stored = SpatialData.read(output).images["slide"]
        assert isinstance(stored, DataTree)
        assert [level["image"].shape for level in stored.children.values()] == [(1, 8, 32), (1, 8, 16), (1, 8, 8)]
        np.testing.assert_array_equal(stored["scale2"]["image"].data.compute(), source[None, :, 1::4])

    @pytest.mark.parametrize("coordinate_system", ["", " \t"])
    def test_rejects_blank_frame_without_changing_store(
        self, tmp_path: Path, runner: CliRunner, coordinate_system: str
    ) -> None:
        path = tmp_path / "shapes.geojson"
        _write_geojson(path)
        output = tmp_path / "output.zarr"
        generic_to_zarr(path, output, name="existing", coordinate_system=" source pixels ")

        result = runner.invoke(
            generic_command,
            ["--input", str(path), "--output", str(output), "--coordinate-system", coordinate_system],
        )

        assert isinstance(result.exception, ValueError)
        assert "coordinate_system" in str(result.exception)
        assert result.exit_code != 0
        assert not result.output
        restored = SpatialData.read(output)
        assert set(restored.shapes) == {"existing"}
        frames = get_transformation(restored.shapes["existing"], get_all=True)
        assert isinstance(frames, dict)
        assert set(frames) == {" source pixels "}

    def test_writes_selected_tiff_series(
        self,
        tmp_path: Path,
        runner: CliRunner,
    ) -> None:
        path = tmp_path / "series.tif"
        output = tmp_path / "output.zarr"
        first = np.arange(35, dtype=np.uint8).reshape(5, 7)
        second = np.arange(99, dtype=np.uint16).reshape(9, 11)
        with tifffile.TiffWriter(path) as writer:
            writer.write(first, photometric="minisblack", metadata={"axes": "YX"})
            writer.write(second, photometric="minisblack", metadata={"axes": "YX"})

        result = runner.invoke(
            generic_command,
            [
                "--input",
                str(path),
                "--output",
                str(output),
                "--data-axes",
                "yx",
                "--coordinate-system",
                " source pixels ",
                "--tiff-series",
                "1",
                "--scale-factors",
                "none",
                "--chunks",
                "1",
                "--chunks",
                "4",
                "--chunks",
                "5",
            ],
        )

        assert result.exit_code == 0, result.output
        assert f"Data written to {output}" in result.output

        spatial_data = SpatialData.read(output)
        stored = cast("DataArray", spatial_data["series"])
        frames = get_transformation(stored, get_all=True)
        assert isinstance(frames, dict)
        assert set(frames) == {" source pixels "}
        assert stored.chunksizes == {"c": (1,), "y": (4, 4, 1), "x": (5, 5, 1)}
        np.testing.assert_array_equal(stored.data.compute(), second[None])

    def test_reports_invalid_axes_from_reader(self, tmp_path: Path, runner: CliRunner) -> None:
        path = tmp_path / "image.png"
        output = tmp_path / "output.zarr"
        path.write_bytes(imagecodecs.png_encode(np.zeros((5, 7), dtype=np.uint8)))

        result = runner.invoke(
            generic_command,
            ["--input", str(path), "--output", str(output), "--data-axes", "invalid"],
        )

        assert result.exit_code != 0
        assert isinstance(result.exception, ValueError)
        assert "data_axes" in str(result.exception)

    def test_appends_geojson_with_custom_name_and_feature_ids(self, tmp_path: Path, runner: CliRunner) -> None:
        image_path = tmp_path / "image.png"
        shapes_path = tmp_path / "shapes.geojson"
        output = tmp_path / "output.zarr"
        image_path.write_bytes(imagecodecs.png_encode(np.zeros((5, 7), dtype=np.uint8)))
        _write_geojson(shapes_path)

        create = runner.invoke(
            generic_command,
            ["--input", str(image_path), "--output", str(output), "--data-axes", "yx"],
        )
        assert create.exit_code == 0, create.output

        append = runner.invoke(
            generic_command,
            [
                "--input",
                str(shapes_path),
                "--output",
                str(output),
                "--name",
                "regions",
                "--coordinate-system",
                "global",
                "--use-feature-ids",
                "--shapes-geometry-encoding",
                "geoarrow",
            ],
        )

        assert append.exit_code == 0, append.output
        assert f"Element regions written to {output}" in append.output

        parquet = next((output / "shapes" / "regions").glob("*.parquet"))
        metadata = pq.read_metadata(parquet).metadata
        assert metadata is not None
        assert json.loads(metadata[b"geo"])["columns"]["geometry"]["encoding"] == "polygon"

        spatial_data = SpatialData.read(output)
        assert set(spatial_data.images) == {"image"}
        assert set(spatial_data.shapes) == {"regions"}
        assert spatial_data.shapes["regions"].index.tolist() == ["vendor-0"]


@pytest.mark.parametrize("compression", [None, "deflate"])
def test_strip_crop_respects_output_rows(tmp_path: Path, mocker: MockerFixture, compression: str | None) -> None:
    path = tmp_path / "strips.tif"
    values = np.arange(1024 * 1536, dtype=np.uint16).reshape(1024, 1536)
    tifffile.imwrite(path, values, rowsperstrip=16, compression=compression)
    raster = generic(path, data_axes="yx", chunks=(1, 128, 128), scale_factors=())
    decoded = mocker.spy(tiff_read, "_read_tiff_selection")
    np.testing.assert_array_equal(
        raster.data[0, 300:304, 520:524].compute(scheduler="synchronous"), values[300:304, 520:524]
    )
    assert decoded.call_count == 1
    assert decoded.spy_return.nbytes == 128 * 1536 * values.itemsize
