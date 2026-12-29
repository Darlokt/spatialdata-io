"""Native grids, coordinates, feature identities and persisted elements from public Python calls."""

from __future__ import annotations

import json
import struct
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
from zarr.storage import LocalStore

import spatialdata_io.readers._utils.image.tiff.read as tiff_read
from spatialdata_io.converters.generic_to_zarr import generic_to_zarr
from spatialdata_io.readers._utils.errors import RasterFormatError, ReaderFormatError
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.membership import TableLinkage
from spatialdata_io.readers.generic import generic, geojson, image
from tests.integration._coordinates import before_and_after, check_grid, check_mapping
from tests.integration.readers.generic._fixtures import (
    write_bigtiff,
    write_geojson,
    write_linked_markers,
    write_markers,
    write_rounded_ome,
    write_series,
    write_tiff,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal

    from pytest_mock import MockerFixture

    from tests.integration._docstrings import RunDocstring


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
            image(path, data_axes="xy", coordinate_system="sample")
        assert any(str(path) in note for note in caught.value.__notes__)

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

        result = image(path, data_axes="zyx", coordinate_system="sample")

        for data in before_and_after(SpatialData(images={"volume": result}), tmp_path / "volume.zarr"):
            volume = data.images["volume"]
            if physical_z is None:
                check_grid(volume, "sample", first=(0.5, 0.5, 0.5), spacing=(1, 1, 1))
            else:
                check_grid(volume, "sample", first=(0.25, 1, 1.5), spacing=(0.5, 2, 3))

    def test_ome_calibration_uses_selected_series(self, tmp_path: Path) -> None:
        path = tmp_path / "series.ome.tif"
        write_series(path)
        with pytest.raises(ReaderFormatError, match="tiff_series"):
            image(path, data_axes="yx", coordinate_system="sample")
        first = image(path, data_axes="yx", coordinate_system="sample", tiff_series=0)
        np.testing.assert_array_equal(first.data.compute(), np.full((1, 16, 24), 31))
        result = image(path, data_axes="yx", coordinate_system="sample", tiff_series=1)
        np.testing.assert_array_equal(result.data.compute(), np.full((1, 17, 24), 32))

        for data in before_and_after(SpatialData(images={"section": result}), tmp_path / "series.zarr"):
            check_grid(data.images["section"], "sample", first=(1, 1), spacing=(2, 2))

    def test_ome_axis_reinterpretation_retains_pixels(self, tmp_path: Path) -> None:
        path = tmp_path / "image.ome.tif"
        tifffile.imwrite(
            path,
            np.zeros((16, 24), dtype=np.uint8),
            photometric="minisblack",
            metadata={"axes": "YX", "PhysicalSizeX": 0.5, "PhysicalSizeY": 2.0},
        )

        result = image(path, data_axes="xy", coordinate_system="sample")

        transform = get_transformation(result, to_coordinate_system="sample")
        assert not isinstance(transform, dict)
        np.testing.assert_array_equal(
            transform.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")), np.eye(3)
        )

    def test_calibrated_stored_ome_level_with_rounded_dimensions_retains_pixel_identity(self, tmp_path: Path) -> None:
        path = tmp_path / "rounded.ome.tif"
        reduced = write_rounded_ome(path)
        executed: list[object] = []

        with Callback(pretask=lambda key, *_: executed.append(key)):
            result = image(path, data_axes="yx", coordinate_system="sample", tiff_level=1)

        assert not executed
        assert isinstance(result, DataArray)
        assert result.dims == ("c", "y", "x")
        assert result.shape == (1, 17, 24)
        assert result.dtype == np.dtype(np.uint16)
        for data in before_and_after(SpatialData(images={"reduced": result}), tmp_path / "reduced.zarr"):
            check_grid(data.images["reduced"], "sample", first=(0.5, 0.5), spacing=(1, 1))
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
            result = generic(path, coordinate_system="global", data_axes="cyx", scale_factors=(2, 2), chunks=(1, 8, 8))

        assert not executed
        assert isinstance(result, DataTree)
        target = tmp_path / "pyramid.zarr"
        SpatialData(images={"image": result}).write(target)
        restored = read_zarr(target).images["image"]
        assert isinstance(restored, DataTree)

        for pyramid in (result, restored):
            check_grid(pyramid, "global", first=(0.25, 1), spacing=(0.5, 2))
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
        result = SpatialData(images={"image": image(path, data_axes="yx", coordinate_system="global")})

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

        result = image(path, data_axes="yx", coordinate_system="global")

        assert isinstance(result, DataArray)
        assert result.dims == ("c", "y", "x")
        np.testing.assert_array_equal(result.data.compute(), source)

    def test_permutation_and_orientation_are_storage_based(self, tmp_path: Path) -> None:
        path = tmp_path / "oriented.tif"
        values = np.arange(19 * 23, dtype=np.uint16).reshape(19, 23)
        tifffile.imwrite(path, values, extratags=[(274, "H", 1, 6, False)])
        result = image(path, data_axes="xy", coordinate_system="pixels")
        np.testing.assert_array_equal(result.data.compute(), values.T[None])
        assert get_transformation(result, get_all=True) == {"pixels": Identity()}
        volume = tmp_path / "permuted.tif"
        source = np.arange(23 * 19 * 3 * 2, dtype=np.uint16).reshape(23, 19, 3, 2)
        write_tiff(volume, source, "XYCZ", compression="deflate")
        transposed = image(volume, data_axes="xycz", coordinate_system="cells")
        assert transposed.dims == ("c", "z", "y", "x")
        np.testing.assert_array_equal(transposed.data.compute(), source.transpose(2, 3, 1, 0))

    def test_tiled_crop_is_lazy_and_bounded(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = tmp_path / "tiles.tif"
        values = np.arange(384 * 512, dtype=np.uint16).reshape(384, 512)
        tifffile.imwrite(path, values, tile=(64, 64), compression="deflate")
        tasks: list[object] = []
        with Callback(pretask=lambda key, *_: tasks.append(key)):
            result = image(path, data_axes="yx", coordinate_system="pixels", chunks=(1, 64, 64), scale_factors=())
        assert not tasks
        decoder = mocker.spy(tiff_read, "_read_tiff_selection")
        crop = result.data[0, 66:73, 124:135].compute(scheduler="synchronous")
        np.testing.assert_array_equal(crop, values[66:73, 124:135])
        assert sum(part.nbytes for part in decoder.spy_return_list) == 2 * 64 * 64 * values.itemsize

    def test_readers_agree_on_mixed_units_and_channel_order(self, tmp_path: Path) -> None:
        path = tmp_path / "markers.ome.TIF"
        values = write_markers(path)
        for result in (
            image(path, data_axes="cyx", coordinate_system="global"),
            generic(path, coordinate_system="global", data_axes="cyx"),
        ):
            assert isinstance(result, DataArray)
            np.testing.assert_array_equal(result.data.compute(), values)
            assert result.c.values.tolist() == ["Zn", "A", "F"]
            transform = get_transformation(result, to_coordinate_system="global")
            assert not isinstance(transform, dict)
            affine = transform.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))
            np.testing.assert_allclose(affine @ [6.5, 7.5, 1], [3.25, 15, 1])

    @pytest.mark.parametrize(
        ("photometric", "expected"),
        [("rgb", ["r", "g", "b"]), ("minisblack", [f"Channel:0:0:sample:{index}" for index in range(3)])],
    )
    def test_ome_samples_are_named_by_colour_or_channel_record(
        self, tmp_path: Path, photometric: str, expected: list[str]
    ) -> None:
        path = tmp_path / "samples.ome.tif"
        source = np.arange(16 * 24 * 3, dtype=np.uint8).reshape(16, 24, 3)
        tifffile.imwrite(path, source, photometric=photometric, planarconfig="contig", metadata={"axes": "YXS"})
        with tifffile.TiffFile(path) as tiff:
            assert tiff.series[0].axes == "YXS"

        result = image(path, data_axes="YXC", coordinate_system="global")

        assert result.dims == ("c", "y", "x")
        assert result.coords["c"].values.tolist() == expected
        np.testing.assert_array_equal(result.data.compute(), source.transpose(2, 0, 1))

    def test_rgb_samples_next_to_a_channel_axis_keep_their_colour(self, tmp_path: Path) -> None:
        # OME records describe the C axis read as Z, so only the declared colour names the samples.
        path = tmp_path / "stack.ome.tif"
        source = np.arange(2 * 16 * 24 * 3, dtype=np.uint8).reshape(2, 16, 24, 3)
        tifffile.imwrite(path, source, photometric="rgb", metadata={"axes": "CYXS"})

        result = image(path, data_axes="zyxc", coordinate_system="global")

        assert result.dims == ("c", "z", "y", "x")
        assert result.coords["c"].values.tolist() == ["r", "g", "b"]
        np.testing.assert_array_equal(result.data.compute(), source.transpose(3, 0, 1, 2))

    @pytest.mark.parametrize(
        ("shape", "axes", "samples", "size_c"),
        [
            ((3, 16, 24), "zyx", 1, 3),  # Missing a Channel record when reinterpreting C as Z.
            ((2, 16, 24, 3), "zyxc", 3, 7),  # Two RGB planes account for six samples.
        ],
    )
    def test_ome_channels_are_checked_before_axis_reinterpretation(
        self, tmp_path: Path, shape: tuple[int, ...], axes: str, samples: int, size_c: int
    ) -> None:
        path = tmp_path / "conflict.ome.tif"
        xml = f"""<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06"><Image ID="Image:0">
        <Pixels ID="Pixels:0" Type="uint8" DimensionOrder="XYCZT"
                SizeX="24" SizeY="16" SizeC="{size_c}" SizeT="1" SizeZ="1">
        <Channel ID="Channel:0" SamplesPerPixel="{samples}"/>
        <Channel ID="Channel:1" SamplesPerPixel="{samples}"/>
        <TiffData IFD="0" PlaneCount="{shape[0]}"/></Pixels></Image></OME>"""
        tifffile.imwrite(
            path,
            np.zeros(shape, dtype=np.uint8),
            photometric="rgb" if samples == 3 else "minisblack",
            metadata=None,
            description=xml,
        )
        with pytest.raises(ReaderFormatError, match=rf"2 OME channels.*SizeC={size_c}") as caught:
            image(path, coordinate_system="pixels", data_axes=axes)
        assert any(str(path) in note for note in caught.value.__notes__)

    def test_reinterpreted_channel_axis_is_positional(self, tmp_path: Path) -> None:
        path = tmp_path / "markers.ome.tif"
        values = write_markers(path)
        volume = image(path, coordinate_system="pixels", data_axes="zyx")
        assert volume.dims == ("c", "z", "y", "x")
        assert volume.c.values.tolist() == [0]
        np.testing.assert_array_equal(volume.data.compute(), values[None])
        assert get_transformation(volume, get_all=True) == {"pixels": Identity()}

    @pytest.mark.parametrize(("photometric", "names"), [("rgb", ["r", "g", "b"]), ("minisblack", [0, 1, 2])])
    def test_planar_rgb_and_three_markers(self, tmp_path: Path, photometric: str, names: list[str | int]) -> None:
        path = tmp_path / "planes.tif"
        data = np.arange(3 * 16 * 24, dtype=np.uint16).reshape(3, 16, 24)
        tifffile.imwrite(path, data, photometric=photometric, planarconfig="separate", metadata=None)
        result = image(path, coordinate_system="pixels", data_axes="cyx")
        assert result.c.values.tolist() == names
        np.testing.assert_array_equal(result.data.compute(), data)

    def test_applies_custom_3d_chunks(self, tmp_path: Path) -> None:
        path = tmp_path / "volume.tif"
        source = np.arange(2 * 3 * 19 * 23, dtype=np.uint16).reshape(2, 3, 19, 23)
        write_tiff(path, source, "CZYX", compression="deflate")

        result = generic(path, coordinate_system="global", data_axes="czyx", chunks=(1, 2, 8, 9), scale_factors=())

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
        source = np.arange(9 * 19 * 23 * 3, dtype=np.uint16).reshape(9, 19, 23, 3)
        # Interleaved samples store all channels of a plane in each storage chunk.
        write_tiff(path, source, "ZYXC", compression="deflate")

        result = image(path, data_axes="zyxc", coordinate_system="global")

        assert isinstance(result, DataArray)
        assert result.chunksizes == {
            "c": (1, 1, 1),
            "z": (8, 1),
            "y": (19,),
            "x": (23,),
        }
        np.testing.assert_array_equal(result.data.compute(), source.transpose(3, 0, 1, 2))

    def test_auto_pyramid_uses_per_axis_volume_chunks(self, tmp_path: Path) -> None:
        path = tmp_path / "volume.tif"
        source = np.arange(2 * 3 * 8 * 32, dtype=np.uint16).reshape(2, 3, 8, 32)
        write_tiff(path, source, "CZYX")
        executed: list[object] = []

        with Callback(pretask=lambda key, *_: executed.append(key)):
            result = image(
                path, data_axes="czyx", coordinate_system="global", scale_factors="auto", chunks=(1, 2, 6, 8)
            )

        assert not executed
        assert isinstance(result, DataTree)
        assert list(result.children) == ["scale0", "scale1", "scale2"]
        levels = [level["image"] for level in result.children.values()]
        assert [level.shape for level in levels] == [(2, 3, 8, 32), (2, 3, 8, 16), (2, 3, 8, 8)]
        assert levels[-1].chunksizes == {"c": (1, 1), "z": (2, 1), "y": (6, 2), "x": (8,)}
        np.testing.assert_array_equal(levels[0].data.compute(), source)
        transform = get_transformation(levels[-1], to_coordinate_system="global")
        assert not isinstance(transform, dict)
        np.testing.assert_array_equal(
            transform.to_affine_matrix(input_axes=("x", "y", "z"), output_axes=("x", "y", "z")),
            np.diag([4, 1, 1, 1]),
        )

    def test_selects_tiff_pyramid_level_before_model_pyramid(self, tmp_path: Path) -> None:
        path = tmp_path / "pyramid.btf"
        reduced = write_bigtiff(path)
        result = image(path, data_axes="yx", coordinate_system="global", tiff_level=1, scale_factors=[2])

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
            result = image(path, data_axes="yxc", coordinate_system="global")

        assert not executed
        # The encoded frame is one source chunk; the default splits its channels.
        assert result.chunksizes == {"c": (1, 1, 1), "y": (9,), "x": (11,)}
        assert result.coords["c"].values.tolist() == ["r", "g", "b"]
        np.testing.assert_array_equal(result.data.compute(), expected.transpose(2, 0, 1))

    def test_rejects_suffix_signature_mismatch(self, tmp_path: Path) -> None:
        path = tmp_path / "wrong.png"
        path.write_bytes(imagecodecs.jpeg8_encode(np.zeros((5, 7), dtype=np.uint8)))

        with pytest.raises(RasterFormatError, match="PNG signature"):
            image(path, data_axes="yx", coordinate_system="global")


class TestPolygons:
    def test_direct_and_general_readers_agree(self, tmp_path: Path) -> None:
        path = write_geojson(tmp_path / "shapes.GEOJSON", [box(1, 2, 3, 4)])
        for result in (
            generic(path, coordinate_system=" source pixels "),
            geojson(path, coordinate_system=" source pixels "),
        ):
            assert result.geometry.iloc[0].equals_exact(box(1, 2, 3, 4), 0)
            assert get_transformation(result, get_all=True) == {" source pixels ": Identity()}

    def test_polygon_drop_surviving_ids_round_trip(self, tmp_path: Path) -> None:
        valid = Polygon([(0, 0), (2, 0), (0, 2)])
        invalid = Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])
        path = write_geojson(tmp_path / "shapes.geojson", [valid, invalid, valid])
        output = tmp_path / "output.zarr"

        generic_to_zarr(path, output=output, coordinate_system="global", invalid_geometries="drop")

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

        generic_to_zarr(
            path, output=output, coordinate_system="global", use_feature_ids=True, invalid_geometries="drop"
        )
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
            expected_instance_ids={"shapes": frame.index},
        )
        stored.write_element("table")
        raster = tmp_path / "additional.ome.tif"
        pixels = write_markers(raster)
        generic_to_zarr(raster, output=output, append=True, coordinate_system="other", data_axes="cyx")

        reopened = SpatialData.read(output)
        np.testing.assert_array_equal(reopened.images["image"].data.compute(), pixels)
        matched = match_table_to_element(reopened, "shapes")
        assert matched.obs["feature_id"].tolist() == retained
        assert matched.obs["score"].tolist() == [10, 20, 30]

    def test_duplicate_feature_ids_do_not_create_a_store(self, tmp_path: Path) -> None:
        valid = Polygon([(0, 0), (2, 0), (0, 2)])
        path = write_geojson(tmp_path / "shapes.geojson", [valid, valid], feature_ids=["same", "same"])
        output = tmp_path / "output.zarr"

        with pytest.raises(ReaderFormatError, match="duplicate Feature id"):
            generic_to_zarr(path, output=output, coordinate_system="global", use_feature_ids=True)

        assert not output.exists()


class TestPersistence:
    def test_append_preserves_existing_reader_provenance(self, tmp_path: Path) -> None:
        regions = write_geojson(tmp_path / "regions.geojson", [box(2, 5, 7, 9)])
        output = tmp_path / "sample.zarr"
        host = SpatialData(
            shapes={"regions": geojson(regions, coordinate_system="slide")},
            attrs={
                "spatialdata_io": {"reader": "original", "package_version": "1.2.3", "format_version": "4"},
                "original": {"sample_id": "007"},
            },
        )
        host.write(output)
        path = tmp_path / "markers.ome.tif"
        write_markers(path)
        generic_to_zarr(path, output=output, append=True, coordinate_system="slide", data_axes="cyx")

        reopened = read_zarr(output)
        assert reopened.attrs == host.attrs
        assert list(reopened.images) == ["image"]
        assert list(reopened.shapes) == ["regions"]
        for data in (host, reopened):
            shapes = data.shapes["regions"]
            polygon = shapes.geometry.iloc[0]
            assert isinstance(polygon, Polygon)
            transform = get_transformation(shapes, "slide")
            assert not isinstance(transform, dict)
            check_mapping(
                transform,
                np.asarray(polygon.exterior.coords),
                np.asarray(box(2, 5, 7, 9).exterior.coords),
            )
        check_grid(reopened.images["image"], "slide", first=(0.25, 1), spacing=(0.5, 2))

    def test_round_trips_exact_pixels_without_stdout(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        path = tmp_path / "image.png"
        output = tmp_path / "output.zarr"
        source = np.arange(5 * 7 * 3, dtype=np.uint8).reshape(5, 7, 3)
        path.write_bytes(imagecodecs.png_encode(source))

        generic_to_zarr(path, output=output, coordinate_system="global", data_axes="yxc")

        assert capsys.readouterr().out == ""

        spatial_data = SpatialData.read(output)
        result = cast("DataArray", spatial_data["image"])
        np.testing.assert_array_equal(result.data.compute(), source.transpose(2, 0, 1))

    def test_writes_explicit_codecs_when_creating_and_appending(self, tmp_path: Path) -> None:
        path = tmp_path / "image.png"
        output = tmp_path / "output.zarr"
        source = np.full((6, 8), 37, dtype=np.uint16)
        path.write_bytes(imagecodecs.png_encode(source))

        compression: dict[Literal["lz4", "zstd"], int] = {"zstd": 3}
        generic_to_zarr(
            path,
            output=output,
            coordinate_system="global",
            data_axes="yx",
            scale_factors=(2,),
            raster_compressor=compression,
        )
        generic_to_zarr(
            path,
            output=output,
            append=True,
            name="append",
            data_axes="yx",
            coordinate_system="global",
            scale_factors=(),
            raster_compressor={"lz4": 5},
        )

        assert compression == {"zstd": 3}
        with LocalStore(output, read_only=True) as store:
            for level in ("s0", "s1"):
                array = zarr.open_array(store, path=f"images/image/{level}", mode="r")
                (compressor,) = array.compressors
                assert isinstance(compressor, ZstdCodec)
                assert compressor.level == 3
            array = zarr.open_array(store, path="images/append/s0", mode="r")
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

        generic_to_zarr(
            source, output=output, coordinate_system="global", use_feature_ids=True, shapes_geometry_encoding=encoding
        )
        generic_to_zarr(
            source,
            output=output,
            append=True,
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


@pytest.mark.parametrize("compression", [None, "deflate"])
def test_strip_crop_respects_output_rows(tmp_path: Path, mocker: MockerFixture, compression: str | None) -> None:
    path = tmp_path / "strips.tif"
    values = np.arange(1024 * 1536, dtype=np.uint16).reshape(1024, 1536)
    tifffile.imwrite(path, values, rowsperstrip=16, compression=compression)
    raster = generic(path, coordinate_system="global", data_axes="xy", chunks=(1, 64, 128), scale_factors=())
    decoded = mocker.spy(tiff_read, "_read_tiff_selection")
    np.testing.assert_array_equal(
        raster.data[0, 300:304, 520:524].compute(scheduler="synchronous"), values.T[300:304, 520:524]
    )
    assert sum(part.nbytes for part in decoded.spy_return_list) == 128 * 1536 * values.itemsize


def test_linked_native_grid_and_member_identity(tmp_path: Path) -> None:
    path = tmp_path / "entry.ome.tif"
    output = tmp_path / "linked.zarr"
    write_linked_markers(path, incompatible=True)
    with pytest.raises(RasterFormatError, match=r"peer.ome.tif.*IFD 1.*segments"):
        generic_to_zarr(path, output=output, coordinate_system="pixels", data_axes="cyx")
    assert not output.exists()
    expected = write_linked_markers(path, incompatible=False)
    generic_to_zarr(path, output=output, coordinate_system="pixels", data_axes="cyx")
    path.unlink()
    path.with_name("peer.ome.tif").unlink()
    restored = read_zarr(output).images["image"]
    assert restored.c.values.tolist() == ["Zn", "A", "F"]
    np.testing.assert_array_equal(restored.data.compute(), expected)


def test_docstring_generic(tmp_path: Path, run_docstring: RunDocstring) -> None:
    write_markers(tmp_path / "slide.ome.tif")
    write_geojson(tmp_path / "regions.geojson", [box(0, 0, 1, 1), box(3, 3, 5, 5)], feature_ids=["roi-2", "roi-1"])
    run_docstring(generic)


def test_docstring_image(tmp_path: Path, run_docstring: RunDocstring) -> None:
    write_markers(tmp_path / "slide.ome.tif")
    run_docstring(image)


def test_docstring_geojson(tmp_path: Path, run_docstring: RunDocstring) -> None:
    write_geojson(tmp_path / "regions.geojson", [box(0, 0, 1, 1), box(3, 3, 5, 5)], feature_ids=["roi-2", "roi-1"])
    run_docstring(geojson)


def test_docstring_generic_to_zarr(tmp_path: Path, run_docstring: RunDocstring) -> None:
    write_tiff(tmp_path / "slide.tif", np.arange(24, dtype=np.uint16).reshape(2, 3, 4), "CYX")
    write_geojson(tmp_path / "regions.geojson", [box(0, 0, 2, 2)])
    run_docstring(generic_to_zarr)


def test_truncated_tiff_has_reader_context(tmp_path: Path) -> None:
    path = tmp_path / "truncated.tif"
    path.write_bytes(b"II*\x00")
    with pytest.raises(struct.error) as error:
        image(path, coordinate_system="pixels", data_axes="yx")
    assert any("generic" in note and str(path) in note for note in error.value.__notes__)
