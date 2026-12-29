"""Steinbock scientific channels, calibration and native-grid execution."""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING

import numpy as np
import pytest
import tifffile
from dask.callbacks import Callback
from spatialdata.transformations import get_transformation
from xarray import DataArray, DataTree

import spatialdata_io.readers._utils.image.tiff.read as tiff_dask
from spatialdata_io import steinbock
from spatialdata_io.readers._utils.errors import ReaderFormatError
from tests._assertions import json_object

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


class TestReadRaster:
    """Require declared scientific axes and one full-resolution TIFF series."""

    def test_malformed_tiff_context(self, tmp_path: Path) -> None:
        path, _ = _pair(tmp_path)
        path.write_bytes(b"not TIFF")

        with pytest.raises(ValueError, match=r"TIFF") as caught:
            steinbock(tmp_path, elements=["fullres_image"])

        assert any("steinbock" in note and str(path) in note for note in caught.value.__notes__)

    def test_multiple_series_rejected(self, tmp_path: Path) -> None:
        path, _ = _pair(tmp_path)
        with tifffile.TiffWriter(path, ome=False) as writer:
            writer.write(np.zeros((8, 10), dtype=np.uint16))
            writer.write(np.ones((6, 7), dtype=np.uint16))

        with pytest.raises(ReaderFormatError, match=r"2 TIFF series"):
            steinbock(tmp_path, elements=["fullres_image"])

    @pytest.mark.parametrize("axes", ["QYX", "ZYX"])
    def test_nonspatial_stack_axes_rejected(self, tmp_path: Path, axes: str) -> None:
        path, _ = _pair(tmp_path)
        tifffile.imwrite(
            path, np.zeros((2, 8, 10), dtype=np.uint16), photometric="minisblack", metadata={"axes": axes}, ome=False
        )

        with pytest.raises(ReaderFormatError, match=r"length 2"):
            steinbock(tmp_path, elements=["fullres_image"])


def _pair(root: Path) -> tuple[Path, Path]:
    (root / "ome").mkdir()
    (root / "masks").mkdir()
    return root / "ome/a.ome.tiff", root / "masks/a.tiff"


@pytest.mark.parametrize("compression", [None, "deflate"])
def test_off_origin_crop(tmp_path: Path, mocker: MockerFixture, compression: str | None) -> None:
    image, mask = _pair(tmp_path)
    pixels = np.arange(3 * 48 * 64, dtype=np.uint16).reshape(3, 48, 64)
    labels = pixels[1]
    tifffile.imwrite(
        image,
        pixels,
        photometric="minisblack",
        metadata={"axes": "CYX", "Channel": {"Name": ["A", "B", "C"]}},
        tile=(16, 16),
        compression=compression,
    )
    tifffile.imwrite(mask, labels, tile=(16, 16), compression=compression)
    decode = mocker.spy(tiff_dask, "_read_tiff_selection")
    tasks = mocker.Mock()
    with Callback(posttask=tasks):
        result = steinbock(tmp_path, elements=["cell_labels", "fullres_image"], chunks=(1, 16, 16), scale_factors=())
    tasks.assert_not_called()
    decode.assert_not_called()
    raster = result.images["fullres_image"]
    assert isinstance(raster, DataArray)
    assert raster.c.to_numpy().tolist() == ["A", "B", "C"]
    restored = pickle.loads(pickle.dumps(raster.data))  # noqa: S301, RUF100 - Test-owned graph.
    assert restored.chunksize == (1, 16, 16)
    np.testing.assert_array_equal(restored[2, 17:20, 36:39].compute(scheduler="synchronous"), pixels[2, 17:20, 36:39])
    assert decode.call_count == 1
    assert decode.call_args.args[1] == (slice(2, 3), slice(16, 32), slice(32, 48))
    np.testing.assert_array_equal(
        result.labels["cell_labels"].data[17:20, 36:39].compute(scheduler="synchronous"), labels[17:20, 36:39]
    )
    assert decode.call_count == 2


def test_large_contiguous_strip(tmp_path: Path, mocker: MockerFixture) -> None:
    _, mask = _pair(tmp_path)
    data = np.zeros((2304, 4096), dtype=np.uint16)
    data[2101, 4090] = 45
    tifffile.imwrite(mask, data, rowsperstrip=2304)
    decode = mocker.spy(tiff_dask, "_read_tiff_selection")
    labels = steinbock(tmp_path, elements=("cell_labels",), scale_factors=()).labels["cell_labels"]
    assert labels.data[2101, 4090].compute(scheduler="synchronous") == 45
    assert decode.call_count == 1
    assert decode.call_args.args[1][0].start > 0


@pytest.mark.parametrize("shape", [(1, 1, 13), (1, 8, 1), (4, 8, 12)])
def test_singletons_and_id_fallback(tmp_path: Path, shape: tuple[int, int, int]) -> None:
    image, _ = _pair(tmp_path)
    data = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    tifffile.imwrite(
        image,
        data,
        photometric="minisblack",
        planarconfig="separate" if shape[0] == 1 else None,
        metadata={"axes": "CYX", "Channel": {"Name": ["dup"] * shape[0]}},
    )
    result = steinbock(tmp_path, elements=["fullres_image"])
    raster = result.images["fullres_image"]
    np.testing.assert_array_equal(raster.data.compute(), data)
    assert raster.c.to_numpy().tolist() == (["dup"] if shape[0] == 1 else [f"Channel:0:{i}" for i in range(4)])
    frames = get_transformation(raster, get_all=True)
    assert isinstance(frames, dict)
    assert set(frames) == {"pixels_a"}


@pytest.mark.parametrize("invalid", ["rgb", "no_ome", "float", "shape"])
def test_malformed_pairs(tmp_path: Path, invalid: str) -> None:
    image, mask = _pair(tmp_path)
    if invalid == "rgb":
        tifffile.imwrite(image, np.zeros((8, 12, 3), dtype=np.uint8), photometric="rgb")
    else:
        tifffile.imwrite(image, np.zeros((8, 12), dtype=np.uint8), ome=invalid != "no_ome")
    tifffile.imwrite(
        mask, np.zeros((8, 10 if invalid == "shape" else 12), dtype=np.float32 if invalid == "float" else np.uint16)
    )
    with pytest.raises(
        ReaderFormatError,
        match={"rgb": "length 3", "no_ome": "no OME", "float": "integer mask", "shape": "mask YX"}[invalid],
    ):
        steinbock(tmp_path, elements=["fullres_image", "cell_labels"])


def test_ome_units_and_partial_consistency(tmp_path: Path) -> None:
    image, mask = _pair(tmp_path)
    data = np.zeros((8, 12), dtype=np.uint16)
    tifffile.imwrite(image, data, metadata={"PhysicalSizeX": 500, "PhysicalSizeXUnit": "nm", "PhysicalSizeY": 2.5})
    tifffile.imwrite(mask, data, ome=True, metadata={"PhysicalSizeX": 0.5})
    result = steinbock(tmp_path, elements=["fullres_image", "cell_labels"])
    entry = json_object(result.attrs, "spatialdata_io", "acquisitions", "a.tiff")
    assert entry == {
        "frame": "global",
        "units": "micrometer",
        "calibration_source": "image_ome",
        "spacing_xy_um": [0.5, 2.5],
    }

    tifffile.imwrite(image, data, metadata={"PhysicalSizeY": 2.5})
    result = steinbock(tmp_path, elements=["fullres_image", "cell_labels"])
    assert json_object(result.attrs, "spatialdata_io", "acquisitions", "a.tiff")["units"] == "pixel"
    tifffile.imwrite(mask, data, ome=True, metadata={"PhysicalSizeY": 2.6, "PhysicalSizeX": 0.5})
    with pytest.raises(ReaderFormatError, match=r"image OME and mask OME"):
        steinbock(tmp_path, elements=["fullres_image", "cell_labels"])
    labels = steinbock(tmp_path, elements=["cell_labels"])
    frames = get_transformation(labels.labels["cell_labels"], get_all=True)
    assert isinstance(frames, dict)
    assert set(frames) == {"pixels_a"}


@pytest.mark.parametrize(("x", "y", "axis"), [(1e308, 1.0, "X"), (1.0, 5e-324, "Y")])
def test_unrepresentable_grid(tmp_path: Path, x: float, y: float, axis: str) -> None:
    image, _ = _pair(tmp_path)
    tifffile.imwrite(image, np.zeros((8, 12), dtype=np.uint16), metadata={"PhysicalSizeX": x, "PhysicalSizeY": y})
    with pytest.raises(ReaderFormatError, match=rf"{axis} size"):
        steinbock(tmp_path, elements=["fullres_image"])


def test_label_safe_pyramids(tmp_path: Path) -> None:
    image, mask = _pair(tmp_path)
    pixels = np.arange(64 * 64, dtype=np.uint16).reshape(64, 64)
    tifffile.imwrite(image, pixels)
    tifffile.imwrite(mask, pixels)
    pair = steinbock(tmp_path, elements=["fullres_image", "cell_labels"], scale_factors=(2, 2), chunks=(1, 16, 32))
    for raster in [pair.images["fullres_image"], pair.labels["cell_labels"]]:
        assert isinstance(raster, DataTree)
        assert [node["image"].shape[-2:] for node in raster.children.values()] == [(64, 64), (32, 32), (16, 16)]
        native = raster["scale0"]["image"]
        assert native.data.chunksize[-2:] == (16, 32)
        np.testing.assert_array_equal(native.data.compute().squeeze(), pixels)
    tifffile.imwrite(mask, pixels.astype("uint64"))
    pair = steinbock(tmp_path, elements=["fullres_image", "cell_labels"], chunks=16)
    assert isinstance(pair.images["fullres_image"], DataArray)
    assert isinstance(pair.labels["cell_labels"], DataArray)
    with pytest.raises(ValueError, match=r"64-bit"):
        steinbock(tmp_path, elements=["cell_labels"], scale_factors=(2,))


def test_orientation_of_each_contributing_plane(tmp_path: Path) -> None:
    image, mask = _pair(tmp_path)
    pixels = np.zeros((2, 8, 12), dtype=np.uint16)
    tifffile.imwrite(
        image, pixels, photometric="minisblack", metadata={"axes": "CYX"}, extratags=[(274, "H", 1, 1, False)]
    )
    tifffile.imwrite(mask, pixels[0], extratags=[(274, "H", 1, 4, False)])
    with pytest.raises(ReaderFormatError, match=r"orientation.*4") as caught:
        steinbock(tmp_path, elements=["cell_labels"])
    assert any(str(mask) in note for note in caught.value.__notes__)

    with tifffile.TiffFile(image, mode="r+") as source:
        page = source.pages[1]
        assert isinstance(page, tifffile.TiffPage)
        page.tags[274].overwrite(2)
    with pytest.raises(ReaderFormatError, match=r"orientation.*2.*IFD 1") as caught:
        steinbock(tmp_path, elements=["fullres_image"])
    assert any(str(image) in note for note in caught.value.__notes__)
