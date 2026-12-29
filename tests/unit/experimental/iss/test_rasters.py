"""ISS base-plane encoding, axes, shared grid and exact native values."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import tifffile
from spatialdata.transformations import Identity, Scale, get_transformation
from xarray import DataArray

from spatialdata_io.experimental import iss
from spatialdata_io.readers._utils.errors import RasterFormatError, ReaderFormatError

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata_io.experimental.iss._layout import Element


@pytest.mark.parametrize(("product", "filename"), [("fullres_image", "raw.ome.tif"), ("cell_labels", "label.ome.tif")])
def test_unreadable_tiff_identifies_selected_file(tmp_path: Path, product: Element, filename: str) -> None:
    path = tmp_path / filename
    path.touch()
    with pytest.raises(RasterFormatError) as error:
        iss(tmp_path, elements=(product,))
    assert any(product in note and str(path) in note for note in error.value.__notes__)


@pytest.mark.parametrize("codec", [1, 5, 8, 32946, 32773, 34925, 50000])
def test_lossless_mask(tmp_path: Path, codec: int) -> None:
    path = tmp_path / "label.ome.tif"
    values = np.array([[0, 35385, 65535]], dtype=np.uint16)
    tifffile.imwrite(path, values, compression=codec, photometric="minisblack")
    with tifffile.TiffFile(path) as file:
        assert file.pages.first.tags[259].value == codec
    labels = iss(tmp_path, elements=("cell_labels",)).labels["cell_labels"]
    assert labels.dims == ("y", "x")
    np.testing.assert_array_equal(labels.data.compute(), values, strict=True)


@pytest.mark.parametrize(("tag", "value"), [(274, 2), (259, 7), (259, 65000)])
def test_unsafe_mask_encoding(tmp_path: Path, tag: int, value: int) -> None:
    path = tmp_path / "labels.tif"
    tifffile.imwrite(
        path,
        np.zeros((16, 16), dtype="u1"),
        compression="jpeg" if value == 7 else None,
        extratags=[(274, "H", 1, 1, False)],
    )
    if value != 7:
        with tifffile.TiffFile(path, mode="r+") as file:
            file.pages.first.tags[tag].overwrite(value)
    with pytest.raises(ReaderFormatError, match=rf"= *{value}\b") as error:
        iss(tmp_path, elements=("cell_labels",), cell_labels_file=path)
    assert "IFD 0" in str(error.value)
    assert "\n".join([str(error.value), *error.value.__notes__]).count(str(path)) == 1


def test_second_image_plane_orientation(tmp_path: Path) -> None:
    path = tmp_path / "raw.ome.tif"
    tifffile.imwrite(
        path,
        np.zeros((2, 6, 9), dtype="u2"),
        metadata={"axes": "CYX"},
        photometric="minisblack",
        extratags=[(274, "H", 1, 1, False)],
    )
    with tifffile.TiffFile(path, mode="r+") as file:
        file.pages[1].aspage().tags[274].overwrite(2)
    with pytest.raises(ReaderFormatError, match=r"orientation.*= *2\b.*IFD 1"):
        iss(tmp_path, elements=("fullres_image",))


@pytest.mark.parametrize(
    ("shape", "dtype", "error"),
    [((2, 8, 9), "u2", "one YX plane"), ((8, 9), "f4", "integer label"), ((9, 8), "u2", "pixel extent")],
)
def test_mask_grid(tmp_path: Path, shape: tuple[int, ...], dtype: str, error: str) -> None:
    tifffile.imwrite(tmp_path / "raw.ome.tif", np.ones((8, 9), dtype="u2"))
    tifffile.imwrite(tmp_path / "mask.tif", np.zeros(shape, dtype=dtype), photometric="minisblack")
    with pytest.raises(ReaderFormatError, match=error):
        iss(tmp_path, elements=("fullres_image", "cell_labels"), cell_labels_file="mask.tif")


def test_ambiguous_series(tmp_path: Path) -> None:
    with tifffile.TiffWriter(tmp_path / "image.tiff") as writer:
        writer.write(np.zeros((12, 8), dtype="u1"))
        writer.write(np.zeros((6, 4), dtype="u1"))
    with pytest.raises(ReaderFormatError, match="2 TIFF series"):
        iss(tmp_path, elements=("fullres_image",), fullres_image_file="image.tiff")


@pytest.mark.parametrize("axis", ["Q", "T", "Z"])
def test_explicit_stack_channels(tmp_path: Path, axis: str) -> None:
    values = np.arange(3 * 7 * 8, dtype="u2").reshape(3, 7, 8)
    file = "stack.tif" if axis == "Q" else "raw.ome.tif"
    tifffile.imwrite(tmp_path / file, values, photometric="minisblack", metadata={"axes": axis + "YX"})
    tifffile.imwrite(tmp_path / "label.ome.tif", values[0])
    with pytest.raises(ReaderFormatError, match="axes"):
        iss(tmp_path, elements=("fullres_image",), fullres_image_file=file)
    with pytest.raises(ValueError, match="rank") as caught:
        iss(tmp_path, elements=("fullres_image",), fullres_image_file=file, data_axes="YX")
    assert any(file in note for note in caught.value.__notes__)
    image = iss(tmp_path, elements=("cell_labels", "fullres_image"), fullres_image_file=file, data_axes="CYX").images[
        "fullres_image"
    ]
    assert image.c.values.tolist() == [0, 1, 2]
    np.testing.assert_array_equal(image.data.compute(), values, strict=True)


def test_rgb_samples_with_singleton_x(tmp_path: Path) -> None:
    values = np.arange(21, dtype="u1").reshape(7, 1, 3)
    tifffile.imwrite(tmp_path / "rgb.tif", values, photometric="rgb")
    image = iss(tmp_path, elements=("fullres_image",), fullres_image_file="rgb.tif").images["fullres_image"]
    assert image.c.values.tolist() == ["r", "g", "b"]
    np.testing.assert_array_equal(image.data.compute(), values.transpose(2, 0, 1), strict=True)


def test_spatial_reinterpretation_on_square_grid(tmp_path: Path) -> None:
    values = np.arange(64, dtype="u2").reshape(8, 8)
    tifffile.imwrite(tmp_path / "raw.ome.tif", values, metadata={"PhysicalSizeX": 0.3, "PhysicalSizeY": 0.7})
    tifffile.imwrite(tmp_path / "label.ome.tif", values)
    with pytest.raises(ValueError, match="cannot move X or Y"):
        iss(tmp_path, elements=("fullres_image", "cell_labels"), data_axes="XY")
    image = iss(tmp_path, elements=("fullres_image",), data_axes="XY").images["fullres_image"]
    assert get_transformation(image, get_all=True) == {"image_pixels": Identity()}
    np.testing.assert_array_equal(image.data.compute(), values.T[None])


def test_partial_calibration_and_conflict(tmp_path: Path) -> None:
    values = np.ones((8, 7), dtype="u2")
    tifffile.imwrite(tmp_path / "raw.ome.tif", values, metadata={"PhysicalSizeX": 0.3})
    tifffile.imwrite(tmp_path / "label.ome.tif", values, metadata={"PhysicalSizeY": 0.7})
    pair = iss(tmp_path, elements=("fullres_image", "cell_labels"))
    assert pair.coordinate_systems == ["image_pixels"]
    tifffile.imwrite(tmp_path / "label.ome.tif", values, metadata={"PhysicalSizeX": 0.7})
    with pytest.raises(ReaderFormatError, match="calibration"):
        iss(tmp_path, elements=("fullres_image", "cell_labels"))


def test_wide_mask_guards_shared_pyramid(tmp_path: Path) -> None:
    values = np.full((16, 16), 2**64 - 1, dtype=np.uint64)
    tifffile.imwrite(tmp_path / "mask.tif", values)
    tifffile.imwrite(tmp_path / "raw.ome.tif", np.ones(values.shape, dtype="u2"))
    pair = iss(tmp_path, elements=("fullres_image", "cell_labels"), cell_labels_file="mask.tif", chunks=8)
    assert isinstance(pair.images["fullres_image"], DataArray)
    np.testing.assert_array_equal(pair.labels["cell_labels"].data.compute(), values, strict=True)
    with pytest.raises(ValueError, match="64-bit"):
        iss(tmp_path, elements=("cell_labels",), cell_labels_file="mask.tif", scale_factors=(2,))


def test_complete_image_spacing_and_matching_mask_axis(tmp_path: Path) -> None:
    values = np.ones((8, 7), dtype="u2")
    tifffile.imwrite(tmp_path / "raw.ome.tif", values, metadata={"PhysicalSizeX": 0.3, "PhysicalSizeY": 0.7})
    tifffile.imwrite(tmp_path / "label.ome.tif", values, metadata={"PhysicalSizeX": 300, "PhysicalSizeXUnit": "nm"})
    pair = iss(tmp_path, elements=("fullres_image", "cell_labels"))
    for raster in (pair.images["fullres_image"], pair.labels["cell_labels"]):
        transform = get_transformation(raster, to_coordinate_system="global")
        assert isinstance(transform, Scale)
        np.testing.assert_allclose(
            transform.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")), np.diag([0.3, 0.7, 1])
        )
