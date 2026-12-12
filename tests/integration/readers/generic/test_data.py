"""Compare Generic outputs with independent physical pages and original Feature IDs."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest
import tifffile
from dask.callbacks import Callback
from spatialdata import read_zarr
from spatialdata.transformations import Identity, Scale, get_transformation

from spatialdata_io import generic_to_zarr, geojson, image
from spatialdata_io.readers._utils.errors import ReaderFormatError

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


@pytest.mark.parametrize(
    ("dataset", "directory", "origin", "spacing"),
    [
        ("atera_tiny", "morphology_2d", (32, 48), 0.21192053),
        ("xenium_prime_multicell_mouse_ileum", "morphology_focus", (1700, 2900), 0.2125),
    ],
)
def test_linked_markers(
    require_test_dataset: Callable[[str], Path], dataset: str, directory: str, origin: tuple[int, int], spacing: float
) -> None:
    y, x = origin
    files = sorted((require_test_dataset(dataset) / directory).glob("*.ome.tif"))
    tasks: list[object] = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        raster = image(files[0], coordinate_system="global", data_axes="cyx", chunks=(1, 128, 128), scale_factors=())
    assert not tasks
    assert raster.c.values.tolist() == ["DAPI", "ATP1A1/CD45/E-Cadherin", "18S", "alphaSMA/Vimentin"]
    transform = get_transformation(raster, to_coordinate_system="global")
    assert isinstance(transform, Scale)
    np.testing.assert_allclose(transform.scale, [spacing, spacing])
    crop = raster.data[:, y : y + 7, x : x + 11].compute()
    for path, plane in zip(files, crop, strict=True):
        with tifffile.TiffFile(path) as tiff:
            np.testing.assert_array_equal(plane, tiff.pages.first.asarray()[y : y + 7, x : x + 11])


def test_ome_file_set_from_either_channel(require_test_dataset: Callable[[str], Path], tmp_path: Path) -> None:
    root = require_test_dataset("generic_tubhiswt")
    files = [root / f"tubhiswt_C{i}.ome.tif" for i in range(2)]
    planes = []
    for path in files:
        with tifffile.TiffFile(path) as tiff:
            planes.append(tiff.pages.first.asarray())
    expected = np.stack(planes)
    assert expected.shape == (2, 512, 512)
    channels = ["Channel:0:0", "Channel:0:1"]

    tasks: list[object] = []
    for path in files:
        with Callback(pretask=lambda key, *_: tasks.append(key)):
            raster = image(path, coordinate_system="pixels", data_axes="cyx", scale_factors=())
        assert not tasks
        assert raster.dims == ("c", "y", "x")
        assert raster.c.to_numpy().tolist() == channels
        assert get_transformation(raster, get_all=True) == {"pixels": Identity()}
        np.testing.assert_array_equal(raster.to_numpy(), expected, strict=True)

    out = tmp_path / "linked.zarr"
    generic_to_zarr(files[1], output=out, coordinate_system="pixels", data_axes="cyx", scale_factors=())
    saved = read_zarr(out).images["image"]
    assert saved.c.to_numpy().tolist() == channels
    assert get_transformation(saved, get_all=True) == {"pixels": Identity()}
    np.testing.assert_array_equal(saved.to_numpy(), expected, strict=True)


def test_properties_are_separate_from_feature_ids(require_test_dataset: Callable[[str], Path]) -> None:
    path = require_test_dataset("visium_hd_tiny") / "segmented_outputs/cell_segmentations.geojson"
    positional = geojson(path, coordinate_system="pixels")
    assert positional.index.tolist() == list(range(951))
    assert positional.columns.tolist() == ["geometry"]
    with pytest.raises(ReaderFormatError, match="Feature id"):
        geojson(path, coordinate_system="pixels", use_feature_ids=True)

    (other,) = require_test_dataset("seqfish").glob("*.geojson")
    features = json.loads(other.read_bytes())["features"]
    shapes = geojson(other, coordinate_system="pixels", use_feature_ids=True)
    assert shapes.index.tolist() == [row["id"] for row in features]
