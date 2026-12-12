"""Compare Generic outputs with independent physical pages and original Feature IDs."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest
import tifffile
from dask.callbacks import Callback
from spatialdata.transformations import Scale, get_transformation

from spatialdata_io import geojson, image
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
