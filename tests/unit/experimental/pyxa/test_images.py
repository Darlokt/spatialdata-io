"""Read the selected Pyxa image lazily with its stored axes and channels."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from xarray import DataArray

from spatialdata_io.experimental.pyxa._images import read_image
from spatialdata_io.experimental.pyxa._layout import MosaicSource
from spatialdata_io.experimental.pyxa._metadata import inspect_mosaic
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.paths.artifacts import ArtifactDirectory, DatasetRoot
from tests.integration.experimental.pyxa._fixtures import write_mosaic

if TYPE_CHECKING:
    from pathlib import Path


class TestReadImage:
    def test_default_output_chunks_and_pixels(self, tmp_path: Path) -> None:
        store = tmp_path / "mosaic.ome.zarr"
        write_mosaic(store)
        grid = inspect_mosaic(
            MosaicSource(DatasetRoot(ArtifactDirectory(store), "strict"), image_level=1, label_level=None)
        ).image
        assert grid is not None
        image = read_image(grid, raster=make_raster_options(chunks=None, allow_volume=True))
        assert isinstance(image, DataArray)
        assert image.dims == ("c", "z", "y", "x")
        assert image.data.chunksize == (1, 3, 3, 4)
        assert image.c.values.tolist() == ["DAPI"]
        assert image.data[0, 2, 1, 3].compute() == 72

    def test_preserves_named_channels_in_source_order(self, tmp_path: Path) -> None:
        path = tmp_path / "mosaic.ome.zarr"
        write_mosaic(path, channels=("Cy3", "DAPI"), dtype=np.uint16)
        source = MosaicSource(DatasetRoot(ArtifactDirectory(path), "strict"), image_level=0, label_level=0)
        grids = inspect_mosaic(source)
        assert grids.image is not None
        assert grids.image is grids.labels
        image = read_image(grids.image, raster=make_raster_options(chunks=None, allow_volume=True))
        assert isinstance(image, DataArray)
        assert image.shape == (2, 5, 5, 7)
        assert image.dtype == np.dtype(np.uint16)
        assert image.c.values.tolist() == ["Cy3", "DAPI"]
        assert image.data.chunksize == (1, 5, 5, 7)
        np.testing.assert_array_equal(image[:, 4, 1, 3].to_numpy(), [150, 325])
