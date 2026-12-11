"""Lazy label models preserve axes, transforms, values and raster options."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from dask.callbacks import Callback
from spatialdata.transformations import Scale, get_transformation
from xarray import DataArray, DataTree

from spatialdata_io.readers._utils.errors import ReaderErrorContext
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.image.zarr import ZarrArraySource
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.xenium._labels import read_labels
from tests.integration.readers.xenium import _fixtures as fx

if TYPE_CHECKING:
    from pathlib import Path

CONTEXT = ReaderErrorContext("xenium", "cell labels")


def _source(tmp_path: Path) -> tuple[ZarrArraySource, fx.XeniumFixture]:
    bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0)
    source = ZarrArraySource(
        ArtifactFile(tmp_path / "cells.zarr.zip"), "masks/1", 2, fx.SHAPE, fx.MASK_CHUNKS, np.dtype(np.uint32)
    )
    return source, bundle


class TestReadLabels:
    """Labels are exact and use the requested chunking, axes and pyramid."""

    def test_values_chunks_transform_and_laziness(self, tmp_path: Path) -> None:
        source, bundle = _source(tmp_path)
        tasks: list[object] = []

        with Callback(posttask=lambda *args: tasks.append(args)):
            labels = read_labels(source, pixel_size=fx.PIXEL_SIZE, raster=make_raster_options(), context=CONTEXT)

        assert tasks == []
        assert isinstance(labels, DataArray)
        assert labels.dims == ("y", "x")
        assert labels.dtype == np.uint32
        # Default 1024-pixel tiles merge the native mask chunks of this small mask.
        assert labels.data.chunksize == fx.SHAPE
        transformation = get_transformation(labels, to_coordinate_system="global")
        assert isinstance(transformation, Scale)
        np.testing.assert_array_equal(transformation.scale, [fx.PIXEL_SIZE, fx.PIXEL_SIZE])
        assert transformation.axes == ("y", "x")
        np.testing.assert_array_equal(labels.data.compute(), bundle.cell_mask)

    def test_raster_options(self, tmp_path: Path) -> None:
        source, bundle = _source(tmp_path)

        labels = read_labels(
            source, pixel_size=fx.PIXEL_SIZE, raster=make_raster_options((2,), (1, 4, 16)), context=CONTEXT
        )

        assert isinstance(labels, DataTree)
        scale0 = labels["scale0"]["image"]
        assert scale0.data.chunksize == (4, 16)
        np.testing.assert_array_equal(scale0.data.compute(), bundle.cell_mask)
        assert labels["scale1"]["image"].shape == (12, 16)

    def test_scale_factors_must_fit_the_mask(self, tmp_path: Path) -> None:
        source, _ = _source(tmp_path)

        # 24 rows cannot be halved three times and then quartered.
        with pytest.raises(ValueError, match=r"exceed the spatial extent of cell labels \(24 x 32 pixels\)"):
            read_labels(source, pixel_size=fx.PIXEL_SIZE, raster=make_raster_options((2, 2, 2, 4)), context=CONTEXT)
