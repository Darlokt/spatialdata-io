"""Post-run microscopy uses series zero and retains its transformation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import tifffile
from dask.callbacks import Callback
from spatialdata.transformations import Identity, get_transformation
from xarray import DataArray

from spatialdata_io.readers._explorer.images import read_post_run_image
from spatialdata_io.readers._utils.errors import ReaderErrorContext
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.paths.artifacts import require_file

if TYPE_CHECKING:
    from pathlib import Path


pytestmark = [pytest.mark.atera, pytest.mark.xenium]


class TestReadPostRunImage:
    def test_first_series_is_lazy_and_registered(self, tmp_path: Path) -> None:
        context = ReaderErrorContext("xenium", "post-run image")
        image = tmp_path / "aligned.tif"
        pixels = np.arange(60, dtype=np.uint16).reshape(6, 10)
        with tifffile.TiffWriter(image) as writer:
            writer.write(pixels)
            writer.write(np.zeros((3, 5), dtype=np.uint16))
        tasks: list[object] = []
        with Callback(pretask=lambda key, *_: tasks.append(key)):
            result = read_post_run_image(
                require_file(image, context=context),
                transformations={"global": Identity()},
                data_axes=None,
                raster=make_raster_options(scale_factors=()),
                context=context,
            )
        assert not tasks
        assert isinstance(result, DataArray)
        assert result.dims == ("c", "y", "x")
        assert isinstance(get_transformation(result, "global"), Identity)
        np.testing.assert_array_equal(result.data.compute(), pixels[None], strict=True)
