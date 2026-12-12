"""Check regional mask selection, TIFF grids and coordinate registration."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import tifffile
from spatialdata.transformations import Affine, Scale, get_transformation

from spatialdata_io.readers._akoya._labels import MaskSource, read_mask
from spatialdata_io.readers._akoya._transforms import Placement
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.paths.artifacts import require_file

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata.transformations import BaseTransformation

pytestmark = [pytest.mark.phenocycler, pytest.mark.codex]
_CONTEXT = ReaderErrorContext("phenocycler", "segmentation mask")
_XY = ("x", "y")


class TestReadMask:
    @pytest.mark.parametrize(
        ("shape", "dtype", "orientation", "message"),
        [
            ((10, 8), "float32", 1, "integer instance"),
            ((10, 8), "uint16", 4, "top-left"),
            ((2, 10, 8), "uint16", 1, "one YX mask plane"),
            ((5, 4), "uint16", 1, "equal extents"),
        ],
    )
    def test_rejects_unsupported_grids(
        self, tmp_path: Path, shape: tuple[int, ...], dtype: str, orientation: int, message: str
    ) -> None:
        image = Placement((10, 8), "global", "micrometer", Scale([0.5, 0.25], axes=_XY))
        path = tmp_path / "cells.tif"
        tifffile.imwrite(
            path, np.zeros(shape, dtype=dtype), photometric="minisblack", extratags=[(274, "H", 1, orientation, False)]
        )
        with pytest.raises(ReaderFormatError, match=message):
            read_mask(
                MaskSource.from_affine(require_file(path, context=_CONTEXT), None),
                image,
                options=make_raster_options(),
                context=_CONTEXT,
            )

    def test_measured_crop_and_ome_spacing(self, tmp_path: Path) -> None:
        image = Placement((10, 8), "global", "micrometer", Scale([0.5, 0.25], axes=_XY))
        path = tmp_path / "crop.ome.tif"
        tifffile.imwrite(
            path,
            np.full((2, 3), 17, dtype=np.uint32),
            metadata={"axes": "YX", "PhysicalSizeX": 1.0, "PhysicalSizeY": 0.5},
        )
        mapping = Affine(np.array([[2, 0, 1], [0, 2, 4], [0, 0, 1]]), _XY, _XY)
        mask = read_mask(
            MaskSource.from_affine(require_file(path, context=_CONTEXT), mapping),
            image,
            options=make_raster_options(),
            context=_CONTEXT,
        )
        transform = cast("BaseTransformation", get_transformation(mask, to_coordinate_system="global"))
        np.testing.assert_allclose(transform.to_affine_matrix(_XY, _XY), [[1, 0, 0.5], [0, 0.5, 1], [0, 0, 1]])
        with pytest.raises(ReaderFormatError, match="mask OME physical sizes"):
            read_mask(
                MaskSource.from_affine(require_file(path, context=_CONTEXT), Affine(np.eye(3), _XY, _XY)),
                image,
                options=make_raster_options(),
                context=_CONTEXT,
            )
