"""Check regional mask selection, TIFF grids and coordinate registration."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import tifffile
from spatialdata.transformations import Affine, Scale, get_transformation

from spatialdata_io.readers._akoya._labels import MaskSource, read_mask
from spatialdata_io.readers._akoya._transforms import Placement
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.paths.artifacts import require_file

if TYPE_CHECKING:
    from pathlib import Path


pytestmark = [pytest.mark.akoya_qptiff, pytest.mark.codex]
_CONTEXT = SourceIdentity("akoya_qptiff", "segmentation mask")
_XY = ("x", "y")


class TestReadMask:
    @pytest.mark.parametrize(
        ("shape", "dtype", "orientation", "message"),
        [
            ((10, 8), "float32", 1, "integer instance"),
            ((10, 8), "uint16", 4, "top-left"),
            ((2, 10, 8), "uint16", 1, "one YX plane"),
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
                MaskSource.from_affine(require_file(path), None),
                image,
                options=make_raster_options(),
                context=_CONTEXT,
            )

    def test_composed_extent_uses_mask_dimensions(self, tmp_path: Path) -> None:
        image = Placement((3, 4), "global", "micrometer", Scale([2.0, 1.0], axes=_XY))
        path = tmp_path / "mask.tif"
        tifffile.imwrite(path, np.zeros((4, 12), dtype=np.uint16))
        mapping = Affine(np.diag([1e307, 1, 1]), _XY, _XY)
        source = MaskSource.from_affine(require_file(path), mapping)
        with pytest.raises(ValueError, match=r"labels_to_image.*extent") as caught:
            read_mask(source, image, options=make_raster_options(), context=_CONTEXT)
        assert any(str(path) in note for note in caught.value.__notes__)

    def test_measured_crop_and_ome_spacing(self, tmp_path: Path) -> None:
        image = Placement((10, 8), "global", "micrometer", Scale([0.5, 0.25], axes=_XY))
        path = tmp_path / "crop.ome.tif"
        tifffile.imwrite(
            path,
            np.full((2, 3), 17, dtype=np.uint32),
            metadata={"axes": "YX", "PhysicalSizeX": 1.0, "PhysicalSizeY": 0.5},
        )
        mapping = Affine(np.array([[2, 0, 1], [0, 2, 4], [0, 0, 1]]), _XY, _XY)
        mask, dtype = read_mask(
            MaskSource.from_affine(require_file(path), mapping),
            image,
            options=make_raster_options(),
            context=_CONTEXT,
        )
        assert dtype == np.uint32
        transform = get_transformation(mask, to_coordinate_system="global")
        np.testing.assert_allclose(transform.to_affine_matrix(_XY, _XY), [[1, 0, 0.5], [0, 0.5, 1], [0, 0, 1]])
        with pytest.raises(ReaderFormatError, match="pixel size"):
            read_mask(
                MaskSource.from_affine(require_file(path), Affine(np.eye(3), _XY, _XY)),
                image,
                options=make_raster_options(),
                context=_CONTEXT,
            )
