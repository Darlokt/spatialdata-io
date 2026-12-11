"""Tests for physical geometry in the OME base grid."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import tifffile
from ome_types.model import Pixels, Pixels_DimensionOrder, PixelType

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.image.tiff._ome import validate_ome_grid
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

if TYPE_CHECKING:
    from pathlib import Path


class TestValidateOmeGrid:
    """Verify the real IFD when a linked frame has no inherited tags."""

    def test_reads_the_grid_of_an_unattached_frame(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "source.tif")
        linked = tmp_path / "linked.tif"
        tifffile.imwrite(path, np.zeros((3, 5), dtype=np.uint8))
        tifffile.imwrite(linked, np.zeros((3, 4), dtype=np.uint8))
        pixels = Pixels(
            id="Pixels:0",
            dimension_order=Pixels_DimensionOrder.XYCZT,
            type=PixelType.UINT8,
            size_x=5,
            size_y=3,
            size_c=2,
            size_z=1,
            size_t=1,
        )
        with tifffile.TiffFile(path) as root, tifffile.TiffFile(linked) as member:
            frame = tifffile.TiffFrame(member, 0, offset=member.pages.first.offset)
            assert frame.keyframe is None
            series = tifffile.TiffPageSeries([root.pages.first, frame], (2, 3, 5), axes="CYX", multifile=True)

            with pytest.raises(ReaderFormatError, match=r"linked\.tif with YX grid \(3, 4\)"):
                validate_ome_grid(
                    pixels, {"X": 5, "Y": 3}, series, context=ReaderErrorContext("test", "OME"), path=path
                )
