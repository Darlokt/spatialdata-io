"""Map seqFISH coordinates from the DAPI pixel grid into the ROI's micrometre frame.

The DAPI OME metadata declares independent physical sizes for X and Y.
GeoJSON boundaries already use vendor pixel-index coordinates. In SpatialData
rasters, the centre of pixel ``(y, x)`` is at ``(y + 0.5, x + 0.5)``, so the
DAPI and segmentation transforms subtract 0.5 on each axis before scaling.

In the example crop this convention reproduces the full count matrix by
sampling the mask at every transcript. The TIFF format itself does not
specify the origin of the transcript coordinates.

References
----------
Example export, https://exampledata.scverse.org/spatialdata/raw_data/seqfish-2-test-dataset.zip
OME-TIFF, https://ome-model.readthedocs.io/en/stable/ome-tiff/specification.html
"""

from __future__ import annotations

from math import isfinite
from typing import TYPE_CHECKING

from spatialdata.transformations import Scale, Sequence, Translation

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.image.ome import ome_pixel_sizes_um

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.image.tiff.metadata import TiffMetadata


def pixel_scale(metadata: TiffMetadata) -> Scale:
    """Return explicit Y/X pixel sizes converted to micrometres.

    Both axes must declare finite positive lengths. Their OME units may differ.
    """
    ome = metadata.ome
    if ome is None or len(ome.images) != 1:
        message = (
            "Expected one OME image with physical X/Y pixel sizes. "
            "Found missing OME metadata or an ambiguous OME image collection."
        )
        raise ReaderFormatError(message)

    y, x = ome_pixel_sizes_um(metadata, series=0, axes=("y", "x"))
    if y is None or x is None:
        message = (
            f"Expected finite positive physical X/Y sizes in OME length units. Found physical Y/X sizes {(y, x)!r}."
        )
        raise ReaderFormatError(message)
    pixels = ome.images[0].pixels
    for axis, size, spacing in (("x", pixels.size_x, x), ("y", pixels.size_y, y)):
        # The far edge bounds all pixel centres for positive spacing.
        if not isfinite((size - 0.5) * spacing):
            message = (
                f"Expected finite pixel centres and edges. "
                f"Found nonfinite transformed {axis} extent ({size} pixels at {spacing} µm)."
            )
            raise ReaderFormatError(message)
    return Scale([y, x], axes=("y", "x"))


def raster_transform(scale: Scale) -> Sequence:
    """Map SpatialData's half-integer pixel centres to vendor integer pixel indices before scaling."""
    return Sequence([Translation([-0.5, -0.5], axes=("y", "x")), scale])
