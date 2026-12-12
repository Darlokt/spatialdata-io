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
    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.image.tiff.metadata import TiffMetadata


def pixel_scale(metadata: TiffMetadata, *, context: ReaderErrorContext) -> Scale:
    """Return explicit Y/X pixel sizes converted to micrometres.

    Only micrometre, nanometre and millimetre calibrations are supported;
    missing, nonfinite or nonpositive sizes cannot define the physical ROI
    coordinate system.
    """
    ome = metadata.ome
    if ome is None or len(ome.images) != 1:
        raise ReaderFormatError(
            context=context,
            path=metadata.path,
            found="missing OME metadata or an ambiguous OME image collection",
            expected="one OME image with physical X/Y pixel sizes",
        )

    y, x = ome_pixel_sizes_um(metadata, series=0, axes=("y", "x"), context=context)
    if y is None or x is None:
        raise ReaderFormatError(
            context=context,
            path=metadata.path,
            found=f"physical Y/X sizes {(y, x)!r}",
            expected="finite positive physical X/Y sizes in µm, nm or mm",
        )
    pixels = ome.images[0].pixels
    for axis, size, spacing in (("x", pixels.size_x, x), ("y", pixels.size_y, y)):
        if not isfinite((size - 0.5) * spacing) or not isfinite((size - 1) * spacing):
            raise ReaderFormatError(
                context=context,
                path=metadata.path,
                found=f"nonfinite transformed {axis} extent ({size} pixels at {spacing} µm)",
                expected="finite pixel centres and edges",
            )
    return Scale([y, x], axes=("y", "x"))


def raster_transform(scale: Scale) -> Sequence:
    """Map SpatialData's half-integer pixel centres to vendor integer pixel indices before scaling."""
    return Sequence([Translation([-0.5, -0.5], axes=("y", "x")), scale])
