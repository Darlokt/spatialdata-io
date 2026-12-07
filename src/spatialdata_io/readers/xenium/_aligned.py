"""Read a standalone post-Xenium H&E or IF image with known registration.

The caller supplies a 10x Explorer matrix or confirms that the image is
already on the full-resolution Xenium DAPI grid. The grid's pixel size,
from ``experiment.xenium``, converts that registration to micrometres.
See the `10x coordinate conversion guide
<https://kb.10xgenomics.com/hc/en-us/articles/35386990499853-How-can-I-convert-coordinates-between-H-E-image-and-Xenium-data>`_.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from spatialdata.transformations import Scale

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils._alignment import read_global_transformation, read_post_run_image
from spatialdata_io.readers._utils.errors import ReaderErrorContext
from spatialdata_io.readers._utils.image import make_raster_options, validate_data_axes
from spatialdata_io.readers._utils.paths import require_file

if TYPE_CHECKING:
    from collections.abc import Sequence

    from spatialdata.transformations import BaseTransformation
    from xarray import DataArray, DataTree

_CONTEXT = ReaderErrorContext("xenium", "aligned image")


def xenium_aligned_image(  # noqa: PLR0913, RUF100 - Explicit source interpretation and raster options.
    image_file: str | Path,
    alignment_file: str | Path | None = None,
    *,
    pixel_size: float,
    already_registered: bool = False,
    data_axes: str | None = None,
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] = DEFAULT_CHUNKS,
) -> DataArray | DataTree:
    """Read an H&E or IF image with a known registration to Xenium morphology.

    Parameters
    ----------
    image_file
        Pyramidal OME-TIFF; level 0 of its first series is read lazily.
    alignment_file
        Xenium Explorer ``*_imagealignment.csv`` containing a 3 x 3 row-major
        similarity matrix from image pixels to Xenium morphology pixels.
        Provide this path or set ``already_registered=True``.
    pixel_size
        Xenium morphology pixel size in micrometres, from ``experiment.xenium``
        ``pixel_size`` (``sdata.attrs["xenium"]["experiment"]["pixel_size"]``).
        The image's own OME pixel size is a different quantity and is not used.
    already_registered
        Set ``True`` to confirm that image pixels already coincide with the
        Xenium morphology pixel grid, including its origin, scale and axis
        orientation. Use this option when omitting ``alignment_file``.
    data_axes
        Axes of the stored array as one string, one distinct letter per
        dimension in any letter case including ``X`` and ``Y``, overriding the
        TIFF axes, for example ``"YXS"``. ``S`` marks samples and
        ``C`` channels; both become the channel axis, so at most one may
        appear.
    scale_factors
        Integer factors of at least two, one per generated pyramid level; empty
        for a single scale.
        The default ``"auto"`` sizes the pyramid from the output chunks.
    chunks
        One positive size for every axis or three ``c, y, x`` sizes; by default
        one channel per chunk and square 1024-pixel tiles.

    Returns
    -------
    xarray.DataArray or xarray.DataTree
        A ``(c, y, x)`` image in the source dtype. Its ``global``
        transformation maps image pixels to micrometres:
        ``Affine(diag(pixel_size, pixel_size, 1) @ M)`` with an alignment
        matrix ``M``, or ``Scale(pixel_size)`` when ``already_registered=True``.
        Pixels stay lazy.

        Channel names follow the file's declarations:

        - ``r, g, b`` (and ``a`` for declared alpha) when the channels are the
          TIFF samples and the TIFF declares an RGB colour model
          (photometric RGB or JPEG-compressed YCbCr);
        - otherwise the OME channel names when all are nonempty and unique, else
          the OME channel IDs, when the channel axis is the declared OME channel
          or samples axis; samples without a colour model are named
          ``<name or ID>:sample:<index>``;
        - positional ``0, 1, ...`` without OME metadata, or when ``data_axes``
          reads another axis as the channels.

        Three or four channels are never assumed to be RGB from their count.

    Raises
    ------
    TypeError, ValueError
        If options are invalid, if neither or both registration inputs are
        provided, or if ``data_axes`` cannot be mapped to CYX for the image
        (a ``ValueError`` with a note naming it).
    FileNotFoundError, IsADirectoryError
        If a file is missing or a directory.
    ReaderFormatError
        If the image, its declared axes, its OME channels or the alignment
        matrix are malformed, or if calibration gives a nonfinite or
        singular image-to-micrometre transform.
    """
    if isinstance(pixel_size, bool) or not isinstance(pixel_size, int | float):
        message = "pixel_size must be a number of micrometres."
        raise TypeError(message)
    if not math.isfinite(pixel_size) or pixel_size <= 0:
        message = "pixel_size must be a finite positive number of micrometres."
        raise ValueError(message)
    if not isinstance(already_registered, bool):
        message = "already_registered must be a boolean."
        raise TypeError(message)
    axes = validate_data_axes(data_axes)
    raster = make_raster_options(scale_factors, chunks)
    if alignment_file is None and not already_registered:
        message = "Provide alignment_file or already_registered=True for an image on the Xenium morphology pixel grid."
        raise ValueError(message)
    if alignment_file is not None and already_registered:
        message = "alignment_file and already_registered=True are mutually exclusive."
        raise ValueError(message)

    image = require_file(Path(image_file).expanduser(), context=_CONTEXT)
    transformation: BaseTransformation
    if alignment_file is None:
        transformation = Scale([pixel_size, pixel_size], axes=("y", "x"))
    else:
        alignment = require_file(Path(alignment_file).expanduser(), context=_CONTEXT)
        transformation = read_global_transformation(alignment, pixel_size=float(pixel_size), context=_CONTEXT)
    return read_post_run_image(
        image, transformations={"global": transformation}, data_axes=axes, raster=raster, context=_CONTEXT
    )
