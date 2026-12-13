"""Read a standalone post-Xenium or post-Atera H&E or IF image.

The caller supplies a 10x Explorer matrix or keypoints, or confirms that the
image is already on the full-resolution DAPI grid. The grid's pixel size
converts that registration to micrometres. When only landmarks are supplied,
use Explorer's similarity model unless the caller selects affine. Read
registration data eagerly and leave the TIFF pixels to shared path-backed
tasks.

References
----------
- `10x Genomics, Image alignment in 10x Explorer
  <https://www.10xgenomics.com/support/software/tenx-explorer/latest/tutorials/image-alignment>`_
- `10x Genomics, H&E and Xenium coordinate conversion
  <https://kb.10xgenomics.com/hc/en-us/articles/35386990499853-How-can-I-convert-coordinates-between-H-E-image-and-Xenium-data>`_
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from spatialdata.transformations import Scale

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._explorer.alignment import AlignmentKeypoints, read_global_transformation
from spatialdata_io.readers._explorer.images import read_post_run_image
from spatialdata_io.readers._utils.errors import ReaderErrorContext
from spatialdata_io.readers._utils.image.axes import validate_data_axes
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.paths.artifacts import require_file

if TYPE_CHECKING:
    from collections.abc import Sequence

    from spatialdata.transformations import BaseTransformation
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_CONTEXT = ReaderErrorContext("xenium", "aligned image")


def xenium_aligned_image(  # noqa: PLR0913, RUF100 - Explicit source interpretation and raster options.
    image_file: str | Path,
    alignment_file: str | Path | None = None,
    *,
    pixel_size: float,
    already_registered: bool = False,
    keypoints_file: str | Path | None = None,
    keypoint_model: Literal["similarity", "affine"] | None = None,
    data_axes: str | None = None,
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] = DEFAULT_CHUNKS,
) -> DataArray | DataTree:
    """Read an H&E or IF image registered to Xenium or Atera morphology.

    Parameters
    ----------
    image_file
        TIFF or OME-TIFF. The reader uses level 0 of the first series and loads pixels on demand.
    alignment_file
        Xenium Explorer ``*_imagealignment.csv`` containing a 3 x 3 row-major
        affine matrix from image pixels to full-resolution DAPI pixels.
        Provide exactly one of ``alignment_file``, ``keypoints_file`` and
        ``already_registered=True``.
    pixel_size
        Full-resolution DAPI pixel size in micrometres from ``pixel_size`` in
        ``experiment.xenium`` or ``experiment.spatial``. For Xenium this is
        also available as ``sdata.attrs["xenium"]["experiment"]["pixel_size"]``.
    already_registered
        Set ``True`` to confirm that image pixels already coincide with the
        full-resolution DAPI grid, including its origin, scale and axis orientation.
    keypoints_file
        Explorer landmark CSV containing ``alignmentX``, ``alignmentY``,
        ``fixedX`` and ``fixedY`` in any order. At least three finite, noncollinear
        pairs must constrain an invertible map. The alignment coordinates are
        image pixels and the fixed coordinates are full-resolution DAPI pixels.
    keypoint_model
        With ``keypoints_file``, ``None`` uses the 10x Explorer similarity model
        with one scale, rotation or reflection, and translation. Choose
        ``"affine"`` to allow unequal scales and shear. An explicit model
        requires ``keypoints_file``.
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
        ``Affine(diag(pixel_size, pixel_size, 1) @ M)`` with a supplied or fitted
        alignment matrix ``M``, or ``Scale(pixel_size)`` when ``already_registered=True``.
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
        If options are invalid, if the call does not specify exactly one
        registration source, or if ``data_axes`` cannot be mapped to CYX for the image
        (a ``ValueError`` with a note naming it).
    FileNotFoundError, IsADirectoryError
        If a file is missing or a directory.
    ReaderFormatError
        If the image, its declared axes, its OME channels or the alignment
        inputs are malformed or degenerate, or if calibration gives a
        nonfinite or singular image-to-micrometre transform.

    Notes
    -----
    Keep the TIFF available until computation or writing finishes. See the
    :doc:`Xenium guide </readers/xenium>` for landmark fits and how to locate
    a cell in a registered image.

    References
    ----------
    - `10x Genomics, Xenium Explorer image alignment
      <https://www.10xgenomics.com/support/software/xenium-explorer/latest/tutorials/xe-image-alignment>`_

    Examples
    --------
    Use the morphology pixel size from the matching experiment manifest.

    >>> from spatialdata.transformations import get_transformation
    >>> from spatialdata_io import xenium_aligned_image
    >>> image = xenium_aligned_image("he_image.ome.tif", "he_imagealignment.csv", pixel_size=0.2125)
    >>> list(get_transformation(image, get_all=True))
    ['global']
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
    if keypoint_model is not None and not isinstance(keypoint_model, str):
        message = "keypoint_model must be a string or None."
        raise TypeError(message)
    if keypoint_model not in (None, "similarity", "affine"):
        message = "keypoint_model must be 'similarity', 'affine' or None."
        raise ValueError(message)

    axes = validate_data_axes(data_axes)
    raster = make_raster_options(scale_factors, chunks)
    if sum((alignment_file is not None, keypoints_file is not None, already_registered)) != 1:
        message = "Provide exactly one of alignment_file, keypoints_file or already_registered=True."
        raise ValueError(message)
    if keypoint_model is not None and keypoints_file is None:
        message = "An explicit keypoint_model requires keypoints_file."
        raise ValueError(message)

    image = require_file(Path(image_file).expanduser(), context=_CONTEXT)
    alignment: ArtifactFile | AlignmentKeypoints | None = None
    if keypoints_file is not None:
        keypoints = require_file(Path(keypoints_file).expanduser(), context=_CONTEXT)
        alignment = (
            AlignmentKeypoints(keypoints)
            if keypoint_model is None
            else AlignmentKeypoints(keypoints, model=keypoint_model)
        )
    elif alignment_file is not None:
        alignment = require_file(Path(alignment_file).expanduser(), context=_CONTEXT)

    transformation: BaseTransformation = (
        Scale([pixel_size, pixel_size], axes=("y", "x"))
        if alignment is None
        else read_global_transformation(alignment, pixel_size=float(pixel_size), context=_CONTEXT)[0]
    )
    return read_post_run_image(
        image, transformations={"global": transformation}, data_axes=axes, raster=raster, context=_CONTEXT
    )
