"""Read post-Xenium H&E or IF images and their Xenium Explorer registration.

The optional alignment CSV is a 3 x 3 row-major similarity matrix ``M`` mapping
image pixel coordinates (x right, y down) to Xenium morphology pixels. In the
micrometre ``global`` frame the image therefore carries
``Affine(diag(ps, ps, 1) @ M)``, with ``ps`` the Xenium pixel size from
``experiment.xenium``. Matching H&E keypoints can supply a least-squares
similarity transform when the matrix is absent. Unregistered bundle images
remain in their own pixel coordinate systems.
https://kb.10xgenomics.com/hc/en-us/articles/35386990499853-How-can-I-convert-coordinates-between-H-E-image-and-Xenium-data

Level 0 of the first TIFF series is read with its declared axes, or the
caller's ``data_axes``::

    YXS    interleaved samples, e.g. an RGB H&E scan
    SYX    planar samples
    CYX    channels, e.g. an IF stack or an H&E stored as Hematoxylin/Eosin/Residual
    YX     one channel

Samples become channels named ``r, g, b(, a)`` only when the TIFF declares an
RGB colour model; otherwise channels take their OME names or IDs, and
positional indexes without OME metadata or when ``data_axes`` reads another
axis as the channels. Three channels are never guessed to be RGB. Axes the
file declares that cannot become ``c, y, x`` are malformed content and raise
``ReaderFormatError``; ``data_axes`` that do not fit the file raise
``ValueError`` with a note naming the image.
"""

from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyarrow.csv as pacsv
from spatialdata.models import Image2DModel
from spatialdata.transformations import Affine, Scale

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils.csv import csv_errors, csv_header
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.image import (
    inspect_tiff,
    make_raster_options,
    normalize_cyx_image,
    read_tiff,
    validate_data_axes,
)
from spatialdata_io.readers._utils.paths import require_file
from spatialdata_io.readers.xenium._layout import AlignmentKeypoints
from spatialdata_io.readers.xenium._schemas import ALIGNMENT_TYPES, KEYPOINT_TYPES, validate_header

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray
    from spatialdata.transformations import BaseTransformation
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image import (
        RasterOptions,
    )
    from spatialdata_io.readers._utils.paths import ArtifactFile

_AXES = ("c", "y", "x")
_MATRIX_SHAPE = (3, 3)
_MIN_KEYPOINTS = 3
_CONTEXT = ReaderErrorContext("xenium", "aligned image")


def _invertible_xy(matrix: NDArray[np.float64]) -> bool:
    """Test the four finite XY coefficients exactly, including subnormal scales."""
    # An extreme scale can overflow or underflow a floating-point determinant
    # even when the two columns are identical.
    a, b, c, d = (Fraction(float(value)) for value in matrix[:2, :2].flat)
    return a * d != b * c


def read_alignment(path: ArtifactFile, *, context: ReaderErrorContext) -> NDArray[np.float64]:
    """Read a 3 x 3 alignment matrix without header, with last row ``[0, 0, 1]``.

    Raises
    ------
    ReaderFormatError
        If the file is not three records of three finite numbers, has another
        last row, or is not invertible.
    """
    with csv_errors(context=context, path=path):
        table = pacsv.read_csv(
            path,
            read_options=pacsv.ReadOptions(column_names=ALIGNMENT_TYPES.names, use_threads=False),
            convert_options=pacsv.ConvertOptions(
                column_types=ALIGNMENT_TYPES,
                include_columns=ALIGNMENT_TYPES.names,
                null_values=[],
                strings_can_be_null=False,
            ),
        )
    matrix = np.column_stack([column.to_numpy() for column in table.columns])
    if (
        matrix.shape != _MATRIX_SHAPE
        or not np.isfinite(matrix).all()
        or not np.array_equal(matrix[2], [0.0, 0.0, 1.0])
        or not _invertible_xy(matrix)
    ):
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"matrix {matrix.tolist()}",
            expected="a 3 x 3 comma-separated finite invertible matrix with last row 0,0,1",
        )
    return matrix


def read_keypoint_alignment(path: ArtifactFile, *, context: ReaderErrorContext) -> NDArray[np.float64]:
    """Fit the documented Xenium Explorer similarity from image to morphology pixels.

    At least three finite, noncollinear pairs must constrain the fit. The
    orthogonal part may include a reflection. Invalid data raise ReaderFormatError.
    """
    names = csv_header(path, context=context)
    validate_header(names, KEYPOINT_TYPES.names, path=path, context=context)
    with csv_errors(context=context, path=path):
        table = pacsv.read_csv(
            path,
            read_options=pacsv.ReadOptions(use_threads=False),
            convert_options=pacsv.ConvertOptions(
                column_types=KEYPOINT_TYPES,
                include_columns=KEYPOINT_TYPES.names,
                null_values=[],
                strings_can_be_null=False,
            ),
        )
    xy = np.column_stack([column.to_numpy() for column in table.columns])
    expected = "at least three finite noncollinear keypoint pairs constraining an invertible similarity transform"
    if len(xy) < _MIN_KEYPOINTS or not np.isfinite(xy).all():
        raise ReaderFormatError(context=context, path=path, found="too few or nonfinite keypoints", expected=expected)

    fixed, moving = xy[:, :2], xy[:, 2:]
    with np.errstate(over="ignore", invalid="ignore"):
        fixed_center, moving_center = fixed.mean(axis=0), moving.mean(axis=0)
        source = moving - moving_center
        cross = (fixed - fixed_center).T @ source
        squared_radius = np.sum(source**2)
    if not np.isfinite(cross).all() or not np.isfinite(squared_radius):
        raise ReaderFormatError(context=context, path=path, found="keypoint fit overflow", expected=expected)

    # Orthogonal Procrustes allows both rotations and reflections. The common
    # scale minimizes squared distances after applying that orthogonal map.
    left, singular, right = np.linalg.svd(cross)
    if singular[1] <= np.finfo(np.float64).eps * 2 * singular[0]:
        raise ReaderFormatError(context=context, path=path, found="degenerate keypoint fit", expected=expected)
    with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
        scale = singular.sum() / squared_radius
        linear = scale * (left @ right)
        translation = fixed_center - linear @ moving_center
    if scale <= 0 or not np.isfinite(linear).all() or not np.isfinite(translation).all():
        raise ReaderFormatError(context=context, path=path, found="unrepresentable keypoint fit", expected=expected)

    matrix = np.eye(3)
    matrix[:2, :2] = linear
    matrix[:2, 2] = translation
    return matrix


def read_global_transformation(
    alignment: ArtifactFile | AlignmentKeypoints,
    *,
    pixel_size: float,
    context: ReaderErrorContext,
) -> Affine:
    """Read the registration and map image pixels to Xenium morphology micrometres."""
    if isinstance(alignment, AlignmentKeypoints):
        path = alignment.file
        context = replace(context, artifact="image alignment keypoints")
        matrix = read_keypoint_alignment(path, context=context)
    else:
        path = alignment
        context = replace(context, artifact="image alignment")
        matrix = read_alignment(path, context=context)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        matrix[:2] *= pixel_size
        if not np.isfinite(matrix).all() or not _invertible_xy(matrix):
            raise ReaderFormatError(
                context=context,
                path=path,
                found=f"unrepresentable alignment at {pixel_size} µm/pixel",
                expected="a finite, invertible image-to-micrometre transform",
            )
    return Affine(matrix, input_axes=("x", "y"), output_axes=("x", "y"))


def read_post_xenium_image(
    image: ArtifactFile,
    *,
    transformations: dict[str, BaseTransformation],
    data_axes: str | None,
    raster: RasterOptions,
    context: ReaderErrorContext,
) -> DataArray | DataTree:
    """Return lazy CYX pixels with their supplied SpatialData transformation.

    Raises
    ------
    ValueError
        If lowercase ``data_axes`` cannot be mapped to CYX for the image (with
        a note naming it), or ``raster`` requests more downsampling than the
        image extent allows.
    ReaderFormatError
        If the image metadata or its declared axes are malformed.
    """
    metadata = inspect_tiff(image, context=context)
    lazy = read_tiff(metadata, series=0, level=0, context=context)
    data, channels = normalize_cyx_image(lazy, data_axes, tiff=(metadata, 0), context=context, path=image)
    raster.validate_image_pyramid(data, element="the post-Xenium image")

    return Image2DModel.parse(
        data,
        dims=_AXES,
        c_coords=channels,
        rgb=False,
        scale_factors=raster.model_scale_factors,
        chunks=raster.image_chunks(),
        transformations=transformations,
    )


def xenium_aligned_image(  # noqa: PLR0913, RUF100 - Explicit source interpretation and raster options.
    image_file: str | Path,
    alignment_file: str | Path | None = None,
    *,
    pixel_size: float,
    already_registered: bool = False,
    data_axes: str | None = None,
    scale_factors: Sequence[int] = DEFAULT_SCALE_FACTORS,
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
    return read_post_xenium_image(
        image, transformations={"global": transformation}, data_axes=axes, raster=raster, context=_CONTEXT
    )
