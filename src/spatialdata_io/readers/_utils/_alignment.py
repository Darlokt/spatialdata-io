"""Read post-run H&E and IF images registered with 10x Explorer.

A headerless, row-major 3 x 3 alignment matrix maps image pixels into the
full-resolution DAPI morphology grid, with X right and Y down. Compose it
with the morphology pixel size to express the result in ROI micrometres.
Check a supplied matrix against paired H&E landmarks when available.
When matching keypoints are the only registration, fit the chosen model from
``alignmentX/Y`` to ``fixedX/Y``. A full affine is the default H&E fit.
Readers choose the coordinate system for images with no registration.

See the `10x Explorer alignment specification and landmark algorithm
<https://www.10xgenomics.com/support/software/tenx-explorer/latest/tutorials/image-alignment#image-alignment-algorithm>`_
and the `10x coordinate conversion guide
<https://kb.10xgenomics.com/hc/en-us/articles/35386990499853-How-can-I-convert-coordinates-between-H-E-image-and-Xenium-data>`_.

Read the first TIFF series at level 0, with native channel metadata and
lazy tiles. YXS interleaved samples and SYX planar samples become CYX.
RGB(A) names come from a declared colour model. Other channels use OME
names or IDs when present. Layout discovery, sidecar matching and path
containment belong to the calling reader.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from typing import TYPE_CHECKING, Literal

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
from spatialdata.models import Image2DModel
from spatialdata.transformations import Affine

from spatialdata_io.readers._utils.csv import csv_errors, csv_header
from spatialdata_io.readers._utils.errors import ReaderFormatError, warn_user
from spatialdata_io.readers._utils.image._cyx import normalize_cyx_image
from spatialdata_io.readers._utils.image.tiff import inspect_tiff, read_tiff

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from spatialdata.transformations import BaseTransformation
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.image._options import RasterOptions
    from spatialdata_io.readers._utils.paths import ArtifactFile

_AXES = ("c", "y", "x")
_MATRIX_SHAPE = (3, 3)
_XY_DIMENSIONS = 2
_MIN_KEYPOINTS = 3
_MAX_MEDIAN_RESIDUAL_PX = 10.0
_ALIGNMENT_TYPES = pa.schema([(str(index), pa.float64()) for index in range(3)])
_KEYPOINT_TYPES = pa.schema([(name, pa.float64()) for name in ("fixedX", "fixedY", "alignmentX", "alignmentY")])


@dataclass(frozen=True, slots=True)
class AlignmentKeypoints:
    """10x Explorer keypoints and their registration model."""

    file: ArtifactFile
    model: Literal["similarity", "affine"]


@dataclass(frozen=True, slots=True)
class AlignmentPair:
    """A supplied alignment matrix and keypoints for the same H&E image."""

    matrix: ArtifactFile
    keypoints: ArtifactFile


type ImageAlignment = ArtifactFile | AlignmentKeypoints | AlignmentPair
type HeAlignment = Literal["auto", "similarity", "affine"]


def select_he_alignment(value: object, *, include_aligned_images: bool) -> HeAlignment | None:
    """Normalize the H&E registration mode for a bundle's aligned image selection."""
    if not isinstance(value, str):
        message = "he_alignment must be a string."
        raise TypeError(message)
    if value not in ("auto", "similarity", "affine"):
        message = "he_alignment must be 'auto', 'similarity' or 'affine'."
        raise ValueError(message)
    if not include_aligned_images and value != "auto":
        message = "An explicit he_alignment requires include_aligned_images=True."
        raise ValueError(message)
    return value if include_aligned_images else None


@dataclass(frozen=True, slots=True)
class AlignedImage:
    """A post-run image and its optional registration artifacts."""

    file: ArtifactFile
    kind: Literal["he", "if"]
    alignment: ImageAlignment | None

    @property
    def name(self) -> str:
        """Return the element name."""
        return f"{self.kind}_image"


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
            read_options=pacsv.ReadOptions(column_names=_ALIGNMENT_TYPES.names, use_threads=False),
            convert_options=pacsv.ConvertOptions(
                column_types=_ALIGNMENT_TYPES,
                include_columns=_ALIGNMENT_TYPES.names,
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


def _read_keypoints(
    path: ArtifactFile, *, context: ReaderErrorContext
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Read finite XY pairs in fixed morphology and moving image pixel coordinates."""
    names = csv_header(path, context=context)
    missing = [name for name in _KEYPOINT_TYPES.names if name not in names]
    if "" in names:
        raise ReaderFormatError(
            context=context, path=path, found=f"columns {names!r}", expected="nonempty keypoint column names"
        )
    if missing:
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"missing columns {missing!r} in {list(names)!r}",
            expected="the four keypoint fields and nonempty column names",
        )
    with csv_errors(context=context, path=path):
        table = pacsv.read_csv(
            path,
            read_options=pacsv.ReadOptions(use_threads=False),
            convert_options=pacsv.ConvertOptions(
                column_types=_KEYPOINT_TYPES,
                include_columns=_KEYPOINT_TYPES.names,
                null_values=[],
                strings_can_be_null=False,
            ),
        )
    xy = np.column_stack([column.to_numpy() for column in table.columns])
    if len(xy) < _MIN_KEYPOINTS or not np.isfinite(xy).all():
        raise ReaderFormatError(
            context=context,
            path=path,
            found="too few or nonfinite keypoints",
            expected="at least three finite keypoint pairs",
        )
    return xy[:, :2], xy[:, 2:]


def read_keypoint_alignment(
    path: ArtifactFile, *, context: ReaderErrorContext, model: Literal["similarity", "affine"]
) -> NDArray[np.float64]:
    """Fit a least-squares similarity or general affine from image to morphology pixels.

    At least three finite, noncollinear pairs must constrain an invertible fit.
    Both models allow reflection. Invalid data raise ReaderFormatError.
    """
    fixed, moving = _read_keypoints(path, context=context)
    expected = f"at least three finite noncollinear keypoint pairs constraining an invertible {model} transform"
    # Extreme finite coordinates can overflow intermediate float64 arithmetic.
    # Report invalid fits with the keypoint artifact's context.
    with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
        fixed_center, moving_center = fixed.mean(axis=0), moving.mean(axis=0)
        source = moving - moving_center
        target = fixed - fixed_center
        if not np.isfinite(source).all() or not np.isfinite(target).all():
            raise ReaderFormatError(context=context, path=path, found="keypoint fit overflow", expected=expected)

        if model == "affine":
            coefficients, _, rank, _ = np.linalg.lstsq(source, target, rcond=None)
            if rank != _XY_DIMENSIONS:
                raise ReaderFormatError(
                    context=context, path=path, found="degenerate source keypoints", expected=expected
                )
            linear = coefficients.T
        else:
            cross = target.T @ source
            squared_radius = np.sum(source**2)
            if not np.isfinite(cross).all() or not np.isfinite(squared_radius):
                raise ReaderFormatError(context=context, path=path, found="keypoint fit overflow", expected=expected)

            # Orthogonal Procrustes allows both rotations and reflections. The common
            # scale minimizes squared distances after applying that orthogonal map.
            left, singular, right = np.linalg.svd(cross)
            if singular[1] <= np.finfo(np.float64).eps * _XY_DIMENSIONS * singular[0]:
                raise ReaderFormatError(context=context, path=path, found="degenerate keypoint fit", expected=expected)
            scale = singular.sum() / squared_radius
            linear = scale * (left @ right)
            if scale <= 0:
                raise ReaderFormatError(
                    context=context, path=path, found="unrepresentable keypoint fit", expected=expected
                )
        translation = fixed_center - linear @ moving_center
        if not np.isfinite(linear).all() or not np.isfinite(translation).all():
            raise ReaderFormatError(context=context, path=path, found="unrepresentable keypoint fit", expected=expected)
        if model == "affine" and np.linalg.matrix_rank(linear) != _XY_DIMENSIONS:
            raise ReaderFormatError(
                context=context, path=path, found="singular affine fit from keypoints", expected=expected
            )

    matrix = np.eye(3)
    matrix[:2, :2] = linear
    matrix[:2, 2] = translation
    return matrix


def _warn_alignment_residual(
    pair: AlignmentPair, matrix: NDArray[np.float64], *, pixel_size: float, context: ReaderErrorContext
) -> None:
    """Check the supplied matrix in morphology pixels without refitting it."""
    try:
        fixed, moving = _read_keypoints(pair.keypoints, context=context)
    except (ReaderFormatError, OSError) as error:
        warn_user(f"{context.reader}: could not check H&E alignment using {pair.keypoints.name!r}. {error}")
        return

    with np.errstate(over="ignore", invalid="ignore"):
        delta = moving @ matrix[:2, :2].T + matrix[:2, 2] - fixed
        residuals = np.hypot(delta[:, 0], delta[:, 1])
        median = float(np.median(residuals))
        maximum = float(residuals.max())
    if not np.isfinite(median) or not np.isfinite(maximum):
        warn_user(
            f"{context.reader}: could not check H&E alignment using {pair.keypoints.name!r}. "
            "The supplied matrix gives unrepresentable landmark residuals."
        )
    elif median > _MAX_MEDIAN_RESIDUAL_PX:
        warn_user(
            f"{context.reader}: H&E alignment {pair.matrix.name!r} has a median residual of "
            f"{median:.2f} px ({median * pixel_size:.2f} µm) across {len(residuals)} landmarks "
            f"in {pair.keypoints.name!r}, exceeding {_MAX_MEDIAN_RESIDUAL_PX:g} morphology pixels. "
            f"The maximum residual is {maximum:.2f} px ({maximum * pixel_size:.2f} µm)."
        )


def read_global_transformation(
    alignment: ImageAlignment,
    *,
    pixel_size: float,
    context: ReaderErrorContext,
) -> Affine:
    """Map image pixels to morphology micrometres and check paired landmarks when supplied."""
    if isinstance(alignment, AlignmentKeypoints):
        path = alignment.file
        context = replace(context, artifact="image alignment keypoints")
        matrix = read_keypoint_alignment(path, context=context, model=alignment.model)
    else:
        path = alignment.matrix if isinstance(alignment, AlignmentPair) else alignment
        context = replace(context, artifact="image alignment")
        matrix = read_alignment(path, context=context)
        if isinstance(alignment, AlignmentPair):
            _warn_alignment_residual(
                alignment, matrix, pixel_size=pixel_size, context=replace(context, artifact="image alignment keypoints")
            )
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


def read_post_run_image(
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
    scale_factors = raster.image_scale_factors(data, element=f"the post-{context.reader.capitalize()} image")

    return Image2DModel.parse(
        data,
        dims=_AXES,
        c_coords=channels,
        rgb=False,
        scale_factors=scale_factors,
        chunks=raster.image_chunks(),
        transformations=transformations,
    )
