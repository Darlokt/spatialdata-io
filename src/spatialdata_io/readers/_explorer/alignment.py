"""Read 10x Explorer registration files and reconcile paired H&E landmarks.

The `10x Explorer alignment guide
<https://www.10xgenomics.com/support/software/tenx-explorer/latest/tutorials/image-alignment>`_
describes the CSV exports.
A row-major matrix takes post-run image pixels into full-resolution DAPI
pixels. Its last row is ``[0, 0, 1]``. Landmarks instead pair points observed
on the two pixel grids. Matrix parsing reads bounded Arrow batches and keeps
three rows. Fitting requires all landmark pairs and reads them eagerly.
No TIFF pixels are needed for either operation.

The following choices belong to the readers. When discovery selects a
matrix together with landmarks, keep the supplied transform and use the
landmarks to check it. Warn if the median distance exceeds ten morphology
pixels or if the optional check fails. An explicitly requested fit requires
usable landmarks and propagates failures. Perform the residual check before
converting to micrometres so the threshold is independent of calibration.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import numpy as np
import pyarrow.csv as pacsv

from spatialdata_io.readers._explorer._schemas import ALIGNMENT_TYPES, KEYPOINT_TYPES, validate_keypoint_header
from spatialdata_io.readers._explorer.transforms import fit_keypoints, invertible_xy, physical_transform
from spatialdata_io.readers._utils.csv.header import csv_errors, csv_header
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderFormatError, warn_user

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from spatialdata.transformations import Affine

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_MATRIX_SHAPE = (3, 3)
_MATRIX_BLOCK_BYTES = 1024 * 1024
_MIN_KEYPOINTS = 3
_MAX_MEDIAN_RESIDUAL_PX = 10.0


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


def read_alignment(path: ArtifactFile, *, context: ReaderErrorContext) -> NDArray[np.float64]:
    """Read a 3 x 3 alignment matrix without header, with last row ``[0, 0, 1]``.

    Parameters
    ----------
    path
        Validated matrix CSV. Each record must fit within a 1 MiB block.
    context
        Reader and artifact identity for parsing and validation failures.

    Returns
    -------
    numpy.ndarray
        Owned float64 transform from image pixels to morphology pixels.

    Raises
    ------
    ReaderFormatError
        If the file is not three records of three finite numbers, has another
        last row, or is not invertible.
    """
    expected = "a 3 x 3 comma-separated finite invertible matrix with last row 0,0,1"
    matrix = np.empty(_MATRIX_SHAPE, dtype=np.float64)
    rows = 0
    with (
        open_csv_stream(path, context=context, compressed=False) as source,
        csv_errors(context=context, path=path),
        pacsv.open_csv(
            source,
            read_options=pacsv.ReadOptions(
                column_names=ALIGNMENT_TYPES.names, use_threads=False, block_size=_MATRIX_BLOCK_BYTES
            ),
            convert_options=pacsv.ConvertOptions(
                column_types=ALIGNMENT_TYPES,
                include_columns=ALIGNMENT_TYPES.names,
                null_values=[],
                strings_can_be_null=False,
            ),
        ) as batches,
    ):
        for batch in batches:
            end = rows + batch.num_rows
            if end > len(matrix):
                raise ReaderFormatError(
                    context=context, path=path, found="more than three matrix rows", expected=expected
                )
            matrix[rows:end] = np.column_stack([column.to_numpy() for column in batch.columns])
            rows = end

    if rows != len(matrix):
        raise ReaderFormatError(context=context, path=path, found=f"{rows} matrix rows", expected=expected)
    if not np.isfinite(matrix).all() or not np.array_equal(matrix[2], [0.0, 0.0, 1.0]) or not invertible_xy(matrix):
        raise ReaderFormatError(context=context, path=path, found=f"matrix {matrix.tolist()}", expected=expected)
    return matrix


def _read_keypoints(
    path: ArtifactFile, *, context: ReaderErrorContext
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Read finite XY pairs in fixed morphology and moving image pixel coordinates."""
    names = csv_header(path, context=context)
    validate_keypoint_header(names, path=path, context=context)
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
    try:
        return fit_keypoints(fixed, moving, model=model)
    except np.linalg.LinAlgError as error:
        raise ReaderFormatError(
            context=context,
            path=path,
            found=str(error),
            expected=f"at least three finite noncollinear keypoint pairs constraining an invertible {model} transform",
        ) from error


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
    try:
        return physical_transform(matrix, pixel_size=pixel_size)
    except np.linalg.LinAlgError as error:
        raise ReaderFormatError(
            context=context, path=path, found=str(error), expected="a finite, invertible image-to-micrometre transform"
        ) from error
