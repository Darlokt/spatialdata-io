"""Interpret 10x Explorer matrices and landmark pairs for post-run images.

The supplied matrix maps post-run image pixels to full-resolution DAPI
pixels. When both files are selected, the matrix takes precedence. Warn
if the landmarks cannot be checked or their median residual exceeds ten
DAPI pixels. Checking before calibration keeps that threshold independent
of the pixel size.

Fitting reads all landmarks eagerly. The default similarity fit allows
reflection. An explicit affine fit also permits shear and independent
axis scales. Invalid landmarks prevent a requested fit. Neither operation
reads TIFF pixels.

References
----------
- `10x Genomics, Image alignment in 10x Explorer
  <https://www.10xgenomics.com/support/software/tenx-explorer/latest/tutorials/image-alignment>`_
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict, cast

import numpy as np
import pyarrow.csv as pacsv
from spatialdata.transformations import Identity

from spatialdata_io.readers._explorer._schemas import ALIGNMENT_TYPES, KEYPOINT_TYPES, validate_keypoint_header
from spatialdata_io.readers._explorer.transforms import fit_keypoints, invertible_xy, physical_transform
from spatialdata_io.readers._utils.csv.header import csv_errors, csv_header
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderFormatError, warn_user

if TYPE_CHECKING:
    from numpy.typing import NDArray
    from spatialdata.transformations import Affine, BaseTransformation

    from spatialdata_io.readers._explorer.transforms import RecoveredPitch
    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_MATRIX_SHAPE = (3, 3)
_MATRIX_BLOCK_BYTES = 1024 * 1024
_MIN_KEYPOINTS = 3
_MAX_MEDIAN_RESIDUAL_PX = 10.0


@dataclass(frozen=True, slots=True)
class AlignmentKeypoints:
    """10x Explorer keypoints and their registration model."""

    file: ArtifactFile
    model: Literal["similarity", "affine"] = "similarity"
    automatic: bool = False


@dataclass(frozen=True, slots=True)
class AlignmentPair:
    """A supplied alignment matrix and keypoints for the same H&E image."""

    matrix: ArtifactFile
    keypoints: ArtifactFile


type ImageAlignment = ArtifactFile | AlignmentKeypoints | AlignmentPair
type HeAlignment = Literal["auto", "similarity", "affine"]


@dataclass(frozen=True, slots=True)
class AlignedImage:
    """A post-run image and its optional registration artifacts."""

    file: ArtifactFile
    kind: Literal["he", "if"]
    alignment: ImageAlignment | None

    @property
    def name(self) -> str:
        """Return the output key for the H&E or immunofluorescence image."""
        return f"{self.kind}_image"


def read_alignment(path: ArtifactFile, *, context: ReaderErrorContext) -> NDArray[np.float64]:
    """Read an invertible, finite 3 x 3 transform from image to DAPI pixels.

    The headerless CSV must end with the row ``0,0,1``. Each record must
    fit in a 1 MiB block. Return an owned float64 matrix for calibration.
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


class ImageRegistration(TypedDict):
    """Effective registration and optional independent landmark check in morphology pixels."""

    coordinate_system: str
    units: Literal["micrometres", "pixels"]
    source: Literal["matrix", "keypoints", "unregistered"]
    landmark_check: Literal["not_applicable", "not_supplied", "unavailable", "passed", "high_residual"]
    fit_model: NotRequired[Literal["similarity", "affine"]]
    landmark_count: NotRequired[int]
    median_residual_px: NotRequired[float]
    max_residual_px: NotRequired[float]


def image_metadata(value: dict[str, ImageRegistration] | RecoveredPitch) -> dict[str, JsonValue]:
    """Publish completed Explorer registration or calibration records as JSON."""
    # Both TypedDicts contain only JSON scalars. Mutable dictionaries are
    # invariant, so widen the records only at publication without copying.
    return cast("dict[str, JsonValue]", value)


def _check_alignment(
    pair: AlignmentPair, matrix: NDArray[np.float64], *, pixel_size: float, context: ReaderErrorContext
) -> ImageRegistration:
    """Check the supplied matrix in morphology pixels without refitting it."""
    facts = ImageRegistration(
        source="matrix", coordinate_system="global", units="micrometres", landmark_check="unavailable"
    )
    try:
        fixed, moving = _read_keypoints(pair.keypoints, context=context)
    except (ReaderFormatError, OSError) as error:
        warn_user(f"{context.reader}: could not check H&E alignment using {pair.keypoints.name!r}. {error}")
        return facts

    with np.errstate(over="ignore", invalid="ignore"):
        delta = moving @ matrix[:2, :2].T + matrix[:2, 2] - fixed
        residuals = np.hypot(delta[:, 0], delta[:, 1])
        median = float(np.median(residuals))
        maximum = float(residuals.max())
    facts["landmark_count"] = len(residuals)
    if not np.isfinite(median) or not np.isfinite(maximum):
        warn_user(
            f"{context.reader}: could not check H&E alignment using {pair.keypoints.name!r}. "
            "The supplied matrix gives unrepresentable landmark residuals."
        )
        return facts
    high = median > _MAX_MEDIAN_RESIDUAL_PX
    if high:
        warn_user(
            f"{context.reader}: H&E alignment {pair.matrix.name!r} has a median residual of "
            f"{median:.2f} px ({median * pixel_size:.2f} µm) across {len(residuals)} landmarks "
            f"in {pair.keypoints.name!r}, exceeding {_MAX_MEDIAN_RESIDUAL_PX:g} morphology pixels. "
            f"The maximum residual is {maximum:.2f} px ({maximum * pixel_size:.2f} µm)."
        )
    facts["landmark_check"] = "high_residual" if high else "passed"
    facts["median_residual_px"] = median
    facts["max_residual_px"] = maximum
    return facts


def read_global_transformation(
    alignment: ImageAlignment,
    *,
    pixel_size: float,
    context: ReaderErrorContext,
) -> tuple[Affine, ImageRegistration]:
    """Map image pixels to morphology micrometres and check paired landmarks when supplied."""
    if isinstance(alignment, AlignmentKeypoints):
        path = alignment.file
        context = replace(context, artifact="image alignment keypoints")
        matrix = read_keypoint_alignment(path, context=context, model=alignment.model)
        facts = ImageRegistration(
            coordinate_system="global",
            units="micrometres",
            source="keypoints",
            landmark_check="not_applicable",
            fit_model=alignment.model,
        )
    else:
        path = alignment.matrix if isinstance(alignment, AlignmentPair) else alignment
        context = replace(context, artifact="image alignment")
        matrix = read_alignment(path, context=context)
        if isinstance(alignment, AlignmentPair):
            facts = _check_alignment(
                alignment, matrix, pixel_size=pixel_size, context=replace(context, artifact="image alignment keypoints")
            )
        else:
            facts = ImageRegistration(
                coordinate_system="global", units="micrometres", source="matrix", landmark_check="not_supplied"
            )
    try:
        return physical_transform(matrix, pixel_size=pixel_size), facts
    except np.linalg.LinAlgError as error:
        raise ReaderFormatError(
            context=context, path=path, found=str(error), expected="a finite, invertible image-to-micrometre transform"
        ) from error


def image_registration(
    alignment: ImageAlignment | None, *, pixel_size: float | None, pixel_frame: str, context: ReaderErrorContext
) -> tuple[dict[str, BaseTransformation], ImageRegistration]:
    """Pair a stain's transform and public registration facts from the same read."""
    if alignment is None:
        warn_user(
            f"{context.reader}: {context.artifact} has no matching alignment. "
            f"Keeping it unregistered in {pixel_frame}, outside the global micrometre frame."
        )
        return {pixel_frame: Identity()}, ImageRegistration(
            source="unregistered", landmark_check="not_applicable", coordinate_system=pixel_frame, units="pixels"
        )

    if pixel_size is None:
        raise ReaderFormatError(
            context=context,
            found="alignment without pixel_size",
            expected="manifest pixel_size or a calibrated morphology or mask selected for the same acquisition",
        )

    transform, facts = read_global_transformation(alignment, pixel_size=pixel_size, context=context)
    if isinstance(alignment, AlignmentKeypoints) and alignment.automatic:
        warn_user(
            f"{context.reader}: {context.artifact} has no alignment matrix. Fitted a {alignment.model} "
            f"transform from {alignment.file.name!r} to register the image in global micrometres."
        )

    return {"global": transform}, facts
