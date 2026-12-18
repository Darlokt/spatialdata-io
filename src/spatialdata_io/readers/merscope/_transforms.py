"""Read ``images/micron_to_mosaic_pixel_transform.csv`` and invert it for the mosaics.

The file holds a homogeneous 3x3 affine matrix that maps micrometre ``(x, y)``
positions, the frame of boundaries, transcripts and cell centroids, to mosaic
pixel ``(x, y)``: three nonempty rows of three whitespace-separated
coefficients, the last row ``0 0 1``. Blank lines are ignored. For example::

    2  0.25  10
    0  3     -7
    0  0      1

maps the micrometre position ``(2, 2)`` to the pixel ``(14.5, -1)``.

Mosaics are pixel grids, so their ``global`` (micrometre) transformation is the
inverse of this matrix. Scale, anisotropy, shear, reflection and translation
are preserved without resampling. The matrix and its inverse must both
be finite.

References
----------
https://vizgen.github.io/vizgen-postprocessing/analysis_vignettes/segmentation_heart_dataset_cellpose2.html
"""

from __future__ import annotations

from itertools import islice
from typing import TYPE_CHECKING

import numpy as np
from spatialdata.transformations import Affine

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note

if TYPE_CHECKING:
    from collections.abc import Iterable

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_AFFINE_SHAPE = (3, 3)


def read_transform(path: ArtifactFile) -> Affine:
    """Return the validated inverse mapping mosaic pixels into source micrometres.

    The vendor file maps physical XY to image pixels. SpatialData needs
    the opposite direction. Reject singular matrices and nonfinite values
    in either direction before attaching the affine to any image.
    """
    context = SourceIdentity("merscope", "micron-to-mosaic transform")
    try:
        with path.open(encoding="utf-8") as source:
            matrix = _parse_matrix(source)
    except OSError as error:
        add_source_note(error, context, path)
        raise
    except (UnicodeError, ValueError) as error:
        message = "Expected a 3x3 space-delimited numeric matrix. Found malformed transform values."
        failure = ReaderFormatError(message)
        add_source_note(failure, context, path)
        raise failure from error

    # A nonfinite coefficient can still give a finite inverse, e.g. diag(inf, 1, 1).
    if not np.isfinite(matrix).all() or not np.array_equal(matrix[-1], [0, 0, 1]):
        message = f"Expected a finite 3x3 matrix with homogeneous row [0, 0, 1]. Found matrix shape/values {matrix!r}."
        failure = ReaderFormatError(message)
        add_source_note(failure, context, path)
        raise failure

    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError as error:
        message = "Expected an invertible affine transform. Found singular XY calibration."
        failure = ReaderFormatError(message)
        add_source_note(failure, context, path)
        raise failure from error
    if not np.isfinite(inverse).all():
        message = "Expected a finite float64 inverse affine. Found nonfinite inverse calibration."
        failure = ReaderFormatError(message)
        add_source_note(failure, context, path)
        raise failure
    return Affine(inverse, input_axes=("x", "y"), output_axes=("x", "y"))


def _parse_matrix(source: Iterable[str]) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    """Parse exactly nine textual coefficients in row-major order."""
    rows = list(islice((line.split() for line in source if line.strip()), _AFFINE_SHAPE[0] + 1))
    if len(rows) != _AFFINE_SHAPE[0] or any(len(row) != _AFFINE_SHAPE[1] for row in rows):
        message = "Expected exactly three rows of three coefficients."
        raise ValueError(message)
    values = [float(token) for row in rows for token in row]
    return np.asarray(values, dtype=np.float64).reshape(_AFFINE_SHAPE)
