"""Bounded ingestion of Visium HD bin positions and the slide registration they define.

Each bin size stores its positions beside its counts::

    binned_outputs/
    ├── square_002um/spatial/tissue_positions.parquet   # native 2 µm grid, calibrates physical reads
    ├── square_008um/spatial/tissue_positions.parquet   # one row per 8 µm bin
    └── square_XXXum/spatial/tissue_positions.parquet   # any stored even size

A file has one row per square of its grid, in any order (schema in
``_schemas``). The 2 µm grid is 3350 x 3350 squares (6.5 mm capture area) or
5524 x 5524 (11 mm). A bin of ``size_um = 2k`` covers ``k x k`` native squares,
so its grid has ``ceil(n / k)`` rows and columns and the last row and column
may be partial.

``pxl_col_in_fullres``/``pxl_row_in_fullres`` are image x/y in full-resolution
pixels. For the 2 µm grid they are ``H(col, row)`` for one homography ``H``
from spot indices to image pixels. For a bin of factor ``k`` Space Ranger
writes ``H(k * col, k * row) + (H(k - 1, k - 1) - H(0, 0)) / 2``: the image
position of the bin's first spot, shifted by half the image displacement across
one full bin. Partial edge bins use the same offset.

Use the declared microscope homography when available, otherwise fit
one from native positions. Check every position in the native and selected
coarser grids, including bins absent from the matrix. The absolute tolerance
of 1e-9 pixels accommodates the roughly 1e-12 pixel residual observed on
real native grids and float64 rounding at full-resolution image extents.

Physical positions come from the manufactured grid. Retain the source
pixel columns in ``obs`` for traceability. Read Parquet in projected batches,
tracking grid coverage and collecting values only for selected rows.

References
----------
- `10x Genomics, Space Ranger spatial outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
- `10x Genomics, Space Ranger bin position calculation
  <https://github.com/10XGenomics/spaceranger/blob/0bc95c49e1c4db6247a97ed57998f7fe3719e2fa/lib/rust/spatial/src/stages/bin_count_matrix.rs#L99-L124>`_
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError, add_reader_context
from spatialdata_io.readers.visium_hd._schemas import (
    POSITIONS_SCHEMA,
    parse_bin_barcodes,
    validate_position_barcodes,
    validate_position_batch,
    validate_schema,
)
from spatialdata_io.readers.visium_hd._transforms import (
    SlideFrame,
    apply_projective,
    check_footprint,
    fit_homography,
)

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator

    from numpy.typing import NDArray

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.visium_hd._counts import Counts

MAX_PROJECTIVE_ERROR_PX = 1e-9
POSITION_BATCH_SIZE = 131_072
_COORDINATE_COLUMNS = ["array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres"]


def _context(version: str | None) -> ReaderErrorContext:
    """Identify the positions artifact and its detected Space Ranger version."""
    return ReaderErrorContext("visium_hd", "tissue positions", version)


@contextmanager
def _open(positions: ArtifactFile, *, version: str | None) -> Generator[pq.ParquetFile]:
    """Open one positions file, validate its schema and close it on exit."""
    try:
        with pq.ParquetFile(positions) as source:
            validate_schema(source.schema_arrow, POSITIONS_SCHEMA, positions, context=_context(version))
            yield source
    except pa.ArrowInvalid as error:
        raise ReaderFormatError(
            context=_context(version),
            path=positions,
            found=str(error),
            expected="a readable positions Parquet artifact",
        ) from error
    except OSError as error:
        add_reader_context(error, context=_context(version), path=positions)
        raise


def read_grid_shape(positions: ArtifactFile, *, version: str | None) -> tuple[int, int]:
    """Infer grid bounds from exact Parquet maxima, with a projected fallback.

    Footer statistics avoid a pixel-position scan when the optional feature
    slice is absent. The consuming iterator independently proves complete,
    nonnull, unique coverage inside these bounds.
    """
    with _open(positions, version=version) as source:
        if source.metadata.num_rows == 0:
            raise ReaderFormatError(
                context=_context(version),
                path=positions,
                found="zero position rows",
                expected="a nonempty rectangular grid",
            )

        indices = [
            next(i for i in range(source.metadata.num_columns) if source.schema.column(i).path == name)
            for name in ("array_row", "array_col")
        ]
        maxima = [-1, -1]
        have_statistics = True
        for i in range(source.metadata.num_row_groups):
            group = source.metadata.row_group(i)
            for axis, column in enumerate(indices):
                statistics = group.column(column).statistics
                if statistics is None or not statistics.has_min_max:
                    have_statistics = False
                    break
                maxima[axis] = max(maxima[axis], int(statistics.max))

        if not have_statistics:
            maxima = [-1, -1]
            for batch in source.iter_batches(batch_size=POSITION_BATCH_SIZE, columns=["array_row", "array_col"]):
                for axis, name in enumerate(("array_row", "array_col")):
                    column = batch.column(name)
                    if column.null_count:
                        raise ReaderFormatError(
                            context=_context(version),
                            path=positions,
                            found=f"null {name}",
                            expected="nonnull grid indices",
                        )
                    maxima[axis] = max(maxima[axis], int(column.to_numpy().max(initial=0)))

        return maxima[0] + 1, maxima[1] + 1


def _check_grid_size(
    source: pq.ParquetFile, positions: ArtifactFile, shape: tuple[int, int], *, version: str | None
) -> None:
    """Check declared dimensions against the footer before allocating grid buffers."""
    context = _context(version)
    if source.metadata.num_rows != shape[0] * shape[1]:
        raise ReaderFormatError(
            context=context,
            path=positions,
            found=f"{source.metadata.num_rows} rows",
            expected=f"complete grid {shape}",
        )


def _verified_batches(
    source: pq.ParquetFile, positions: ArtifactFile, shape: tuple[int, int], *, size_um: int, version: str | None
) -> Iterator[tuple[pa.RecordBatch, NDArray[np.int64]]]:
    """Yield typed batches with flat indices while verifying complete and unique grid coverage."""
    context = _context(version)
    seen = np.zeros(shape[0] * shape[1], dtype=np.bool_)
    for batch in source.iter_batches(batch_size=POSITION_BATCH_SIZE, columns=POSITIONS_SCHEMA.names):
        validate_position_batch(batch, positions, context=context)

        rows = batch.column("array_row").to_numpy()
        cols = batch.column("array_col").to_numpy()
        if np.any(rows >= shape[0]) or np.any(cols >= shape[1]):
            raise ReaderFormatError(
                context=context, path=positions, found="out-of-grid indices", expected=f"indices within {shape}"
            )

        indices = rows.astype(np.int64) * shape[1] + cols
        # Strict row-major order proves uniqueness within this batch only.
        increasing = np.all(indices[1:] > indices[:-1])
        if np.any(seen[indices]) or (not increasing and np.unique(indices).size != indices.size):
            raise ReaderFormatError(
                context=context, path=positions, found="duplicate grid indices", expected="one row per grid site"
            )
        validate_position_barcodes(batch, size_um, positions, context=context)
        seen[indices] = True
        yield batch, indices


def _pixels(batch: pa.RecordBatch) -> NDArray[np.float64]:
    """Return the batch's image positions as x/y columns."""
    return np.column_stack(
        (batch.column("pxl_col_in_fullres").to_numpy(), batch.column("pxl_row_in_fullres").to_numpy())
    )


def _grid(batch: pa.RecordBatch) -> NDArray[np.float64]:
    """Return the batch's grid indices as col/row (x/y) columns."""
    return np.stack(
        (batch.column("array_col").to_numpy(), batch.column("array_row").to_numpy()), axis=1, dtype=np.float64
    )


class _PositionSelection:
    """Collect an owned matrix's selected grid rows while scanning source positions.

    Allocate buffers only for the requested barcodes. Each source batch
    fills its matching rows in matrix order. Call ``to_frame`` only after
    the full source scan has established complete and unique coverage.
    """

    __slots__ = (
        "_cols",
        "_names",
        "_order",
        "_rows",
        "_sorted_indices",
        "_tissue",
        "_x",
        "_y",
    )

    def __init__(
        self,
        positions: ArtifactFile,
        shape: tuple[int, int],
        names: pd.Index[str],
        size_um: int,
        *,
        version: str | None,
    ) -> None:
        """Allocate selected-row buffers and index matrix barcodes by flattened grid position."""
        self._names = names
        self._rows, self._cols = parse_bin_barcodes(names, size_um, shape, positions, version=version)
        indices = self._rows.astype(np.int64) * shape[1] + self._cols

        # Search spatially sorted IDs, then scatter values back into matrix order.
        self._order = np.argsort(indices)
        self._sorted_indices = indices[self._order]

        self._tissue = np.empty(len(names), dtype=np.uint8)
        self._x = np.empty(len(names), dtype=np.float64)
        self._y = np.empty(len(names), dtype=np.float64)

    def add(self, batch: pa.RecordBatch, indices: NDArray[np.int64]) -> None:
        """Scatter one verified source batch into the corresponding selected rows."""
        matches = np.searchsorted(self._sorted_indices, indices)
        source_rows = np.flatnonzero(matches < len(self._names))
        source_rows = source_rows[self._sorted_indices[matches[source_rows]] == indices[source_rows]]
        if not source_rows.size:
            return
        destination = self._order[matches[source_rows]]

        self._tissue[destination] = batch.column("in_tissue").to_numpy()[source_rows]
        self._x[destination] = batch.column("pxl_col_in_fullres").to_numpy()[source_rows]
        self._y[destination] = batch.column("pxl_row_in_fullres").to_numpy()[source_rows]

    def to_frame(self) -> pd.DataFrame:
        """Return the selected rows after the complete source grid has been verified."""
        result = pa.table(
            {
                "in_tissue": self._tissue,
                "array_row": self._rows,
                "array_col": self._cols,
                "pxl_row_in_fullres": self._y,
                "pxl_col_in_fullres": self._x,
            }
        ).to_pandas(types_mapper=pd.ArrowDtype)
        result.index = self._names
        return result


def read_positions(  # noqa: PLR0913, RUF100 - Explicit file, grid, population, size, frame and version.
    positions: ArtifactFile,
    shape: tuple[int, int],
    names: pd.Index[str],
    size_um: int,
    frame: SlideFrame | None,
    *,
    version: str | None,
    matrix_path: ArtifactFile,
) -> pd.DataFrame:
    """Align verified grid rows and check registration when a slide frame is available.

    Returns the selected rows' ``in_tissue``, grid indices and source pixel
    positions in the order of ``names`` (the count matrix barcodes).
    """
    selected = _PositionSelection(matrix_path, shape, names, size_um, version=version)
    registration = ReaderErrorContext("visium_hd", f"{size_um} micrometre positions", version)
    factor = size_um // 2
    if frame is not None:
        # Space Ranger offsets coarse centres by half the image span of the first block of native sites.
        corners = apply_projective(
            frame.spot_to_image, np.array([[0, 0], [factor - 1, factor - 1]], dtype=np.float64), context=registration
        )
        offset = (corners[1] - corners[0]) / 2
    else:
        offset = None

    # Verify the entire observed grid, including positions outside the matrix.
    with _open(positions, version=version) as source:
        _check_grid_size(source, positions, shape, version=version)
        for batch, indices in _verified_batches(source, positions, shape, size_um=size_um, version=version):
            if frame is not None and offset is not None:
                _check_registration(
                    frame.spot_to_image,
                    factor * _grid(batch),
                    _pixels(batch) - offset,
                    positions=positions,
                    registration=registration,
                    description="cross-bin",
                )
            selected.add(batch, indices)
    return selected.to_frame()


def _check_registration(  # noqa: PLR0913, RUF100 - Explicit native registration witness and artifact context.
    matrix: NDArray[np.float64],
    grid: NDArray[np.float64],
    pixels: NDArray[np.float64],
    *,
    positions: ArtifactFile,
    registration: ReaderErrorContext,
    description: str,
) -> None:
    """Check every supplied pixel centre against its projective position."""
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            differences = apply_projective(matrix, grid, context=registration) - pixels
            error_px = np.max(np.hypot(differences[:, 0], differences[:, 1]), initial=0.0)
    except ReaderFormatError as error:
        raise ReaderFormatError(
            context=registration,
            path=positions,
            found=f"{description} map has {error.found}",
            expected=error.expected,
        ) from error
    if not error_px <= MAX_PROJECTIVE_ERROR_PX:
        raise ReaderFormatError(
            context=registration,
            path=positions,
            found=f"{description} registration residual {error_px:.6g} pixels",
            expected=f"one exact homography with residual <= {MAX_PROJECTIVE_ERROR_PX:g} pixels on every bin",
        )


def fit_slide_frame(  # noqa: PLR0913 - Native grid and optional declared registration and counts.
    positions: ArtifactFile,
    shape: tuple[int, int],
    *,
    version: str | None,
    microscope: NDArray[np.float64] | None = None,
    matrix: Counts | None = None,
    size_um: int = 2,
    registration_path: ArtifactFile | None = None,
) -> tuple[SlideFrame, pd.DataFrame | None]:
    """Fit the physical image frame in two bounded scans of the reference grid.

    A centered covariance reduction fits the affine using every source bin.
    The first scan verifies the complete grid and fills any selected matrix
    rows. It checks a declared homography, or samples up to nine well-spread
    correspondences to fit one. The second scan checks the fitted homography
    when needed and measures the affine residual, using the same open Parquet
    source and only the four coordinate columns.
    """
    registration = ReaderErrorContext("visium_hd", f"{size_um} micrometre positions", version)
    if min(shape) <= 1:
        raise ReaderFormatError(
            context=registration, path=positions, found=f"grid {shape}", expected="a two-dimensional calibration grid"
        )

    with _open(positions, version=version) as source:
        _check_grid_size(source, positions, shape, version=version)
        selected = (
            _PositionSelection(matrix.path, shape, matrix.obs.index, size_um, version=version)
            if matrix is not None
            else None
        )

        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                frame = _fit(
                    source,
                    positions,
                    shape,
                    selected,
                    microscope,
                    size_um=size_um,
                    registration_path=registration_path,
                    registration=registration,
                )
        except ReaderFormatError as error:
            # Keep the feature-slice path for failures in a declared transform.
            if error.path is not None:
                raise
            raise ReaderFormatError(
                context=error.context, path=positions, found=error.found, expected=error.expected
            ) from error
        except (np.linalg.LinAlgError, FloatingPointError) as error:
            raise ReaderFormatError(
                context=registration, path=positions, found=str(error), expected="a finite full-rank registration"
            ) from error

    return frame, selected.to_frame() if selected is not None else None


def _check_domain(
    homography: NDArray[np.float64], shape: tuple[int, int], path: ArtifactFile, context: ReaderErrorContext
) -> None:
    """Reject a projective horizon anywhere in the slide, including the outer half-pitch."""
    # Native coordinates name centres. The continuous slide extends half
    # a pitch beyond the first and last centres, including at the edges.
    height, width = shape
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float64) - 0.5
    try:
        check_footprint(homography, corners, context=context)
    except ReaderFormatError as error:
        raise ReaderFormatError(
            context=context,
            path=path,
            found=error.found,
            expected=error.expected,
        ) from error


def _fit(  # noqa: PLR0913 - Calibration inputs and the two artifact contexts.
    source: pq.ParquetFile,
    positions: ArtifactFile,
    shape: tuple[int, int],
    selected: _PositionSelection | None,
    microscope: NDArray[np.float64] | None,
    *,
    size_um: int,
    registration_path: ArtifactFile | None,
    registration: ReaderErrorContext,
) -> SlideFrame:
    """Reduce all source sites, then verify the fitted map in a projected pass.

    Use the declared homography or fit one from landmarks on the reference
    grid. Independently fit an affine approximation from every site for
    microscope images. A second scan measures its maximum and RMS errors
    in micrometres and checks any inferred homography against every site.
    """
    version = registration.detected_version
    sample_rows = np.unique([0, shape[0] // 2, shape[0] - 1])
    sample_cols = np.unique([0, shape[1] // 2, shape[1] - 1])
    sample_source: list[NDArray[np.float64]] = []
    sample_target: list[NDArray[np.float64]] = []

    mean = np.zeros(4, dtype=np.float64)
    covariance = np.zeros((4, 4), dtype=np.float64)
    count = 0

    for batch, indices in _verified_batches(source, positions, shape, size_um=size_um, version=version):
        if selected is not None:
            selected.add(batch, indices)
        grid, pixels = _grid(batch), _pixels(batch)
        if microscope is None:
            sample = np.isin(grid[:, 1], sample_rows) & np.isin(grid[:, 0], sample_cols)
            sample_source.append(grid[sample])
            sample_target.append(pixels[sample])
        else:
            _check_registration(
                microscope,
                grid,
                pixels,
                positions=positions,
                registration=registration,
                description="declared microscope",
            )

        # Fit image pixels to manufactured bin centres in micrometres.
        values = np.column_stack((pixels, size_um * (grid + 0.5)))
        batch_count = len(values)
        batch_mean = values.mean(axis=0)
        centered = values - batch_mean
        delta = batch_mean - mean
        total = count + batch_count
        # Merge centered moments to avoid subtracting large, nearly equal raw sums.
        covariance += centered.T @ centered + np.outer(delta, delta) * (count * batch_count / total)
        mean += delta * (batch_count / total)
        count = total

    homography = microscope
    if homography is None:
        homography = fit_homography(np.concatenate(sample_source), np.concatenate(sample_target), context=registration)
        homography.flags.writeable = False

    path = registration_path if microscope is not None and registration_path is not None else positions
    _check_domain(homography, shape, path, registration)
    linear = np.linalg.solve(covariance[:2, :2], covariance[:2, 2:]).T
    if not np.isfinite(linear).all() or np.linalg.matrix_rank(linear) < linear.shape[0]:
        raise ReaderFormatError(
            context=registration,
            path=positions,
            found="singular affine fit",
            expected="a finite full-rank registration",
        )
    origin = mean[2:] - linear @ mean[:2]
    rigid, affine = _orient_frame(linear, origin)

    maximum = 0.0
    squared_sum = 0.0

    for batch in source.iter_batches(batch_size=POSITION_BATCH_SIZE, columns=_COORDINATE_COLUMNS):
        grid, pixels = _grid(batch), _pixels(batch)
        if microscope is None:
            _check_registration(
                homography, grid, pixels, positions=positions, registration=registration, description="fitted"
            )

        residual = pixels @ linear.T + origin - size_um * (grid + 0.5)
        squared = np.einsum("ij,ij->i", residual, residual)
        maximum = max(maximum, float(np.sqrt(np.max(squared, initial=0.0))))
        squared_sum += float(squared.sum())

    if not np.isfinite(squared_sum):
        raise ReaderFormatError(
            context=registration, path=positions, found="nonfinite residual", expected="finite affine residuals"
        )
    for matrix in (rigid, affine):
        matrix.flags.writeable = False
    return SlideFrame(
        _native_map(homography, size_um // 2, registration), rigid, affine, maximum, float(np.sqrt(squared_sum / count))
    )


def _native_map(coarse: NDArray[np.float64], factor: int, context: ReaderErrorContext) -> NDArray[np.float64]:
    """Recover the native homography from the producer's fixed coarse-bin offset.

    For C(u) = H(k u) + d, the offset d cancels in
    (C((k-1)/k, (k-1)/k) - C(0, 0)) / 2. Undo it before predicting
    positions at other resolutions. No native edge count is needed.
    """
    if factor == 1:
        return coarse
    t = (factor - 1) / factor
    corners = apply_projective(coarse, np.array([[0, 0], [t, t]]), context=context)

    translation = np.eye(3)
    translation[:2, 2] = (corners[0] - corners[1]) / 2

    native = translation @ coarse @ np.diag([1 / factor, 1 / factor, 1])
    native.flags.writeable = False
    return native


def _orient_frame(
    linear: NDArray[np.float64], origin: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Orient the physical grid like the image, retaining any reflection and all slide distances.

    The fit maps image pixels to manufactured grid micrometres. Return
    the rigid grid-to-global map and the corresponding image-to-global
    affine. Both place the fitted image origin at zero.
    """
    left, _, right = np.linalg.svd(linear)
    # Keep reflections: changing the determinant would mirror the tissue relative to its image.
    orthogonal = left @ right

    rigid = np.eye(3)
    rigid[:2, :2] = orthogonal.T
    rigid[:2, 2] = -orthogonal.T @ origin

    affine = np.eye(3)
    affine[:2, :2] = orthogonal.T @ linear
    return rigid, affine
