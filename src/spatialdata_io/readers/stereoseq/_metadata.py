"""Inspect selected GEF declarations before allocating count buffers.

The pitch is stored in nanometres per DNA nanoball. Square bins declare it
on each expression dataset alongside minX and minY. Cell files declare it
at the root alongside offsetX and offsetY. Selected count sources must agree
on both the grid origin and pitch. Calibration-only companions contribute
pitch without requiring any count payload or assigning a format version.

Each GEF has its own optional schema version. The version informs diagnostics
and provenance while the physical compound fields determine how to read it.

References
----------
- `SAW 8.2 count outputs
  <https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/analysis/outputs/count-outputs>`_
- `STOmics gene expression format
  <https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/advanced/expression-matrix-format>`_
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import h5py

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError, add_reader_context, warn_user
from spatialdata_io.readers.stereoseq import _schemas

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


@dataclass(frozen=True, slots=True)
class Grid:
    """One local DNB frame with its physical pitch in nanometres."""

    origin: tuple[int, int]
    resolution: int


@dataclass(frozen=True, slots=True)
class StoredBin:
    """Retain the actual HDF5 group spelling alongside its numeric resolution."""

    size: int
    group: str
    features: _schemas.FeatureSchema


@dataclass(frozen=True, slots=True)
class SquareSource:
    """One count file with all requested bins in ascending order."""

    file: ArtifactFile
    grid: Grid
    version: str | None
    bins: tuple[StoredBin, ...]


@dataclass(frozen=True, slots=True)
class CellSource:
    """An original or expanded population with its validated storage profile."""

    file: ArtifactFile
    population: Literal["cells", "adjusted_cells"]
    grid: Grid
    version: str | None
    features: _schemas.FeatureSchema
    columns: tuple[str, ...]
    borders: bool


@contextmanager
def open_gef(source: ArtifactFile | SquareSource | CellSource) -> Generator[tuple[h5py.File, str | None]]:
    """Keep a GEF open for one inspection or read, attaching its version to format errors."""
    inspected = isinstance(source, (SquareSource, CellSource))
    path = source.file if inspected else source
    version = source.version if inspected else None
    try:
        with h5py.File(path, "r") as handle:
            if not inspected:
                version = _schemas.format_version(handle.attrs, path)
            yield handle, version
    except OSError as error:
        add_reader_context(error, context=ReaderErrorContext("stereoseq", "GEF", version), path=path)
        raise
    except ReaderFormatError as error:
        if version is None or error.context.detected_version is not None:
            raise
        raise ReaderFormatError(
            context=ReaderErrorContext("stereoseq", error.context.artifact, version),
            path=path,
            found=error.found,
            expected=error.expected,
        ) from error


def _identity(
    handle: h5py.File, path: ArtifactFile, *, dataset_id: str | None, cell: bool, qualified: bool = False
) -> None:
    """Cross-check the logical filename against independently declared attributes."""
    _schemas.validate_transcriptomics(handle.attrs, path)
    serial = _schemas.sample_id(handle, path)
    if (qualified or serial is not None) and dataset_id != serial:
        raise _schemas.schema_error(
            path, "chip serial", found=repr(serial), expected=f"GEF serial matching {dataset_id!r}"
        )
    if "bin_type" in handle.attrs:
        kind = _schemas.text_attribute(handle.attrs, "bin_type", path)
        expected = "CellBin" if cell else "Bin"
        if kind != expected:
            raise _schemas.schema_error(path, "bin_type", found=kind, expected=expected)


def _pitch(node: h5py.File | h5py.Dataset, path: ArtifactFile) -> int:
    """Read the positive grid pitch in nanometres from the GEF resolution attribute."""
    return _schemas.integer_attribute(node.attrs, "resolution", path, node.name, positive=True)


def _grid(node: h5py.File | h5py.Dataset, path: ArtifactFile, prefix: str) -> Grid:
    """Pair square minima or cell offsets with the pitch of the same source."""
    x = _schemas.integer_attribute(node.attrs, prefix + "X", path, node.name)
    y = _schemas.integer_attribute(node.attrs, prefix + "Y", path, node.name)
    return Grid((x, y), _pitch(node, path))


def _bin_groups(
    handle: h5py.File, path: ArtifactFile, bins: tuple[int, ...] | Literal["all"]
) -> Iterator[tuple[int, str, h5py.Group]]:
    """Resolve numeric names and forbid two selected resolutions sharing a group."""
    root = _schemas.require_group(handle, "geneExp", path)
    available = _schemas.square_bin_names(root, path)
    selected = tuple(sorted(available)) if bins == "all" else bins
    if not selected or any(size not in available for size in selected):
        raise _schemas.schema_error(
            path, "geneExp", found=f"available bins {sorted(available)}", expected=f"selected stored bins {selected}"
        )
    seen: set[h5py.Group] = set()
    for size in selected:
        name = available[size]
        group = _schemas.require_group(root, name, path)
        if group in seen:
            raise _schemas.schema_error(
                path, "geneExp", found=f"aliased group {name}", expected="distinct selected bin groups"
            )
        seen.add(group)
        yield size, name, group


def inspect_square(
    path: ArtifactFile,
    bins: tuple[int, ...] | Literal["all"],
    *,
    dataset_id: str | None = None,
    qualified: bool = False,
) -> SquareSource:
    """Validate all selected declarations without decoding expression records.

    A bin size changes the area represented by each site. All selected
    groups must still describe the same origin and nanometre pitch on
    the underlying bin-1 grid. Retain the actual HDF5 group spellings.
    """
    selected = []
    grid = None
    with open_gef(path) as (handle, version):
        _identity(handle, path, dataset_id=dataset_id, cell=False, qualified=qualified)
        for size, name, group in _bin_groups(handle, path, bins):
            expression = _schemas.require_dataset(group, "expression", path)
            _schemas.expression_schema(expression, path, kind="square")
            _schemas.optional_counts(group, "exon", len(expression), path)
            features = _schemas.feature_schema(_schemas.require_dataset(group, "gene", path), path, kind="square")

            current = _grid(expression, path, "min")
            if grid is not None and current != grid:
                raise _schemas.schema_error(path, group.name, found=f"inconsistent grid {current}", expected=str(grid))
            grid = current
            selected.append(StoredBin(size, name, features))

    if grid is None:
        message = "Expected a validated square bin"
        raise RuntimeError(message)
    return SquareSource(path, grid, version, tuple(selected))


def inspect_cells(
    path: ArtifactFile,
    population: Literal["cells", "adjusted_cells"],
    *,
    dataset_id: str | None = None,
    borders: bool = False,
) -> CellSource:
    """Check selected cell datasets, skipping contour storage in centroid mode."""
    with open_gef(path) as (handle, version):
        _identity(handle, path, dataset_id=dataset_id, cell=True)
        group = _schemas.require_group(handle, "cellBin", path)
        cells = _schemas.require_dataset(group, "cell", path)
        columns = _schemas.cell_schema(cells, path)
        genes = _schemas.require_dataset(group, "gene", path)
        features = _schemas.feature_schema(genes, path, kind="cell")
        expression = _schemas.require_dataset(group, "cellExp", path)
        _schemas.expression_schema(expression, path, kind="cell")

        _schemas.optional_counts(group, "cellExpExon", len(expression), path)
        _schemas.optional_counts(group, "cellExon", len(cells), path)
        _schemas.optional_counts(group, "geneExon", len(genes), path)
        _schemas.cell_type_names(group, path)

        if borders:
            _schemas.border_schema(group, len(cells), path)
        return CellSource(path, population, _grid(handle, path, "offset"), version, features, columns, borders)


def image_pitch(path: ArtifactFile, *, dataset_id: str, cell: bool) -> int:
    """Read only the pitch declarations of one local, associated GEF.

    All bins in a square companion must agree on nanometres per grid
    site. A cell companion declares this once on the file root. Neither
    read requires a decoded matrix or any cell contours.
    """
    with open_gef(path) as (handle, _):
        _identity(handle, path, dataset_id=dataset_id, cell=cell)
        if cell:
            _schemas.require_group(handle, "cellBin", path)
            return _pitch(handle, path)

        pitches = {
            _pitch(_schemas.require_dataset(group, "expression", path), path)
            for _, _, group in _bin_groups(handle, path, "all")
        }
        if len(pitches) != 1:
            raise _schemas.schema_error(
                path,
                "image calibration",
                found=f"conflicting pitches {sorted(pitches)}",
                expected="one common grid pitch",
            )
        return pitches.pop()


def reconcile_counts(sources: tuple[SquareSource | CellSource, ...]) -> tuple[int | None, str | None]:
    """Require one grid and report a version only when every selected GEF declares it."""
    if not sources:
        return None, None
    first = sources[0]
    for other in sources[1:]:
        if first.grid != other.grid:
            raise ReaderFormatError(
                context=ReaderErrorContext("stereoseq", "coordinate frame", other.version),
                path=other.file,
                found=f"inconsistent origin or pitch {other.grid}",
                expected=f"{first.grid} from {first.file}",
            )

    versions = {source.version for source in sources}
    if len(versions - {None}) > 1:
        details = ", ".join(f"{source.file.name}: {source.version or 'no version'}" for source in sources)
        warn_user(
            f"stereoseq: the read GEFs have different schema versions ({details}); no format version is recorded."
        )
    return first.grid.resolution, versions.pop() if len(versions) == 1 else None
