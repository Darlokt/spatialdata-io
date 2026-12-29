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
- `STOmics geftools, GEF versions written from GEM
  <https://github.com/STOmics/geftools/blob/main/main_bgef.cpp#L387-L393>`_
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

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, warn_user
from spatialdata_io.readers.stereoseq import _schemas

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.stereoseq._layout import CellRole

_LATEST_GEF_VERSION = 4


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
    population: CellRole
    grid: Grid
    version: str | None
    features: _schemas.FeatureSchema
    borders: bool


@contextmanager
def open_gef(source: ArtifactFile | SquareSource | CellSource) -> Generator[tuple[h5py.File, str | None]]:
    """Keep a GEF open for one inspection or read, attaching its version to format errors."""
    inspected = isinstance(source, (SquareSource, CellSource))
    path = source.file if inspected else source
    version = source.version if inspected else None
    try:
        with h5py.File(path, "r") as handle:
            if not inspected and (declared := _schemas.format_version(handle.attrs)) is not None:
                version = f"gef-{declared}"
                if declared > _LATEST_GEF_VERSION:
                    warn_user(f"{path.name} declares unfamiliar GEF version {declared}. Checking the selected fields.")
            yield handle, version
    except Exception as error:
        add_source_note(error, SourceIdentity("stereoseq", "GEF", version), path)
        raise


def _identity(handle: h5py.File, *, dataset_id: str | None, cell: bool, qualified: bool = False) -> None:
    """Cross-check the logical filename against independently declared attributes."""
    _schemas.validate_transcriptomics(handle.attrs)
    serial = _schemas.sample_id(handle)
    if (qualified or serial is not None) and dataset_id != serial:
        message = f"chip serial. Expected GEF serial matching {dataset_id!r}. Found {serial!r}."
        raise ReaderFormatError(message)
    if "bin_type" in handle.attrs:
        kind = _schemas.text_attribute(handle.attrs, "bin_type")
        expected = "CellBin" if cell else "Bin"
        if kind != expected:
            message = f"bin_type. Expected {expected}. Found {kind}."
            raise ReaderFormatError(message)


def _pitch(node: h5py.File | h5py.Dataset) -> int:
    """Read the positive grid pitch in nanometres from the GEF resolution attribute."""
    return _schemas.integer_attribute(node.attrs, "resolution", node.name, positive=True)


def _grid(node: h5py.File | h5py.Dataset, prefix: str) -> Grid:
    """Pair square minima or cell offsets with the pitch of the same source."""
    x = _schemas.integer_attribute(node.attrs, prefix + "X", node.name)
    y = _schemas.integer_attribute(node.attrs, prefix + "Y", node.name)
    return Grid((x, y), _pitch(node))


def _bin_groups(handle: h5py.File, bins: tuple[int, ...] | Literal["all"]) -> Iterator[tuple[int, str, h5py.Group]]:
    """Resolve numeric names and forbid two selected resolutions sharing a group."""
    root = _schemas.require_group(handle, "geneExp")
    available = _schemas.square_bin_names(root)
    selected = tuple(sorted(available)) if bins == "all" else bins
    if not selected or any(size not in available for size in selected):
        message = f"geneExp. Expected selected stored bins {selected}. Found available bins {sorted(available)}."
        raise ReaderFormatError(message)
    seen: set[h5py.Group] = set()
    for size in selected:
        name = available[size]
        group = _schemas.require_group(root, name)
        if group in seen:
            message = f"geneExp. Expected distinct selected bin groups. Found aliased group {name}."
            raise ReaderFormatError(message)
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
        _identity(handle, dataset_id=dataset_id, cell=False, qualified=qualified)
        for size, name, group in _bin_groups(handle, bins):
            expression = _schemas.require_dataset(group, "expression")
            _schemas.expression_schema(expression, kind="square")
            _schemas.optional_counts(group, "exon", len(expression))
            features = _schemas.feature_schema(_schemas.require_dataset(group, "gene"), kind="square")

            current = _grid(expression, "min")
            if grid is not None and current != grid:
                message = f"{group.name}. Expected {grid!s}. Found inconsistent grid {current}."
                raise ReaderFormatError(message)
            grid = current
            selected.append(StoredBin(size, name, features))

    if grid is None:
        message = "Expected a validated square bin"
        raise RuntimeError(message)
    return SquareSource(path, grid, version, tuple(selected))


def inspect_cells(
    path: ArtifactFile,
    population: CellRole,
    *,
    dataset_id: str | None = None,
    borders: bool = False,
) -> CellSource:
    """Check selected cell datasets, skipping contour storage in centroid mode."""
    with open_gef(path) as (handle, version):
        _identity(handle, dataset_id=dataset_id, cell=True)
        group = _schemas.require_group(handle, "cellBin")
        cells = _schemas.require_dataset(group, "cell")
        _schemas.cell_schema(cells)
        genes = _schemas.require_dataset(group, "gene")
        features = _schemas.feature_schema(genes, kind="cell")
        expression = _schemas.require_dataset(group, "cellExp")
        _schemas.expression_schema(expression, kind="cell")

        _schemas.optional_counts(group, "cellExpExon", len(expression))
        _schemas.optional_counts(group, "cellExon", len(cells))
        _schemas.optional_counts(group, "geneExon", len(genes))
        _schemas.cell_type_names(group)

        if borders:
            _schemas.border_schema(group, len(cells))
        return CellSource(path, population, _grid(handle, "offset"), version, features, borders)


def image_pitch(path: ArtifactFile, *, dataset_id: str, cell: bool) -> int:
    """Read only the pitch declarations of one local, associated GEF.

    All bins in a square companion must agree on nanometres per grid
    site. A cell companion declares this once on the file root. Neither
    read requires a decoded matrix or any cell contours.
    """
    with open_gef(path) as (handle, _):
        _identity(handle, dataset_id=dataset_id, cell=cell)
        if cell:
            _schemas.require_group(handle, "cellBin")
            return _pitch(handle)

        pitches = {_pitch(_schemas.require_dataset(group, "expression")) for _, _, group in _bin_groups(handle, "all")}
        if len(pitches) != 1:
            message = f"image calibration. Expected one common grid pitch. Found conflicting pitches {sorted(pitches)}."
            raise ReaderFormatError(message)
        return pitches.pop()


def reconcile_counts(sources: tuple[SquareSource | CellSource, ...]) -> tuple[int | None, str | None]:
    """Require one grid and report a version only when every selected GEF declares it."""
    if not sources:
        return None, None
    first = sources[0]
    for other in sources[1:]:
        if first.grid != other.grid:
            message = f"Expected {first.grid} from {first.file}. Found inconsistent origin or pitch {other.grid}."
            failure = ReaderFormatError(message)
            add_source_note(failure, SourceIdentity("stereoseq", "coordinate frame", other.version), other.file)
            raise failure

    versions = {source.version for source in sources}
    if len(versions - {None}) > 1:
        details = ", ".join(f"{source.file.name}: {source.version or 'no version'}" for source in sources)
        warn_user(
            f"stereoseq: the read GEFs have different schema versions ({details}); no format version is recorded."
        )
    return first.grid.resolution, versions.pop() if len(versions) == 1 else None
