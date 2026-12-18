"""Discover one CosMx flat-file export and its numerically ordered FOV rasters.

Supported exports (the 2021 flat-file release and AtoMx flat-file exports; no
version label is read)::

    export/
    ├── <prefix>_exprMat_file.csv           # count matrix
    ├── <prefix>_metadata_file.csv          # cell metadata
    ├── <prefix>_fov_positions_file.csv     # optional FOV positions
    ├── <prefix>_tx_file.csv                # transcripts, required when requested
    ├── CellComposite/<any>_F<fov>.jpg      # optional; .jpeg, .png, .tif or .tiff
    └── CellLabels/<any>_F<fov>.tif         # optional; .tiff

Each selected CSV must have exactly one spelling, ``.csv`` or ``.csv.gz``.
The file prefix is the caller's ``file_prefix`` or, by default,
the prefix of the only ``*_metadata_file.csv[.gz]`` in the directory; it may
contain any character except path separators and NUL, including spaces. The
reader uses fixed product names independent of this prefix.
FOV rasters belong to a single acquisition. Selecting a CSV prefix cannot
identify the owner of the raster directories when several exports share a root.

FOV numbers come from the ``_F<number>`` raster suffix (positive uint64, with
leading zeros permitted, so ``F002`` and ``F2`` are the same FOV) and are
returned in numeric order. Dot files are ignored; any other unexpected file in
a selected raster directory fails. Only a default read permits an empty
``CellComposite`` directory. Selected ``CellLabels`` directories always need a mask.
Polygon, overlay, compartment and morphology files are ignored.

References
----------
CosMx Human Brain Release README, flat files and coordinate frames.
https://www.brukerspatialbiology.com/wp-content/uploads/2023/09/SMI-ReadMe-BETA_humanBrainRelease.html
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._utils.csv.header import csv_header
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.paths.artifacts import (
    ArtifactDirectory,
    ArtifactFile,
    DatasetRoot,
)
from spatialdata_io.readers._utils.paths.discovery import list_directory
from spatialdata_io.readers.cosmx._schemas import (
    COUNTS,
    LABELS,
    METADATA,
    POSITIONS,
    TRANSCRIPTS,
    count_features,
    fov_position_types,
    metadata_types,
    transcript_types,
)

if TYPE_CHECKING:
    from pathlib import Path

    import pyarrow as pa

    from spatialdata_io.readers._utils.paths.artifacts import PathPolicy

Element = Literal["table", "transcripts", "composite_images", "cell_labels"]
IMAGES = "composite images"
type CsvRole = Literal["count matrix", "cell metadata", "FOV positions", "transcripts"]
_SUFFIXES: dict[CsvRole, str] = {
    COUNTS: "exprMat_file",
    METADATA: "metadata_file",
    POSITIONS: "fov_positions_file",
    TRANSCRIPTS: "tx_file",
}
_FLAT_NAME = re.compile(rf"(?P<prefix>.+)_(?P<product>{'|'.join(_SUFFIXES.values())})\.csv(?:\.gz)?", re.DOTALL)
_FOV_FILE = re.compile(r".*_F(?P<fov>[0-9]+)\.(?P<suffix>[A-Za-z]+)")
type RasterEncoding = Literal["jpeg", "png", "tiff"]

_IMAGE_ENCODINGS: dict[str, RasterEncoding] = {
    "jpg": "jpeg",
    "jpeg": "jpeg",
    "png": "png",
    "tif": "tiff",
    "tiff": "tiff",
}
_IMAGE_SUFFIXES = frozenset(_IMAGE_ENCODINGS)
_LABEL_SUFFIXES = frozenset({"tif", "tiff"})
_METADATA_CONTEXT = SourceIdentity("cosmx", METADATA)
_ROOT_CONTEXT = SourceIdentity("cosmx", "dataset root")


@dataclass(frozen=True, slots=True)
class CsvFile:
    """A validated path and the storage selected by its discovered name."""

    path: ArtifactFile
    compressed: bool

    def header(self) -> tuple[str, ...]:
        """Read a header using the logical encoding even for resolved symlinks."""
        return csv_header(self.path, compressed=self.compressed)


@dataclass(frozen=True, slots=True)
class FovFile:
    """Pair one positive FOV number with its validated raster file."""

    fov: int
    path: ArtifactFile
    encoding: RasterEncoding
    key: str


@dataclass(frozen=True, slots=True)
class CellLabels:
    """A present ``CellLabels`` directory and its nonempty, FOV-ordered rasters."""

    directory: ArtifactDirectory
    files: tuple[FovFile, ...]


@dataclass(frozen=True, slots=True)
class ProjectedCsv(CsvFile):
    """Bind source field order to the validated projection before reading rows."""

    names: tuple[str, ...]
    types: pa.Schema


@dataclass(frozen=True, slots=True)
class TableSource:
    """Read the entire matrix, optionally sharing its axes with points."""

    counts: CsvFile
    features: tuple[str, ...]
    transcripts: ProjectedCsv | None


@dataclass(frozen=True, slots=True)
class PointsSource:
    """Project only the matrix keys and use its header as the vocabulary."""

    counts: CsvFile
    features: tuple[str, ...]
    transcripts: ProjectedCsv


@dataclass(frozen=True, slots=True)
class CosmxLayout:
    """Validated sources of one acquisition, with no open payloads."""

    root: DatasetRoot
    file_prefix: str
    metadata: ProjectedCsv
    fov_positions: ProjectedCsv | None
    source: TableSource | PointsSource | None
    images: tuple[FovFile, ...]
    labels: CellLabels | None


def validate_file_prefix(file_prefix: object) -> None:
    """Reject a caller prefix that cannot name files directly inside the export, before any I/O."""
    if file_prefix is None:
        return
    if not isinstance(file_prefix, str):
        message = f"file_prefix must be a string or None; found {type(file_prefix).__name__}."
        raise TypeError(message)
    if not file_prefix or any(character in file_prefix for character in "/\\\x00"):
        message = f"file_prefix must be nonempty and cannot contain path separators or NUL; found {file_prefix!r}."
        raise ValueError(message)


def inspect_transcripts(source: CsvFile) -> ProjectedCsv:
    """Validate the event header without constructing a task graph."""
    with reading(SourceIdentity("cosmx", TRANSCRIPTS), source.path):
        names = source.header()
        return ProjectedCsv(source.path, source.compressed, names, transcript_types(names))


def inspect_metadata(source: CsvFile, *, table: bool, points: bool) -> ProjectedCsv:
    """Select only the cell fields needed by this combination of products."""
    with reading(SourceIdentity("cosmx", METADATA), source.path):
        names = source.header()
        types = metadata_types(names, table=table, points=points)
    return ProjectedCsv(source.path, source.compressed, names, types)


def inspect_positions(source: CsvFile) -> ProjectedCsv | None:
    """Stage-only files provide no pixel evidence and need no row scan."""
    with reading(SourceIdentity("cosmx", POSITIONS), source.path):
        names = source.header()
        types = fov_position_types(names)
    if types is None:
        return None
    return ProjectedCsv(source.path, source.compressed, names, types)


def _fov_files(
    root: DatasetRoot, name: str, artifact: str, suffixes: frozenset[str], *, required: bool
) -> tuple[ArtifactDirectory, tuple[FovFile, ...]] | None:
    """Index each available FOV once in numeric order, allowing an absent optional directory.

    Leading zeros have no effect on identity. An empty directory is valid
    only for optional composites. Even a default read requires masks in a
    present label directory.
    """
    context = SourceIdentity("cosmx", artifact)
    with reading(context):
        directory = root.directory(name) if required else root.optional_directory(name)
        if directory is None:
            return None
        entries = list_directory(directory)

    files: dict[int, FovFile] = {}
    for entry in entries:
        if entry.name.startswith("."):
            continue
        match = _FOV_FILE.fullmatch(entry.name)
        if match is None or match["suffix"].lower() not in suffixes:
            message = f"Expected <prefix>_F<positive FOV>.<{'|'.join(sorted(suffixes))}>. Found file {entry.name!r}."
            failure = ReaderFormatError(message)
            add_source_note(failure, context, entry)
            raise failure

        fov = int(match["fov"])
        if not 1 <= fov <= 2**64 - 1:
            message = f"Expected a positive FOV within uint64 (1 through 18446744073709551615). Found FOV {fov}."
            failure = ReaderFormatError(message)
            add_source_note(failure, context, entry)
            raise failure
        if fov in files:
            message = f"Expected one raster per FOV. Found two files for FOV {fov}."
            failure = ReaderFormatError(message)
            add_source_note(failure, context, entry)
            raise failure

        with reading(context):
            path = root.file(entry)
        product = "cell_labels" if artifact == LABELS else "composite_image"
        files[fov] = FovFile(fov, path, _IMAGE_ENCODINGS[match["suffix"].lower()], f"fov_{fov}_{product}")

    if not files and (required or artifact == LABELS):
        message = f"Expected a nonempty {name} directory. Found no {artifact} rasters."
        failure = ReaderFormatError(message)
        add_source_note(failure, context, directory)
        raise failure
    return directory, tuple(files[fov] for fov in sorted(files))


def _prefix(root: DatasetRoot, file_prefix: str | None, files: dict[tuple[str, str], list[str]]) -> str:
    """Infer a unique acquisition from the metadata candidates when needed."""
    if file_prefix is None:
        candidates = [prefix for prefix, suffix in files if suffix == _SUFFIXES[METADATA]]
        if len(candidates) != 1:
            message = (
                f"Expected one <prefix>_metadata_file.csv[.gz] or an explicit file_prefix. "
                f"Found metadata prefixes {candidates!r}."
            )
            failure = ReaderFormatError(message)
            add_source_note(failure, _METADATA_CONTEXT, root.path)
            raise failure
        file_prefix = candidates[0]
    return file_prefix


def discover_layout(
    path: str | Path,
    *,
    file_prefix: str | None,
    elements: frozenset[Element] | Literal["all"] | None,
    path_policy: PathPolicy = "strict",
) -> CosmxLayout:
    """Match the CSV prefix and bind the columns and rasters needed for this selection.

    An explicit prefix can select one set of CSVs, but the raster
    directories belong to the entire export. Reject ambiguous ownership
    before inspecting headers. Resolve the optional positions file only
    when a selected element needs a local-to-global transform.
    """
    with reading(_ROOT_CONTEXT):
        root = DatasetRoot.open(path, path_policy=path_policy)
        names = [entry.name for entry in list_directory(root.path)]
    files: dict[tuple[str, str], list[str]] = {}
    for name in names:
        if match := _FLAT_NAME.fullmatch(name):
            files.setdefault((match["prefix"], match["product"]), []).append(name)

    prefix = _prefix(root, file_prefix, files)

    def csv(artifact: CsvRole) -> CsvFile:
        """Resolve the selected role using its logical filename for gzip detection."""
        context = SourceIdentity("cosmx", artifact)
        suffix = _SUFFIXES[artifact]
        matches = files.get((prefix, suffix), [])
        if len(matches) > 1:
            message = f"Expected one plain or compressed file. Found files {matches!r}."
            failure = ReaderFormatError(message)
            add_source_note(failure, context, root.path)
            raise failure
        name = matches[0] if matches else f"{prefix}_{suffix}.csv"
        with reading(context):
            return CsvFile(root.file(name), name.endswith(".gz"))

    cells = csv(METADATA)
    images, labels = _rasters(root, {key[0] for key in files}, names, None if elements == "all" else elements)
    if elements == "all":
        points = (prefix, _SUFFIXES[TRANSCRIPTS]) in files
        table = (prefix, _SUFFIXES[COUNTS]) in files
        if not (points or table or images or labels):
            message = "Expected counts, transcripts or rasters. Found no available elements."
            failure = ReaderFormatError(message)
            add_source_note(failure, _METADATA_CONTEXT, root.path)
            raise failure
    else:
        points = elements is None or "transcripts" in elements
        table = elements is None or "table" in elements

    metadata = inspect_metadata(cells, table=table, points=points)
    positions = None
    if (points or images or labels) and (prefix, _SUFFIXES[POSITIONS]) in files:
        positions = inspect_positions(csv(POSITIONS))

    source: TableSource | PointsSource | None = None
    if points or table:
        counts = csv(COUNTS)
        with reading(SourceIdentity("cosmx", COUNTS), counts.path):
            features = count_features(counts.header())
        tx = inspect_transcripts(csv(TRANSCRIPTS)) if points else None
        if tx is not None and not table:
            source = PointsSource(counts, features, tx)
        else:
            source = TableSource(counts, features, tx)

    return CosmxLayout(root, prefix, metadata, positions, source, images, labels)


def _rasters(
    root: DatasetRoot, prefixes: set[str], names: list[str], elements: frozenset[Element] | None
) -> tuple[tuple[FovFile, ...], CellLabels | None]:
    """Resolve unscoped raster directories only for unambiguous acquisitions."""
    images = elements is None or "composite_images" in elements
    labels = elements is None or "cell_labels" in elements
    if len(prefixes) > 1 and ((images and "CellComposite" in names) or (labels and "CellLabels" in names)):
        message = (
            f"Expected one acquisition for FOV rasters or a selection without rasters. "
            f"Found ambiguous raster ownership among exports {sorted(prefixes)!r}."
        )
        failure = ReaderFormatError(message)
        add_source_note(failure, _ROOT_CONTEXT, root.path)
        raise failure
    composites = (
        _fov_files(root, "CellComposite", IMAGES, _IMAGE_SUFFIXES, required=elements is not None) if images else None
    )
    masks = _fov_files(root, "CellLabels", LABELS, _LABEL_SUFFIXES, required=elements is not None) if labels else None
    return (() if composites is None else composites[1]), (None if masks is None else CellLabels(*masks))
