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
a selected raster directory fails. Only an implicit raster selection permits an empty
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

import pyarrow.csv as pacsv

from spatialdata_io.readers._utils.csv.header import csv_header
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, reading
from spatialdata_io.readers._utils.paths.artifacts import (
    ArtifactDirectory,
    ArtifactFile,
    DatasetRoot,
)
from spatialdata_io.readers._utils.paths.discovery import list_directory
from spatialdata_io.readers.cosmx._schemas import (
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
COUNTS = SourceIdentity("cosmx", "count matrix")
METADATA = SourceIdentity("cosmx", "cell metadata")
POSITIONS = SourceIdentity("cosmx", "FOV positions")
TRANSCRIPTS = SourceIdentity("cosmx", "transcripts")
IMAGES = SourceIdentity("cosmx", "composite images")
LABELS = SourceIdentity("cosmx", "cell labels")
_ROOT = SourceIdentity("cosmx", "dataset root")

_SUFFIXES = {COUNTS: "exprMat", METADATA: "metadata", POSITIONS: "fov_positions", TRANSCRIPTS: "tx"}
_FLAT_NAME = re.compile(rf"(?P<prefix>.+)_(?P<product>{'|'.join(_SUFFIXES.values())})_file\.csv(?:\.gz)?", re.DOTALL)
_FOV_FILE = re.compile(r".*_F(?P<fov>[0-9]+)\.(?P<suffix>[A-Za-z]+)")
type RasterEncoding = Literal["jpeg", "png", "tiff"]
RASTER_DIRECTORIES: dict[Element, str] = {"composite_images": "CellComposite", "cell_labels": "CellLabels"}
_LABEL_ENCODINGS: dict[str, RasterEncoding] = {"tif": "tiff", "tiff": "tiff"}
_IMAGE_ENCODINGS: dict[str, RasterEncoding] = {**_LABEL_ENCODINGS, "jpg": "jpeg", "jpeg": "jpeg", "png": "png"}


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

    def read_coordinates(self, *, null_values: list[str]) -> pa.Table:
        """Read the selected cell or FOV fields, preserving printed coordinate precision."""
        with open_csv_stream(self.path, compressed=self.compressed) as stream:
            return pacsv.read_csv(
                stream,
                parse_options=pacsv.ParseOptions(newlines_in_values=True),
                convert_options=pacsv.ConvertOptions(
                    column_types=self.types,
                    include_columns=self.types.names,
                    null_values=null_values,
                    strings_can_be_null=False,
                ),
            )


@dataclass(frozen=True, slots=True)
class CountFile(CsvFile):
    """Keep the matrix target vocabulary even when projecting only the cell keys."""

    features: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TableSource(CountFile):
    """Read the entire matrix, optionally sharing its axes with points."""

    transcripts: ProjectedCsv | None


@dataclass(frozen=True, slots=True)
class PointsSource(CountFile):
    """Project only the matrix keys and use its header as the vocabulary."""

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

    @property
    def masks(self) -> tuple[FovFile, ...]:
        """Return the selected masks in numeric FOV order."""
        return self.labels.files if self.labels is not None else ()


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
    with reading(TRANSCRIPTS, source.path):
        names = source.header()
        return ProjectedCsv(source.path, source.compressed, names, transcript_types(names))


def inspect_metadata(source: CsvFile, *, table: bool, points: bool) -> ProjectedCsv:
    """Select only the cell fields needed by this combination of products."""
    with reading(METADATA, source.path):
        names = source.header()
        types = metadata_types(names, table=table, points=points)
    return ProjectedCsv(source.path, source.compressed, names, types)


def inspect_positions(source: CsvFile) -> ProjectedCsv | None:
    """Stage-only files provide no pixel evidence and need no row scan."""
    with reading(POSITIONS, source.path):
        names = source.header()
        types = fov_position_types(names)
    if types is None:
        return None
    return ProjectedCsv(source.path, source.compressed, names, types)


def _fov_files(root: DatasetRoot, directory: ArtifactDirectory, *, labels: bool, required: bool) -> tuple[FovFile, ...]:
    """Resolve each numeric FOV once, using the logical name even for staged links."""
    if labels:
        context, product, encodings = LABELS, "cell_labels", _LABEL_ENCODINGS
    else:
        context, product, encodings = IMAGES, "composite_image", _IMAGE_ENCODINGS
    with reading(context, directory):
        entries = list_directory(directory)

    files: dict[int, FovFile] = {}
    for entry in entries:
        if entry.name.startswith("."):
            continue
        with reading(context, entry):
            match = _FOV_FILE.fullmatch(entry.name)
            if match is None or (encoding := encodings.get(match["suffix"].lower())) is None:
                message = f"Expected <prefix>_F<positive FOV>.<{'|'.join(encodings)}>. Found file {entry.name!r}."
                raise ReaderFormatError(message)
            fov = int(match["fov"])
            if not 1 <= fov <= 2**64 - 1:
                message = f"Expected a positive FOV within uint64. Found FOV {fov}."
                raise ReaderFormatError(message)
            if fov in files:
                message = f"Expected one raster per FOV. Found two files for FOV {fov}."
                raise ReaderFormatError(message)
            files[fov] = FovFile(fov, root.file(entry), encoding, f"fov_{fov}_{product}")

    if not files and required:
        with reading(context, directory):
            message = f"Expected a nonempty {directory.name} directory. Found no {context.artifact} rasters."
            raise ReaderFormatError(message)
    return tuple(files[fov] for fov in sorted(files))


def _rasters(
    root: DatasetRoot, prefixes: set[str], names: set[str], elements: frozenset[Element] | None
) -> tuple[tuple[FovFile, ...], CellLabels | None]:
    """Explicit selections require directories. Implicit selections use the root inventory."""
    present = {product for product, directory in RASTER_DIRECTORIES.items() if directory in names}
    selected = present if elements is None else elements
    if len(prefixes) > 1 and not present.isdisjoint(selected):
        with reading(_ROOT, root.path):
            message = (
                f"Expected one acquisition for FOV rasters or a selection without rasters. "
                f"Found ambiguous raster ownership among exports {sorted(prefixes)[:5]!r}."
            )
            raise ReaderFormatError(message)

    composites: tuple[FovFile, ...] = ()
    masks = None
    if "composite_images" in selected:
        with reading(IMAGES):
            directory = root.directory(RASTER_DIRECTORIES["composite_images"])
        composites = _fov_files(root, directory, labels=False, required=elements is not None)
    if "cell_labels" in selected:
        with reading(LABELS):
            directory = root.directory(RASTER_DIRECTORIES["cell_labels"])
        masks = CellLabels(directory, _fov_files(root, directory, labels=True, required=True))
    return composites, masks


def _inventory(names: set[str], prefix: str | None) -> tuple[set[str], str, dict[str, list[str]]]:
    """Keep every prefix for raster ownership, but select CSVs only within the chosen export."""
    exports: dict[str, dict[str, list[str]]] = {}
    for name in names:
        if match := _FLAT_NAME.fullmatch(name):
            files = exports.setdefault(match["prefix"], {})
            files.setdefault(match["product"], []).append(name)

    if prefix is None:
        candidates = [key for key, files in exports.items() if _SUFFIXES[METADATA] in files]
        if len(candidates) != 1:
            message = (
                f"Expected one <prefix>_metadata_file.csv[.gz] or an explicit file_prefix. "
                f"Found metadata prefixes {sorted(candidates)[:5]!r}."
            )
            raise ReaderFormatError(message)
        prefix = candidates[0]
    return set(exports), prefix, exports.get(prefix, {})


def discover_layout(
    path: str | Path,
    *,
    file_prefix: str | None,
    elements: frozenset[Element] | Literal["all"] | None,
    path_policy: PathPolicy = "strict",
) -> CosmxLayout:
    """Select CSVs within one prefix and check raster ownership across all prefixes."""
    with reading(_ROOT):
        root = DatasetRoot.open(path, path_policy=path_policy)
        names = {entry.name for entry in list_directory(root.path)}

    with reading(METADATA, root.path):
        prefixes, prefix, files = _inventory(names, file_prefix)

    def csv(role: SourceIdentity) -> CsvFile:
        """Resolve only selected artifacts and preserve the logical compression."""
        suffix = _SUFFIXES[role]
        with reading(role, root.path):
            matches = files.get(suffix, [])
            if len(matches) > 1:
                message = f"Expected one plain or compressed file. Found files {sorted(matches)!r}."
                raise ReaderFormatError(message)
            name = matches[0] if matches else f"{prefix}_{suffix}_file.csv"
            return CsvFile(root.file(name), name.endswith(".gz"))

    cells = csv(METADATA)
    images, labels = _rasters(root, prefixes, names, None if elements == "all" else elements)
    if elements == "all":
        points = _SUFFIXES[TRANSCRIPTS] in files
        table = _SUFFIXES[COUNTS] in files
        if not (points or table or images or labels):
            with reading(METADATA, root.path):
                message = "Expected counts, transcripts or rasters. Found no available elements."
                raise ReaderFormatError(message)
    else:
        points = elements is None or "transcripts" in elements
        table = elements is None or "table" in elements

    metadata = inspect_metadata(cells, table=table, points=points)
    positions = None
    if (points or images or labels) and _SUFFIXES[POSITIONS] in files:
        positions = inspect_positions(csv(POSITIONS))

    source: TableSource | PointsSource | None = None
    if points or table:
        matrix = csv(COUNTS)
        with reading(COUNTS, matrix.path):
            features = count_features(matrix.header())
        tx = inspect_transcripts(csv(TRANSCRIPTS)) if points else None
        if tx is not None and not table:
            source = PointsSource(matrix.path, matrix.compressed, features, tx)
        else:
            source = TableSource(matrix.path, matrix.compressed, features, tx)

    return CosmxLayout(root, prefix, metadata, positions, source, images, labels)
