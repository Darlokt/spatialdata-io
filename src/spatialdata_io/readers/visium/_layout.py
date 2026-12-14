"""Discover one single-library Space Ranger output directory for classic Visium.

Resolve only dependencies of the selected products. A spot request uses the
logical matrix name to identify tissue-filtered counts and infer a sample
prefix, even for an explicit source or a symlink. An image-only request
never consults count files. The original alone needs no spatial directory.

Space Ranger 2.0 and later write::

    outs/
    ├── filtered_feature_bc_matrix.h5       # preferred count source
    ├── filtered_feature_bc_matrix/         # MEX alternative, each member may use gzip
    │   ├── matrix.mtx.gz
    │   ├── barcodes.tsv.gz
    │   └── features.tsv.gz
    ├── raw_feature_bc_matrix.h5            # only through counts_source
    └── spatial/
        ├── tissue_positions.csv            # headered
        ├── scalefactors_json.json
        ├── tissue_hires_image.png          # optional
        └── tissue_lowres_image.png         # optional

Space Ranger 1.x writes the same tree with a headerless
``spatial/tissue_positions_list.csv``. A ``tissue_positions_list.csv`` with a
header is also accepted. ``tissue_positions.csv`` takes precedence when both
exist. 10x sample downloads prefix the matrix with the dataset name and are
recognized when the standard names are absent::

    <prefix>_filtered_feature_bc_matrix.h5  # or <prefix>_filtered_feature_bc_matrix/
    spatial/                                # extracted <prefix>_spatial.tar.gz

The standard HDF5 matrix wins over the standard MEX directory, which wins over
one prefixed source. A prefixed HDF5 file beside a prefixed MEX directory is
ambiguous. A MEX directory must hold exactly one complete
``[<prefix>]matrix.mtx``/``barcodes.tsv``/``features.tsv`` triplet. Each member
can be plain or gzip-compressed. Both spellings of a member are ambiguous. A matching
uncompressed ``[<prefix>]genes.tsv`` declares a competing legacy feature
family and is rejected. Other files in ``spatial/`` (QC
images, CytAssist images, enrichment tables) are ignored. The full-resolution
tissue image is not part of the output and is read only from
``fullres_image_file``.

Relative caller overrides resolve under the dataset root. An explicit
``.h5`` or ``.hdf5`` selects HDF5 and any other count source selects MEX.
The position format follows the first logical CSV record, allowing quoted
newlines and literal barcodes that happen to spell a field name.

References
----------
- `10x Genomics, Space Ranger spatial outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
- `10x Genomics, Space Ranger feature-barcode matrices
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/space-ranger-feature-barcode-matrices>`_
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._utils.counts.mtx import MtxFiles, MtxMember
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError, add_reader_context
from spatialdata_io.readers._utils.names import sanitize_element_name
from spatialdata_io.readers._utils.paths.artifacts import (
    DatasetRoot,
    require_file,
)
from spatialdata_io.readers._utils.paths.discovery import list_directory, optional_unique_path
from spatialdata_io.readers.visium._metadata import read_count_metadata
from spatialdata_io.readers.visium._schemas import classify_position_row

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactDirectory, ArtifactFile, PathPolicy
    from spatialdata_io.readers.visium._images import ImageKind
    from spatialdata_io.readers.visium._metadata import CountMetadata
    from spatialdata_io.readers.visium._schemas import PositionFormat

FILTERED_H5 = "filtered_feature_bc_matrix.h5"
FILTERED_MTX = "filtered_feature_bc_matrix"
POSITIONS_V1 = "tissue_positions_list.csv"
POSITIONS_V2 = "tissue_positions.csv"
SCALE_FACTORS = "scalefactors_json.json"
HIRES_IMAGE = "tissue_hires_image.png"
LOWRES_IMAGE = "tissue_lowres_image.png"

_H5_SUFFIXES = frozenset({".h5", ".hdf5"})


Element = Literal["spots", "fullres_image", "hires_image", "lowres_image"]
type MatrixRole = Literal["filtered", "raw", "custom"]


@dataclass(frozen=True, slots=True)
class H5Counts:
    """One matrix with its already inspected identity."""

    path: ArtifactFile
    metadata: CountMetadata


@dataclass(frozen=True, slots=True)
class SpotSource:
    """A count population paired with its slide's position table."""

    counts: H5Counts | MtxFiles
    role: MatrixRole
    positions: ArtifactFile
    position_format: PositionFormat

    @property
    def metadata(self) -> CountMetadata | None:
        """Only HDF5 declares library and version attributes."""
        return self.counts.metadata if isinstance(self.counts, H5Counts) else None

    @property
    def version(self) -> str | None:
        """Identify the producer when the selected matrix declares it."""
        return self.metadata.spaceranger_version if self.metadata else None


@dataclass(frozen=True, slots=True)
class Original:
    """A validated file and its format from the caller's spelling."""

    path: ArtifactFile
    kind: ImageKind


@dataclass(frozen=True, slots=True)
class OriginalOnly:
    """An original image without Space Ranger registration inputs."""

    root: DatasetRoot
    dataset_id: str | None
    fullres_image: Original


@dataclass(frozen=True, slots=True)
class SpatialLayout:
    """A Space Ranger grid with the required scale document and selected products."""

    root: DatasetRoot
    dataset_id: str | None
    fullres_image: Original | None
    scale_factors: ArtifactFile
    hires_image: ArtifactFile | None
    lowres_image: ArtifactFile | None
    spots: SpotSource | None


type VisiumLayout = SpatialLayout | OriginalOnly


def _context(artifact: str, version: str | None = None) -> ReaderErrorContext:
    """Identify a Visium layout artifact for contextual errors."""
    return ReaderErrorContext("visium", artifact, version)


def _inspect_mtx_directory(path: ArtifactDirectory, *, root: DatasetRoot | None) -> MtxFiles:
    """Resolve one complete MEX triplet with unambiguous member spellings.

    The matrix, barcode and feature files must share a prefix. Each can
    be compressed independently. Reject multiple complete prefixes or
    both compressed and plain copies of the same selected member.
    """
    context = _context("count matrix")
    names = frozenset(entry.name for entry in list_directory(path, context=context))

    # Find candidate families independently of each member's compression.
    stems = {name.removesuffix(".gz") for name in names}
    prefixes = []
    for stem in stems:
        if stem.endswith("matrix.mtx"):
            prefix = stem.removesuffix("matrix.mtx")
            if f"{prefix}barcodes.tsv" in stems and f"{prefix}features.tsv" in stems:
                prefixes.append(prefix)

    if len(prefixes) != 1:
        found = (
            "no complete MEX triplet" if not prefixes else f"multiple MEX triplets with prefixes {sorted(prefixes)!r}"
        )
        raise ReaderFormatError(
            context=context,
            found=found,
            expected="exactly one matrix/barcodes/features triplet with a common prefix",
            path=path,
        )

    prefix = prefixes[0]
    legacy_name = f"{prefix}genes.tsv"
    legacy_path = path / legacy_name
    # A competing legacy feature table makes the feature annotation source ambiguous.
    if legacy_name in names and legacy_path.is_file():
        raise ReaderFormatError(
            context=context,
            found=f"competing legacy feature selector {legacy_name!r}",
            expected=f"the selected modern {prefix}features.tsv family only",
            path=legacy_path,
        )

    def member(kind: str) -> MtxMember:
        """Resolve the sole plain or compressed spelling of this triplet member."""
        plain = f"{prefix}{kind}"
        gzip_name = f"{plain}.gz"
        if plain in names and gzip_name in names:
            raise ReaderFormatError(
                context=context,
                found=f"ambiguous MEX member spellings {plain!r} and {gzip_name!r}",
                expected="one plain or gzip-compressed file per MEX member",
                path=path,
            )

        compressed = gzip_name in names
        candidate = path / (gzip_name if compressed else plain)
        file = require_file(candidate, context=context) if root is None else root.file(candidate, context=context)
        return MtxMember(file, compressed=compressed)

    return MtxFiles(member("matrix.mtx"), member("barcodes.tsv"), member("features.tsv"))


def _count_source(
    root: DatasetRoot, source: str | Path | None, *, optional: bool
) -> tuple[str, H5Counts | MtxFiles] | None:
    """Resolve the requested count source and read any HDF5 identity metadata.

    Without an override, prefer standard filtered HDF5, then MEX, then a
    unique prefixed source. Keep its logical stem for library identification
    even when the file is staged as a symlink.
    """
    context = _context("count matrix")
    if source is not None:
        path = Path(source).expanduser()
        if path.suffix.lower() not in _H5_SUFFIXES:
            # An absolute directory override may point outside the bundle.
            directory = root.caller_directory(path, context=context)
            return path.name, _inspect_mtx_directory(directory, root=None if path.is_absolute() else root)
        file = root.caller_file(path, context=context)
        stem = path.stem
    elif (file := root.optional_file(FILTERED_H5, context=context)) is not None:
        stem = FILTERED_MTX
    elif (directory := root.optional_directory(FILTERED_MTX, context=context)) is not None:
        return FILTERED_MTX, _inspect_mtx_directory(directory, root=root)
    else:
        candidate = optional_unique_path(
            (
                entry
                for entry in list_directory(root.path, context=context)
                if entry.name.endswith((f"_{FILTERED_H5}", f"_{FILTERED_MTX}"))
            ),
            context=context,
            search_path=root.path,
        )

        if optional and candidate is None:
            return None
        # Preserve the precise missing-file diagnostic for the standard path.
        path = candidate or root.path / FILTERED_H5
        if path.name.endswith(FILTERED_MTX):
            return path.name, _inspect_mtx_directory(root.directory(path, context=context), root=root)
        file = root.file(path, context=context)
        stem = path.stem

    return stem, H5Counts(file, read_count_metadata(file))


def _matrix_identity(stem: str) -> tuple[MatrixRole, str | None]:
    """Infer raw or filtered counts and an optional library prefix from a standard matrix stem."""
    for name, role in ((FILTERED_MTX, "filtered"), ("raw_feature_bc_matrix", "raw")):
        if stem == name or stem.endswith(f"_{name}"):
            return role, stem.removesuffix(name).removesuffix("_") or None
    return "custom", None


def _position_format(path: ArtifactFile, *, context: ReaderErrorContext) -> PositionFormat:
    """Distinguish a named header from a six-field spot record using strict CSV quoting."""
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            columns = next(csv.reader(stream, strict=True), [])
    except OSError as error:
        add_reader_context(error, context=context, path=path)
        raise
    except UnicodeDecodeError as error:
        raise ReaderFormatError(
            context=context, path=path, found="invalid UTF-8 header", expected="UTF-8 position CSV"
        ) from error
    except csv.Error as error:
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"cannot parse first CSV row ({error})",
            expected="a valid header or six-field data row",
        ) from error

    return classify_position_row(columns, path=path, context=context)


def _discover_spots(
    root: DatasetRoot, matrix: tuple[str, H5Counts | MtxFiles], dataset_id: str | None
) -> tuple[SpotSource, str]:
    """Pair the count source with positions and resolve the library ID from caller, HDF5 or prefix."""
    stem, counts = matrix
    role, prefix = _matrix_identity(stem)
    library_id = counts.metadata.library_id if isinstance(counts, H5Counts) else None
    version = counts.metadata.spaceranger_version if isinstance(counts, H5Counts) else None
    if dataset_id is None:
        identity = library_id or prefix
        if identity is None:
            message = "dataset_id is required when the count source has no HDF5 library ID or filename prefix."
            raise ValueError(message)
        dataset_id = sanitize_element_name(
            identity,
            source="visium: the HDF5 library ID" if library_id else "visium: the count filename prefix",
            parameter="dataset_id",
            reserved=("_",),
        )

    context = _context("tissue positions", version)
    positions = root.optional_file(f"spatial/{POSITIONS_V2}", context=context)
    if positions is None:
        positions = root.file(f"spatial/{POSITIONS_V1}", context=context)
    return SpotSource(counts, role, positions, _position_format(positions, context=context)), dataset_id


def discover_layout(  # noqa: PLR0913 - Independent input and product choices.
    path: str | Path,
    *,
    elements: frozenset[Element] | Literal["all"] | None = None,
    dataset_id: str | None = None,
    counts_source: str | Path | None = None,
    original: tuple[str | Path, ImageKind] | None = None,
    path_policy: PathPolicy = "strict",
) -> VisiumLayout:
    """Resolve spot and preview dependencies, or the original alone without a scale file."""
    root = DatasetRoot.open(path, context=_context("dataset root"), path_policy=path_policy)
    spots = None
    if elements is None or elements == "all" or "spots" in elements:
        matrix = _count_source(root, counts_source, optional=elements == "all")
        if matrix is not None:
            spots, dataset_id = _discover_spots(root, matrix, dataset_id)
    version = spots.version if spots else None

    fullres = None
    if original is not None:
        fullres = Original(
            root.caller_file(original[0], context=_context("full-resolution image", version)), original[1]
        )

    skip_previews = (
        elements == "all"
        and spots is None
        and root.optional_directory("spatial", context=_context("spatial directory")) is None
    )

    def preview(name: Element, filename: str) -> ArtifactFile | None:
        """Require an explicitly selected preview and allow absent previews in the default read."""
        if skip_previews:
            return None
        context = _context(name.replace("_", " "), version)
        if elements is None or elements == "all":
            return root.optional_file(f"spatial/{filename}", context=context)
        return root.file(f"spatial/{filename}", context=context) if name in elements else None

    hires = preview("hires_image", HIRES_IMAGE)
    lowres = preview("lowres_image", LOWRES_IMAGE)

    if spots is None and hires is None and lowres is None:
        if fullres is None:
            raise ReaderFormatError(
                context=_context("elements"),
                path=root.path,
                found="no available elements",
                expected="a count matrix, a preview or a supplied original",
            )
        return OriginalOnly(root, dataset_id, fullres)

    return SpatialLayout(
        root,
        dataset_id,
        fullres,
        root.file(f"spatial/{SCALE_FACTORS}", context=_context("scale factors", version)),
        hires,
        lowres,
        spots,
    )
