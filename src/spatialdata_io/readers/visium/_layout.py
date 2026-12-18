"""Discover one single-library Space Ranger output directory for classic Visium.

Resolve only dependencies of the selected products. A spot request uses the
logical matrix name to identify tissue-filtered counts and infer a sample
prefix, even for an explicit source or a symlink. An image-only request
never consults count files. The original alone needs no spatial directory.
Discovery reads only HDF5 identity attributes and the first logical position
record. Both files close before the layout is returned. The layout retains
validated paths and declarations for later count and image reads.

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
can be plain or gzip-compressed. Both spellings of a member are ambiguous.
Only ``features.tsv`` or ``features.tsv.gz`` supplies feature annotations.
Legacy ``genes.tsv`` and ``genes.tsv.gz`` files are ignored.

Other files in ``spatial/`` (QC images, CytAssist images, enrichment tables)
are ignored. The full-resolution tissue image is outside the Space Ranger
output and is read only from ``fullres_image_file``.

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
from spatialdata_io.readers._utils.errors import ReaderErrorContext, add_reader_context
from spatialdata_io.readers._utils.names import sanitize_element_name
from spatialdata_io.readers._utils.paths.artifacts import DatasetRoot
from spatialdata_io.readers._utils.paths.discovery import list_directory, optional_unique_path
from spatialdata_io.readers.visium._metadata import read_count_metadata
from spatialdata_io.readers.visium._schemas import classify_position_row

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.image.raster import ImageFormat
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactDirectory, ArtifactFile, PathPolicy
    from spatialdata_io.readers.visium._metadata import CountMetadata
    from spatialdata_io.readers.visium._schemas import PositionFormat

FILTERED_STEM = "filtered_feature_bc_matrix"
RAW_STEM = "raw_feature_bc_matrix"
FILTERED_H5 = f"{FILTERED_STEM}.h5"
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
        metadata = self.metadata
        return metadata.spaceranger_version if metadata else None


@dataclass(frozen=True, slots=True)
class Original:
    """A validated file and its format from the caller's spelling."""

    path: ArtifactFile
    kind: ImageFormat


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

_COUNTS = ReaderErrorContext("visium", "count matrix")


def _inspect_mtx_directory(path: ArtifactDirectory, *, root: DatasetRoot) -> MtxFiles:
    """Resolve one complete MEX triplet with unambiguous member spellings.

    The matrix, barcode and feature files must share a prefix. Each can
    be compressed independently. Reject multiple complete prefixes or
    both compressed and plain copies of the same selected member.
    """
    names = frozenset(entry.name for entry in list_directory(path, context=_COUNTS))

    # Only modern families declare feature types. The decoder reads exactly
    # the three selected files, so extra legacy gene tables cannot relabel them.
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
        raise _COUNTS.error(
            path, found=found, expected="exactly one matrix/barcodes/features triplet with a common prefix"
        )

    prefix = prefixes[0]

    def member(kind: str) -> MtxMember:
        """Resolve the sole plain or compressed spelling of this triplet member."""
        plain = f"{prefix}{kind}"
        gzip_name = f"{plain}.gz"
        if plain in names and gzip_name in names:
            raise _COUNTS.error(
                path,
                found=f"ambiguous MEX member spellings {plain!r} and {gzip_name!r}",
                expected="one plain or gzip-compressed file per MEX member",
            )

        compressed = gzip_name in names
        candidate = path / (gzip_name if compressed else plain)
        return MtxMember(root.file(candidate, context=_COUNTS), compressed=compressed)

    return MtxFiles(member("matrix.mtx"), member("barcodes.tsv"), member("features.tsv"))


def _count_source(
    root: DatasetRoot, source: str | Path | None, *, optional: bool
) -> tuple[str, ArtifactFile | MtxFiles] | None:
    """Select the logical matrix stem and validate the HDF5 file or MEX triplet.

    Honor a supplied override even in discovery mode. Otherwise prefer filtered HDF5,
    then MEX, then a unique prefixed source. Only an exhausted search
    can be optional. A malformed winner must fail without trying another source.

    Keep the logical stem for tissue status and library identity even when a
    link points to a different matrix name. An absolute MEX override supplies
    its own root for resolving the three members.
    """
    owner = root
    if source is not None:
        path = Path(source).expanduser()
        if path.suffix.lower() in _H5_SUFFIXES:
            return path.stem, root.caller_file(path, context=_COUNTS)
        owner, directory = root.caller_directory(path, context=_COUNTS)
        stem = path.name
    elif (file := root.optional_file(FILTERED_H5, context=_COUNTS)) is not None:
        return FILTERED_STEM, file
    elif (directory := root.optional_directory(FILTERED_STEM, context=_COUNTS)) is not None:
        stem = FILTERED_STEM
    else:
        suffixes = (f"_{FILTERED_H5}", f"_{FILTERED_STEM}")
        entries = list_directory(root.path, context=_COUNTS)
        candidate = optional_unique_path(
            (entry for entry in entries if entry.name.endswith(suffixes)), context=_COUNTS, search_path=root.path
        )
        if candidate is None:
            if optional:
                return None
            raise _COUNTS.missing(
                root.path / FILTERED_H5,
                found="no filtered count matrix",
                expected="a filtered HDF5 file or MEX directory, or an explicit counts_source",
            )
        if candidate.name.endswith(FILTERED_H5):
            return candidate.stem, root.file(candidate, context=_COUNTS)
        directory = root.directory(candidate, context=_COUNTS)
        stem = candidate.name

    return stem, _inspect_mtx_directory(directory, root=owner)


def _matrix_identity(stem: str) -> tuple[MatrixRole, str | None]:
    """Infer raw or filtered counts and an optional library prefix from a standard matrix stem."""
    for name, role in ((FILTERED_STEM, "filtered"), (RAW_STEM, "raw")):
        if stem == name or stem.endswith(f"_{name}"):
            return role, stem.removesuffix(name).removesuffix("_") or None
    return "custom", None


def _position_format(path: ArtifactFile, *, context: ReaderErrorContext) -> PositionFormat:
    """Distinguish a named header from a six-field spot record using strict CSV quoting.

    The first logical record can span lines. In a headerless file the
    first barcode can spell a field name and numeric values can repeat,
    so header-only parsing and duplicate checks would reject valid data.
    """
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            columns = next(csv.reader(stream, strict=True), [])
    except OSError as error:
        add_reader_context(error, context=context, path=path)
        raise
    except UnicodeDecodeError as error:
        raise context.error(path, found="invalid UTF-8 header", expected="UTF-8 position CSV") from error
    except csv.Error as error:
        raise context.error(
            path, found=f"cannot parse first CSV row ({error})", expected="a valid header or six-field data row"
        ) from error

    return classify_position_row(columns, path=path, context=context)


def _discover_spots(
    root: DatasetRoot, matrix: tuple[str, ArtifactFile | MtxFiles], dataset_id: str | None
) -> tuple[SpotSource, str]:
    """Pair counts with positions and resolve the library ID from caller, HDF5 or prefix.

    Inspect HDF5 attributes once, even with an explicit ID. The producer
    version qualifies errors from the position file and later dependencies.
    """
    stem, source = matrix
    role, prefix = _matrix_identity(stem)
    if isinstance(source, MtxFiles):
        counts = source
        library_id = version = None
    else:
        metadata = read_count_metadata(source)
        counts = H5Counts(source, metadata)
        library_id = metadata.library_id
        version = metadata.spaceranger_version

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

    context = ReaderErrorContext("visium", "tissue positions", version)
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
    original: tuple[str | Path, ImageFormat] | None = None,
    path_policy: PathPolicy = "strict",
) -> VisiumLayout:
    """Resolve the selected spot pair and images in dependency order.

    Defaults require spots. Both discovery modes include available previews,
    while explicit selections require only their named products. A supplied
    original can stand alone without a scale document.
    """
    root = DatasetRoot.open(path, context=ReaderErrorContext("visium", "dataset root"), path_policy=path_policy)
    explicit = elements if isinstance(elements, frozenset) else None

    spots = None
    if explicit is None or "spots" in explicit:
        matrix = _count_source(root, counts_source, optional=elements == "all")
        if matrix is not None:
            spots, dataset_id = _discover_spots(root, matrix, dataset_id)
    version = spots.version if spots else None

    fullres = None
    if original is not None:
        filename, kind = original
        context = ReaderErrorContext("visium", "full-resolution image", version)
        fullres = Original(root.caller_file(filename, context=context), kind)

    # Positions already require spatial/. Only count-free discovery can
    # have optional previews under an absent parent directory.
    hires = lowres = None
    if (
        explicit is not None
        or spots is not None
        or root.optional_directory("spatial", context=ReaderErrorContext("visium", "spatial directory")) is not None
    ):
        resolve = root.optional_file if explicit is None else root.file
        if explicit is None or "hires_image" in explicit:
            hires = resolve(f"spatial/{HIRES_IMAGE}", context=ReaderErrorContext("visium", "hires image", version))
        if explicit is None or "lowres_image" in explicit:
            lowres = resolve(f"spatial/{LOWRES_IMAGE}", context=ReaderErrorContext("visium", "lowres image", version))

    if spots is None and hires is None and lowres is None:
        if fullres is None:
            raise ReaderErrorContext("visium", "elements").error(
                root.path, found="no available elements", expected="a count matrix, a preview or a supplied original"
            )
        return OriginalOnly(root, dataset_id, fullres)

    return SpatialLayout(
        root,
        dataset_id,
        fullres,
        root.file(f"spatial/{SCALE_FACTORS}", context=ReaderErrorContext("visium", "scale factors", version)),
        hires,
        lowres,
        spots,
    )
