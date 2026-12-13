"""Resolve the Xenium format family and files needed for the selected elements.

Discovery reads ``experiment.xenium`` once and resolves only the artifacts that
the selected products need. Parquet files are preferred over their CSV twins;
an HDF5 count matrix over its MatrixMarket directory or archive. Image paths
come from the ``images`` block of ``experiment.xenium``, never from version
guesses, because Xenium Ranger keeps the input bundle's image files.

An explicit selection requires every named output. Default and all-product discovery
treats the post-run H&E and IF images as optional. A table and transcripts
share a count source, while circles can use the cells file on its own.

Artifacts, with the alternatives discovery accepts::

    outs/
    ├── experiment.xenium                    # format version, pixel size, image paths
    ├── cells.parquet | cells.csv | cells.csv.gz
    ├── cell_boundaries.*, nucleus_boundaries.*   # same twins as cells
    ├── transcripts.zarr.zip                      # explicit Explorer selection
    ├── transcripts.parquet | transcripts.csv     # a gzip CSV alone is rejected
    ├── cell_feature_matrix.h5 | cell_feature_matrix/ | cell_feature_matrix.tar.gz
    ├── cells.zarr.zip                       # masks and cell-ID mappings
    ├── morphology_focus.ome.tif | morphology_focus/*.ome.tif
    ├── morphology_mip.ome.tif               # XOA 1.x only
    ├── *he_image.ome.tif, *if_image.ome.tif (+ *imagealignment.csv, H&E *he_alignment.csv or H&E *keypoints.csv)
    ├── analysis/ | analysis.tar.gz
    └── metrics_summary.csv, gene_panel.json, protein_panel.json   # optional

A morphology image in its own directory must be an OME-linked set equal to the
``.ome.tif`` files beside it; the set is compared by file name, so symlinked
members keep their bundle names.

Each tabular source carries the declared Arrow types of its documented columns
in the bundle's family (:mod:`._schemas`), so element readers never map the
family to column types.

References
----------
- `10x Genomics, Xenium output files at a glance
  <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-at-a-glance>`_
- `10x Genomics, Experiment file metadata and versions
  <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/advanced/experiment-file>`_
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._explorer._schemas import is_keypoint_header
from spatialdata_io.readers._explorer.alignment import AlignedImage, AlignmentKeypoints, AlignmentPair
from spatialdata_io.readers._utils.counts.mtx import MtxFiles, MtxMember
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import DatasetRoot
from spatialdata_io.readers._utils.paths.discovery import list_directory
from spatialdata_io.readers.xenium._metadata import read_experiment
from spatialdata_io.readers.xenium._schemas import boundary_types, cell_types, transcript_types

if TYPE_CHECKING:
    from pathlib import Path

    import pyarrow as pa

    from spatialdata_io.readers._explorer.alignment import HeAlignment, ImageAlignment
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, PathPolicy
    from spatialdata_io.readers.xenium._metadata import Experiment

type TabularKind = Literal["parquet", "csv", "csv_gz"]
type TableTarget = Literal["cell_labels", "cell_boundaries", "cell_circles"]

_HE_SUFFIX = "he_image.ome.tif"
_ALIGNED_SUFFIXES: tuple[tuple[str, Literal["he", "if"]], ...] = (
    (_HE_SUFFIX, "he"),
    ("if_image.ome.tif", "if"),
)
_HE_HEADER_PROBE_BYTES = 64 * 1024


Element = Literal[
    "table",
    "cell_labels",
    "nucleus_labels",
    "cell_boundaries",
    "nucleus_boundaries",
    "cell_circles",
    "transcripts",
    "morphology_focus",
    "morphology_mip",
    "he_image",
    "if_image",
]
DEFAULT_ELEMENTS: frozenset[Element] = frozenset(
    {
        "table",
        "cell_labels",
        "nucleus_labels",
        "cell_boundaries",
        "nucleus_boundaries",
        "transcripts",
        "morphology_focus",
    }
)


@dataclass(frozen=True, slots=True)
class TabularSource:
    """A selected Parquet or CSV file with its family-specific column types."""

    file: ArtifactFile
    kind: TabularKind
    types: pa.Schema


@dataclass(frozen=True, slots=True)
class H5Counts:
    """A 10x feature-barcode HDF5 matrix; the only source of the protein scaling factor."""

    file: ArtifactFile


@dataclass(frozen=True, slots=True)
class MtxArchive:
    """A ``cell_feature_matrix.tar.gz`` MatrixMarket archive."""

    file: ArtifactFile


type CountSource = H5Counts | MtxFiles | MtxArchive


@dataclass(frozen=True, slots=True)
class PointsSource:
    """Transcripts without an expression table need only the matrix axes."""

    matrix: CountSource
    transcripts: TabularSource


@dataclass(frozen=True, slots=True)
class MorphologyImage:
    """A morphology entry file and the file names its OME-linked set must have.

    ``name`` is the entry's file name as ``experiment.xenium`` declares it and
    ``members`` the names of every validated OME-TIFF in its directory, or only
    ``name`` for a file at the bundle root. OME-TIFF sets refer to their files
    by these names.
    """

    entry: ArtifactFile
    name: str
    members: frozenset[str]


@dataclass(frozen=True, slots=True)
class AnalysisDirectory:
    """The extracted analysis CSVs in relative-path order."""

    files: tuple[tuple[PurePosixPath, ArtifactFile], ...]


@dataclass(frozen=True, slots=True)
class AnalysisArchive:
    """An ``analysis.tar.gz`` archive."""

    file: ArtifactFile


type AnalysisSource = AnalysisDirectory | AnalysisArchive


@dataclass(frozen=True, slots=True)
class TableSource:
    """The two ordered cell populations, optional analysis and points sharing the same axes."""

    cells: TabularSource
    matrix: CountSource
    analysis: AnalysisSource | None
    transcripts: TabularSource | None


@dataclass(frozen=True, slots=True)
class XeniumLayout:
    """Validated paths of one read; ``None`` marks an unselected or absent optional source."""

    root: DatasetRoot
    experiment: Experiment
    cells_store: ArtifactFile | None
    circle_cells: TabularSource | None
    cell_boundaries: TabularSource | None
    nucleus_boundaries: TabularSource | None
    expression: TableSource | PointsSource | None
    explorer_transcripts: ArtifactFile | None
    focus: MorphologyImage | None
    mip: MorphologyImage | None
    aligned: tuple[AlignedImage, ...]
    metrics: ArtifactFile | None
    gene_panel: ArtifactFile | None
    protein_panel: ArtifactFile | None
    requested: frozenset[Element]
    discover_all: bool


def _tabular(root: DatasetRoot, stem: str, types: pa.Schema, context: ReaderErrorContext) -> TabularSource:
    """Prefer Parquet, then a single CSV twin or the seekable transcript CSV.

    Cell and boundary CSVs may be plain or gzip, and two spellings are
    ambiguous. For transcripts, prefer a decompressed copy beside its
    gzip original because partitions need independent range reads.
    """
    parquet_name = f"{stem}.parquet"
    parquet = root.optional_file(parquet_name, context=context)
    if parquet is not None:
        return TabularSource(parquet, "parquet", types)

    plain = root.optional_file(f"{stem}.csv", context=context)
    # A decompressed transcript CSV can sit beside the original gzip archive.
    if stem == "transcripts" and plain is not None:
        return TabularSource(plain, "csv", types)

    compressed = root.optional_file(f"{stem}.csv.gz", context=context)
    if plain is not None and compressed is not None:
        raise ReaderFormatError(
            context=context,
            path=root.path,
            found=f"both {stem}.csv and {stem}.csv.gz without {stem}.parquet",
            expected=f"{stem}.parquet or exactly one CSV twin",
        )
    if plain is not None:
        return TabularSource(plain, "csv", types)
    if compressed is None:
        if (
            stem == "transcripts"
            and (archive := root.optional_file("transcripts.zarr.zip", context=context)) is not None
        ):
            raise ReaderFormatError(
                context=context,
                path=archive,
                found="only Explorer transcript events",
                expected=(
                    'Parquet or plain CSV for assignments, or transcripts_source="explorer" '
                    "(--transcripts-source explorer) for events without assignments"
                ),
            )
        return TabularSource(root.file(parquet_name, context=context), "parquet", types)

    if stem == "transcripts":
        raise ReaderFormatError(
            context=context,
            path=compressed,
            found="only a gzip-compressed transcript CSV",
            expected=(
                "transcripts.parquet or a decompressed transcripts.csv "
                "(run python -m gzip -d transcripts.csv.gz in the bundle directory)"
            ),
        )
    return TabularSource(compressed, "csv_gz", types)


def _counts(root: DatasetRoot, context: ReaderErrorContext) -> CountSource:
    """Resolve counts in HDF5, extracted MEX directory or MEX archive preference order."""
    h5 = root.optional_file("cell_feature_matrix.h5", context=context)
    if h5 is not None:
        return H5Counts(h5)

    directory = root.optional_directory("cell_feature_matrix", context=context)
    if directory is not None:
        return MtxFiles(
            matrix=MtxMember(root.file(directory / "matrix.mtx.gz", context=context), compressed=True),
            barcodes=MtxMember(root.file(directory / "barcodes.tsv.gz", context=context), compressed=True),
            features=MtxMember(root.file(directory / "features.tsv.gz", context=context), compressed=True),
        )

    archive = root.optional_file("cell_feature_matrix.tar.gz", context=context)
    if archive is not None:
        return MtxArchive(archive)
    return H5Counts(root.file("cell_feature_matrix.h5", context=context))


def _morphology(root: DatasetRoot, experiment: Experiment, key: str, purpose: str) -> MorphologyImage:
    """Resolve a declared image and list the OME-TIFF names to check against its linked set."""
    context = experiment.context(purpose)
    declared = experiment.images.get(key)
    if declared is None:
        raise ReaderFormatError(
            context=context,
            path=root.path / "experiment.xenium",
            found=f"no images.{key} entry",
            expected=f"images.{key}; XOA 2.0+ bundles have no maximum-intensity projection"
            if key == "morphology_mip_filepath"
            else f"images.{key} naming the {purpose}",
        )
    entry = root.file(declared, context=context)
    name = PurePosixPath(declared).name
    if PurePosixPath(declared).parent == PurePosixPath():
        return MorphologyImage(entry, name, frozenset({name}))

    paths = [path for path in list_directory(entry.parent, context=context) if path.name.endswith(".ome.tif")]
    for path in paths:
        root.file(path, context=context)
    return MorphologyImage(entry, name, frozenset(path.name for path in paths))


def _is_he_keypoints(path: ArtifactFile, *, context: ReaderErrorContext) -> bool:
    """Detect the named landmark header in an Explorer sidecar ordinarily used for a matrix."""
    with open_csv_stream(path, context=context, compressed=False) as source:
        first_record = source.readline(_HE_HEADER_PROBE_BYTES)
    return is_keypoint_header(first_record, path=path, context=context)


def _he_registration(
    root: DatasetRoot, image_name: str, mode: HeAlignment, *, context: ReaderErrorContext
) -> ImageAlignment | None:
    """Find one matrix and one landmark file at most for the matched H&E image.

    The imagealignment sidecar can contain either a matrix or named
    landmarks. Automatic registration prefers a matrix and retains paired
    landmarks for residual checks. Explicit fits use only landmarks.
    """
    sample = image_name.removesuffix(_HE_SUFFIX)
    keypoint_context = replace(context, artifact="image alignment keypoints")
    keypoints_name = f"{sample}keypoints.csv"
    points = root.optional_file(keypoints_name, context=keypoint_context)
    if mode != "auto" and points is not None:
        return AlignmentKeypoints(points, model=mode)

    sidecar_name = f"{sample}he_imagealignment.csv"
    sidecar = root.optional_file(sidecar_name, context=context)
    if sidecar is not None and _is_he_keypoints(sidecar, context=keypoint_context):
        if points is not None:
            raise ReaderFormatError(
                context=keypoint_context,
                path=root.path / image_name,
                found=f"two H&E keypoint files, {keypoints_name!r} and {sidecar_name!r}",
                expected="one H&E keypoint file",
            )
        points, sidecar = sidecar, None

    if mode == "auto":
        preview_name = f"{sample}he_alignment.csv"
        preview = root.optional_file(preview_name, context=context)
        if sidecar is not None and preview is not None:
            raise ReaderFormatError(
                context=context,
                path=root.path / image_name,
                found=f"two H&E alignment matrices, {sidecar_name!r} and {preview_name!r}",
                expected="one H&E alignment matrix",
            )
        matrix = sidecar if sidecar is not None else preview
        if matrix is not None:
            return AlignmentPair(matrix, points) if points is not None else matrix

    if points is not None:
        return AlignmentKeypoints(points, automatic=True) if mode == "auto" else AlignmentKeypoints(points, model=mode)
    if mode == "auto":
        return None
    raise ReaderFormatError(
        context=keypoint_context,
        path=root.path / image_name,
        found="no matching H&E keypoints",
        expected=f"landmark columns in {keypoints_name!r} or {sidecar_name!r} for he_alignment={mode!r}",
    )


def _aligned(
    root: DatasetRoot,
    experiment: Experiment,
    he_alignment: HeAlignment,
    elements: frozenset[Element] | None,
    entries: tuple[Path, ...] | None,
) -> tuple[AlignedImage, ...]:
    """Find at most one post-Xenium image per selected stain and resolve its registration.

    Images are optional by default. Require a match for each explicitly
    requested image. Choosing an H&E alignment method also requires an H&E image.
    """
    context = experiment.context("post-Xenium images")
    if elements is not None and elements.isdisjoint(("he_image", "if_image")):
        return ()

    if entries is None:
        entries = list_directory(root.path, context=context)
    images: list[AlignedImage] = []
    for suffix, kind in _ALIGNED_SUFFIXES:
        if elements is not None and f"{kind}_image" not in elements:
            continue

        matches = [path for path in entries if path.name.endswith(suffix)]
        if len(matches) > 1:
            raise ReaderFormatError(
                context=context,
                path=root.path,
                found=f"{len(matches)} {kind.upper()} images {[path.name for path in matches]}",
                expected=f"at most one *{suffix}; read others with xenium_aligned_image",
            )
        if not matches and (elements is not None or (kind == "he" and he_alignment != "auto")):
            raise ReaderFormatError(
                context=context,
                path=root.path,
                found="no H&E image" if kind == "he" else "no IF image",
                expected=f"one *{suffix} for {kind}_image",
            )

        if matches:
            match = matches[0]
            image = root.file(match, context=context)
            if kind == "he":
                alignment = _he_registration(root, match.name, he_alignment, context=context)
            else:
                name = match.name.removesuffix(".ome.tif") + "alignment.csv"
                alignment = root.optional_file(name, context=context)
            images.append(AlignedImage(image, kind, alignment))
    return tuple(images)


def _analysis(root: DatasetRoot, context: ReaderErrorContext) -> AnalysisSource:
    """Resolve the expanded analysis directory or fall back to its gzip archive."""
    directory = root.optional_directory("analysis", context=context)
    if directory is not None:
        return AnalysisDirectory(
            tuple(
                (
                    PurePosixPath(file.relative_to(directory).as_posix()),
                    root.file(file, context=context),
                )
                for file in sorted(list_directory(directory, context=context, recursive=True))
                if file.name.endswith(".csv")
            )
        )
    return AnalysisArchive(root.file("analysis.tar.gz", context=context))


def _available(
    experiment: Experiment, names: set[str], transcripts_source: Literal["auto", "explorer"]
) -> frozenset[Element]:
    """Identify candidate products without reading shared cell or matrix payloads."""

    def has_table(stem: str) -> bool:
        """Leave encoding precedence and validation to the tabular reader."""
        return any(f"{stem}.{suffix}" in names for suffix in ("parquet", "csv", "csv.gz"))

    products: set[Element] = set()
    if has_table("cells"):
        products.add("cell_circles")
        if names.intersection(("cell_feature_matrix.h5", "cell_feature_matrix", "cell_feature_matrix.tar.gz")):
            products.add("table")

    if transcripts_source == "explorer" or has_table("transcripts") or "transcripts.zarr.zip" in names:
        products.add("transcripts")

    for stem in ("cell_boundaries", "nucleus_boundaries"):
        if has_table(stem):
            products.add(stem)
    if "cells.zarr.zip" in names:
        products.update(("cell_labels", "nucleus_labels"))

    if "morphology_focus_filepath" in experiment.images:
        products.add("morphology_focus")
    if "morphology_mip_filepath" in experiment.images:
        products.add("morphology_mip")
    return frozenset(products)


def discover_layout(  # noqa: PLR0913 - Each selector controls discovery of a distinct source.
    path: str | Path,
    elements: frozenset[Element] | Literal["all"] | None,
    *,
    transcripts_source: Literal["auto", "explorer"] = "auto",
    analysis: bool = False,
    he_alignment: HeAlignment = "auto",
    path_policy: PathPolicy = "strict",
) -> XeniumLayout:
    """Resolve selected products and any available run metrics and panel metadata.

    Raises
    ------
    FileNotFoundError, NotADirectoryError, IsADirectoryError
        If the root or a required artifact is missing or of the wrong kind.
    ReaderFormatError
        If ``experiment.xenium`` is malformed or unsupported, a twin is
        ambiguous, transcripts exist only as gzip CSV, a requested image entry is
        absent, or post-Xenium images are ambiguous.
    """
    root = DatasetRoot.open(path, context=ReaderErrorContext("xenium", "dataset root"), path_policy=path_policy)
    experiment = read_experiment(
        root.file("experiment.xenium", context=ReaderErrorContext("xenium", "experiment.xenium"))
    )

    context, family = experiment.context, experiment.family
    entries = None
    if elements == "all":
        entries = list_directory(root.path, context=context("dataset layout"))
        requested = _available(experiment, {entry.name for entry in entries}, transcripts_source)
    else:
        requested = DEFAULT_ELEMENTS if elements is None else elements

    cells_store = None
    if "cell_labels" in requested or "nucleus_labels" in requested:
        cells_store = root.file("cells.zarr.zip", context=context("cells.zarr.zip (labels and their table link)"))
    elif not requested.isdisjoint(("table", "cell_boundaries", "nucleus_boundaries")):
        cells_store = root.optional_file("cells.zarr.zip", context=context("cells.zarr.zip"))

    transcripts = explorer_transcripts = None
    if "transcripts" in requested:
        if transcripts_source == "explorer":
            explorer_transcripts = root.file("transcripts.zarr.zip", context=context("Explorer transcripts"))
        else:
            transcripts = _tabular(root, "transcripts", transcript_types(family), context("transcripts"))

    expression: TableSource | PointsSource | None = None
    circle_cells = None
    if "table" in requested:
        expression = TableSource(
            _tabular(root, "cells", cell_types(family), context("cells table")),
            _counts(root, context("cell-feature matrix")),
            _analysis(root, context("analysis")) if analysis else None,
            transcripts,
        )
    else:
        if transcripts is not None:
            expression = PointsSource(_counts(root, context("cell-feature matrix")), transcripts)
        if "cell_circles" in requested:
            circle_cells = _tabular(root, "cells", cell_types(family), context("cells table"))

    return XeniumLayout(
        root=root,
        experiment=experiment,
        cells_store=cells_store,
        circle_cells=circle_cells,
        explorer_transcripts=explorer_transcripts,
        expression=expression,
        cell_boundaries=_tabular(root, "cell_boundaries", boundary_types(family), context("cell boundaries"))
        if "cell_boundaries" in requested
        else None,
        nucleus_boundaries=_tabular(root, "nucleus_boundaries", boundary_types(family), context("nucleus boundaries"))
        if "nucleus_boundaries" in requested
        else None,
        focus=_morphology(root, experiment, "morphology_focus_filepath", "morphology focus image")
        if "morphology_focus" in requested
        else None,
        mip=_morphology(root, experiment, "morphology_mip_filepath", "maximum-intensity projection")
        if "morphology_mip" in requested
        else None,
        aligned=_aligned(root, experiment, he_alignment, None if elements == "all" else elements, entries),
        requested=requested,
        discover_all=elements == "all",
        metrics=root.optional_file("metrics_summary.csv", context=context("metrics_summary.csv")),
        gene_panel=root.optional_file("gene_panel.json", context=context("gene_panel.json")),
        protein_panel=root.optional_file("protein_panel.json", context=context("protein_panel.json")),
    )
