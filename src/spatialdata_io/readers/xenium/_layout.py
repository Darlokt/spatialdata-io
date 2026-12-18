"""Resolve the Xenium format family and files needed for the selected elements.

Read ``experiment.xenium`` once to identify the format and the declared
morphology images. Ranger can retain image files from an earlier run.
The layout holds validated paths and schemas. It owns no open resources.

Notes
-----
Prefer Parquet over CSV and HDF5 over extracted or archived Matrix Market
counts. Assigned transcripts share the table's matrix axes. Explorer
events and cell circles can each be read without a matrix. Explicit
selections require every named product. Other modes include post-run
H&E and IF images when present.

Artifacts, with the alternatives discovery accepts::

    outs/
    ├── experiment.xenium                    # format version, pixel size, image paths
    ├── cells.parquet | cells.csv | cells.csv.gz
    ├── cell_boundaries.*, nucleus_boundaries.*   # same twins as cells
    ├── transcripts.zarr.zip                      # explicit Explorer selection
    ├── transcripts.parquet | transcripts.csv | transcripts.csv.gz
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

References
----------
- `10x Genomics, Xenium output files at a glance
  <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-at-a-glance>`_
- `10x Genomics, Experiment file metadata and versions
  <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/advanced/experiment-file>`_
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._explorer._schemas import is_keypoint_header
from spatialdata_io.readers._explorer.alignment import AlignedImage, AlignmentKeypoints, AlignmentPair
from spatialdata_io.readers._utils.counts.mtx import MtxFiles, MtxMember
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.paths.artifacts import DatasetRoot
from spatialdata_io.readers._utils.paths.discovery import list_directory
from spatialdata_io.readers.xenium._metadata import EXPERIMENT, read_experiment
from spatialdata_io.readers.xenium._schemas import boundary_types, cell_types, transcript_types

if TYPE_CHECKING:
    from pathlib import Path

    import pyarrow as pa

    from spatialdata_io.readers._explorer.alignment import HeAlignment, ImageAlignment
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, PathPolicy
    from spatialdata_io.readers.xenium._metadata import Experiment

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
    kind: Literal["parquet", "csv", "csv_gz"]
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

    files: tuple[tuple[str, ArtifactFile], ...]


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


def _tabular(root: DatasetRoot, stem: str, types: pa.Schema) -> TabularSource:
    """Prefer Parquet, then CSV, allowing bounded gzip for legacy transcripts.

    Cell and boundary CSVs may be plain or gzip, and two spellings are
    ambiguous. For transcripts, prefer a decompressed copy beside its
    gzip original because partitions need independent range reads.
    """
    parquet_name = f"{stem}.parquet"
    parquet = root.optional_file(parquet_name)
    if parquet is not None:
        return TabularSource(parquet, "parquet", types)

    plain = root.optional_file(f"{stem}.csv")
    # Only transcripts allow a decompressed copy beside the gzip original.
    compressed_name = f"{stem}.csv.gz"
    if plain is not None:
        if stem != "transcripts" and root.optional_file(compressed_name) is not None:
            message = (
                f"Expected {stem}.parquet or exactly one CSV twin. "
                f"Found both {stem}.csv and {stem}.csv.gz without {stem}.parquet."
            )
            raise ReaderFormatError(message)
        return TabularSource(plain, "csv", types)
    if (compressed := root.optional_file(compressed_name)) is not None:
        return TabularSource(compressed, "csv_gz", types)
    if stem == "transcripts" and root.optional_file("transcripts.zarr.zip") is not None:
        message = (
            "Expected Parquet, plain CSV or bounded gzip CSV for assignments, or "
            'transcripts_source="explorer" (--transcripts-source explorer) for events without assignments. '
            "Found only Explorer transcript events."
        )
        raise ReaderFormatError(message)
    return TabularSource(root.file(parquet_name), "parquet", types)


def _counts(root: DatasetRoot) -> CountSource:
    """Resolve counts in HDF5, extracted MEX directory or MEX archive preference order."""
    h5 = root.optional_file("cell_feature_matrix.h5")
    if h5 is not None:
        return H5Counts(h5)

    directory = root.optional_directory("cell_feature_matrix")
    if directory is not None:
        return MtxFiles(
            matrix=MtxMember(root.file(directory / "matrix.mtx.gz"), compressed=True),
            barcodes=MtxMember(root.file(directory / "barcodes.tsv.gz"), compressed=True),
            features=MtxMember(root.file(directory / "features.tsv.gz"), compressed=True),
        )

    archive = root.optional_file("cell_feature_matrix.tar.gz")
    if archive is not None:
        return MtxArchive(archive)
    return H5Counts(root.file("cell_feature_matrix.h5"))


def _morphology(
    root: DatasetRoot,
    experiment: Experiment,
    name: Literal["morphology_focus", "morphology_mip"],
    requested: frozenset[Element],
) -> MorphologyImage | None:
    """Resolve a selected image and the expected members of its OME-linked set."""
    if name not in requested:
        return None
    key = f"{name}_filepath"
    purpose = "morphology focus image" if name == "morphology_focus" else "maximum-intensity projection"
    context = experiment.context(purpose)
    declared = experiment.images.get(key)
    if declared is None:
        message = f"Expected images.{key} naming the {purpose}. Found no images.{key} entry."
        if name == "morphology_mip":
            message += " XOA 2.0+ bundles have no maximum-intensity projection."
        failure = ReaderFormatError(message)
        add_source_note(failure, context, root.path / "experiment.xenium")
        raise failure
    with reading(context):
        entry = root.file(declared)
    relative = PurePosixPath(declared)
    if relative.parent == PurePosixPath():
        return MorphologyImage(entry, relative.name, frozenset({relative.name}))

    with reading(context):
        paths = [path for path in list_directory(entry.parent) if path.name.endswith(".ome.tif")]
        for path in paths:
            if path != entry:
                root.file(path)
    return MorphologyImage(entry, relative.name, frozenset(path.name for path in paths))


def _is_he_keypoints(path: ArtifactFile) -> bool:
    """Detect the named landmark header in an Explorer sidecar ordinarily used for a matrix."""
    with open_csv_stream(path) as source:
        first_record = source.readline(_HE_HEADER_PROBE_BYTES)
    return is_keypoint_header(first_record)


def _he_registration(root: DatasetRoot, image_name: str, mode: HeAlignment) -> ImageAlignment | None:
    """Find one matrix and one landmark file at most for the matched H&E image.

    The imagealignment sidecar can contain either a matrix or named
    landmarks. Automatic registration prefers a matrix and retains paired
    landmarks for residual checks. Explicit fits use only landmarks.
    """
    sample = image_name.removesuffix(_HE_SUFFIX)
    keypoints_name = f"{sample}keypoints.csv"
    points = root.optional_file(keypoints_name)
    if mode != "auto" and points is not None:
        return AlignmentKeypoints(points, model=mode)

    sidecar_name = f"{sample}he_imagealignment.csv"
    sidecar = root.optional_file(sidecar_name)
    if sidecar is not None and _is_he_keypoints(sidecar):
        if points is not None:
            message = (
                f"Expected one H&E keypoint file. "
                f"Found two H&E keypoint files, {keypoints_name!r} and {sidecar_name!r}."
            )
            raise ReaderFormatError(message)
        points, sidecar = sidecar, None

    if mode == "auto":
        preview_name = f"{sample}he_alignment.csv"
        preview = root.optional_file(preview_name)
        if sidecar is not None and preview is not None:
            message = (
                f"Expected one H&E alignment matrix. "
                f"Found two H&E alignment matrices, {sidecar_name!r} and {preview_name!r}."
            )
            raise ReaderFormatError(message)
        matrix = sidecar if sidecar is not None else preview
        if matrix is not None:
            return AlignmentPair(matrix, points) if points is not None else matrix

    if points is not None:
        return AlignmentKeypoints(points, automatic=True) if mode == "auto" else AlignmentKeypoints(points, model=mode)
    if mode == "auto":
        return None
    message = (
        f"Expected landmark columns in {keypoints_name!r} or {sidecar_name!r} for he_alignment={mode!r}. "
        f"Found no matching H&E keypoints."
    )
    raise ReaderFormatError(message)


def _aligned(
    root: DatasetRoot,
    he_alignment: HeAlignment,
    elements: frozenset[Element] | None,
    entries: tuple[Path, ...] | None,
) -> tuple[AlignedImage, ...]:
    """Find at most one post-Xenium image per selected stain and resolve its registration.

    Images are optional by default. Require a match for each explicitly
    requested image. Choosing an H&E alignment method also requires an H&E image.
    """
    images: list[AlignedImage] = []
    for suffix, kind in _ALIGNED_SUFFIXES:
        if elements is not None and f"{kind}_image" not in elements:
            continue

        if entries is None:
            entries = list_directory(root.path)
        matches = [path for path in entries if path.name.endswith(suffix)]
        if len(matches) > 1:
            message = (
                f"Expected at most one *{suffix}; read others with xenium_aligned_image. "
                f"Found {len(matches)} {kind.upper()} images {[path.name for path in matches]}."
            )
            raise ReaderFormatError(message)
        if not matches:
            if elements is None and (kind == "if" or he_alignment == "auto"):
                continue
            message = (
                f"Expected one *{suffix} for {kind}_image. Found {('no H&E image' if kind == 'he' else 'no IF image')}."
            )
            raise ReaderFormatError(message)

        match = matches[0]
        image = root.file(match)
        if kind == "he":
            alignment = _he_registration(root, match.name, he_alignment)
        else:
            name = match.name.removesuffix(".ome.tif") + "alignment.csv"
            alignment = root.optional_file(name)
        images.append(AlignedImage(image, kind, alignment))
    return tuple(images)


def _analysis(root: DatasetRoot) -> AnalysisSource:
    """Resolve the expanded analysis directory or fall back to its gzip archive."""
    directory = root.optional_directory("analysis")
    if directory is None:
        return AnalysisArchive(root.file("analysis.tar.gz"))
    files = list_directory(directory, recursive=True)
    return AnalysisDirectory(
        tuple(
            (file.relative_to(directory).as_posix(), root.file(file))
            for file in sorted(files)
            if file.name.endswith(".csv")
        )
    )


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

    for element in ("morphology_focus", "morphology_mip"):
        if f"{element}_filepath" in experiment.images:
            products.add(element)
    return frozenset(products)


def _expression(
    root: DatasetRoot, experiment: Experiment, transcripts: TabularSource | None, *, table: bool, analysis: bool
) -> TableSource | PointsSource | None:
    """Bind the full table inputs or just the matrix needed for transcript axes."""
    context = experiment.context
    if table:
        with reading(context("cells table"), root.path):
            cells = _tabular(root, "cells", cell_types(experiment.family))
        with reading(context("cell-feature matrix"), root.path):
            matrix = _counts(root)
        with reading(context("analysis"), root.path):
            reports = _analysis(root) if analysis else None
        return TableSource(cells, matrix, reports, transcripts)

    if transcripts is None:
        return None
    with reading(context("cell-feature matrix"), root.path):
        return PointsSource(_counts(root), transcripts)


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
        ambiguous, a requested image entry is absent, or post-Xenium images
        are ambiguous.
    """
    with reading(SourceIdentity("xenium", "dataset root")):
        root = DatasetRoot.open(path, path_policy=path_policy)
    with reading(EXPERIMENT):
        experiment_file = root.file("experiment.xenium")
    experiment = read_experiment(experiment_file)

    context, family = experiment.context, experiment.family
    entries = None
    if elements == "all":
        with reading(context("dataset layout")):
            entries = list_directory(root.path)
        requested = _available(experiment, {entry.name for entry in entries}, transcripts_source)
    else:
        requested = DEFAULT_ELEMENTS if elements is None else elements

    cells_store = None
    if "cell_labels" in requested or "nucleus_labels" in requested:
        with reading(context("cells.zarr.zip (labels and their table link)")):
            cells_store = root.file("cells.zarr.zip")
    elif not requested.isdisjoint(("table", "cell_boundaries", "nucleus_boundaries")):
        with reading(context("cells.zarr.zip")):
            cells_store = root.optional_file("cells.zarr.zip")

    transcripts = explorer_transcripts = None
    if "transcripts" in requested:
        if transcripts_source == "explorer":
            with reading(context("Explorer transcripts")):
                explorer_transcripts = root.file("transcripts.zarr.zip")
        else:
            with reading(context("transcripts")):
                transcripts = _tabular(root, "transcripts", transcript_types(family))

    expression = _expression(root, experiment, transcripts, table="table" in requested, analysis=analysis)
    circle_cells = None
    if "cell_circles" in requested and "table" not in requested:
        with reading(context("cells table"), root.path):
            circle_cells = _tabular(root, "cells", cell_types(family))

    def boundaries(name: Literal["cell_boundaries", "nucleus_boundaries"]) -> TabularSource | None:
        artifact = context(name.replace("_", " "))
        with reading(artifact, root.path):
            return _tabular(root, name, boundary_types(family)) if name in requested else None

    cell_boundaries = boundaries("cell_boundaries")
    nucleus_boundaries = boundaries("nucleus_boundaries")
    focus = _morphology(root, experiment, "morphology_focus", requested)
    mip = _morphology(root, experiment, "morphology_mip", requested)
    with reading(context("post-Xenium images"), root.path):
        aligned = _aligned(root, he_alignment, None if elements == "all" else elements, entries)

    def optional_metadata(name: str) -> ArtifactFile | None:
        with reading(context(name)):
            return root.optional_file(name)

    return XeniumLayout(
        root=root,
        experiment=experiment,
        cells_store=cells_store,
        circle_cells=circle_cells,
        explorer_transcripts=explorer_transcripts,
        expression=expression,
        cell_boundaries=cell_boundaries,
        nucleus_boundaries=nucleus_boundaries,
        focus=focus,
        mip=mip,
        aligned=aligned,
        requested=requested,
        discover_all=elements == "all",
        metrics=optional_metadata("metrics_summary.csv"),
        gene_panel=optional_metadata("gene_panel.json"),
        protein_panel=optional_metadata("protein_panel.json"),
    )
