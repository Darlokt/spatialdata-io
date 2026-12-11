"""Discover one Xenium bundle: family, selected sources, twins, images and aligned files.

Discovery reads ``experiment.xenium`` once and resolves only the artifacts that
the selected products need. Parquet files are preferred over their CSV twins;
an HDF5 count matrix over its MatrixMarket directory or archive. Image paths
come from the ``images`` block of ``experiment.xenium``, never from version
guesses, because Xenium Ranger keeps the input bundle's image files.

Artifacts, with the alternatives discovery accepts::

    outs/
    ├── experiment.xenium                    # format version, pixel size, image paths
    ├── cells.parquet | cells.csv | cells.csv.gz
    ├── cell_boundaries.*, nucleus_boundaries.*   # same twins as cells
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
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._utils._alignment import KEYPOINT_TYPES, AlignedImage, AlignmentKeypoints, AlignmentPair
from spatialdata_io.readers._utils.counts import MtxFiles, MtxMember
from spatialdata_io.readers._utils.csv import csv_header, open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths import (
    list_directory,
    normalize_dataset_root,
    optional_metadata_directory,
    optional_metadata_file,
    require_metadata_file,
)
from spatialdata_io.readers.xenium._metadata import read_experiment
from spatialdata_io.readers.xenium._schemas import boundary_types, cell_types, transcript_types

if TYPE_CHECKING:
    from pathlib import Path

    import pyarrow as pa

    from spatialdata_io.readers._utils._alignment import HeAlignment, ImageAlignment
    from spatialdata_io.readers._utils.paths import (
        ArtifactFile,
        DatasetRoot,
        PathPolicy,
    )
    from spatialdata_io.readers.xenium._metadata import Experiment

type TabularKind = Literal["parquet", "csv", "csv_gz"]
type TableTarget = Literal["cell_labels", "cell_boundaries", "cell_circles"]

_HE_SUFFIX = "he_image.ome.tif"
_ALIGNED_SUFFIXES: tuple[tuple[str, Literal["he", "if"]], ...] = (
    (_HE_SUFFIX, "he"),
    ("if_image.ome.tif", "if"),
)
_HE_HEADER_PROBE_BYTES = 64 * 1024


@dataclass(frozen=True, slots=True)
class Selection:
    """Validated products of one read; ``table_target`` is ``None`` for an unlinked or absent table."""

    table: bool
    table_target: TableTarget | None
    cell_labels: bool
    nucleus_labels: bool
    cell_polygons: bool
    cell_circles: bool
    nucleus_polygons: bool
    transcripts: bool
    morphology_focus: bool
    morphology_mip: bool
    aligned_images: HeAlignment | None
    analysis: bool


@dataclass(frozen=True, slots=True)
class TabularSource:
    """A parquet file or one CSV twin with an identical header, and the declared types of its columns."""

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
class TranscriptInputs:
    """The transcript artifact and the matrix that supplies its vocabulary."""

    source: TabularSource
    vocabulary: CountSource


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
class XeniumLayout:
    """Validated paths of one read; ``None`` marks an unselected or absent optional source."""

    root: DatasetRoot
    experiment: Experiment
    cells_store: ArtifactFile | None
    cells: TabularSource | None
    cell_boundaries: TabularSource | None
    nucleus_boundaries: TabularSource | None
    counts: CountSource | TranscriptInputs | None
    focus: MorphologyImage | None
    mip: MorphologyImage | None
    aligned: tuple[AlignedImage, ...]
    analysis: AnalysisSource | None
    metrics: ArtifactFile | None
    gene_panel: ArtifactFile | None
    protein_panel: ArtifactFile | None


def _tabular(root: DatasetRoot, stem: str, types: pa.Schema, context: ReaderErrorContext) -> TabularSource:
    """Prefer Parquet, then a single CSV twin or the seekable transcript CSV."""
    parquet_name = f"{stem}.parquet"
    parquet = optional_metadata_file(root, parquet_name, context=context)
    if parquet is not None:
        return TabularSource(parquet, "parquet", types)

    plain = optional_metadata_file(root, f"{stem}.csv", context=context)
    # A decompressed transcript CSV can sit beside the original gzip archive.
    if stem == "transcripts" and plain is not None:
        return TabularSource(plain, "csv", types)
    compressed = optional_metadata_file(root, f"{stem}.csv.gz", context=context)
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
        return TabularSource(require_metadata_file(root, parquet_name, context=context), "parquet", types)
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
    h5 = optional_metadata_file(root, "cell_feature_matrix.h5", context=context)
    if h5 is not None:
        return H5Counts(h5)

    directory = optional_metadata_directory(root, "cell_feature_matrix", context=context)
    if directory is not None:
        return MtxFiles(
            matrix=MtxMember(
                require_metadata_file(root, directory / "matrix.mtx.gz", context=context), compressed=True
            ),
            barcodes=MtxMember(
                require_metadata_file(root, directory / "barcodes.tsv.gz", context=context), compressed=True
            ),
            features=MtxMember(
                require_metadata_file(root, directory / "features.tsv.gz", context=context), compressed=True
            ),
        )

    archive = optional_metadata_file(root, "cell_feature_matrix.tar.gz", context=context)
    if archive is not None:
        return MtxArchive(archive)
    return H5Counts(require_metadata_file(root, "cell_feature_matrix.h5", context=context))


def _morphology(root: DatasetRoot, experiment: Experiment, key: str, purpose: str) -> MorphologyImage:
    """Resolve an ``images`` entry; a dedicated directory must hold only its linked set."""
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
    entry = require_metadata_file(root, declared, context=context)
    name = PurePosixPath(declared).name
    if PurePosixPath(declared).parent == PurePosixPath():
        return MorphologyImage(entry, name, frozenset({name}))

    paths = [path for path in list_directory(entry.parent, context=context) if path.name.endswith(".ome.tif")]
    for path in paths:
        require_metadata_file(root, path, context=context)
    return MorphologyImage(entry, name, frozenset(path.name for path in paths))


def _is_he_keypoints(path: ArtifactFile, *, context: ReaderErrorContext) -> bool:
    """Detect the named landmark header in an Explorer sidecar ordinarily used for a matrix."""
    with open_csv_stream(path, context=context, compressed=False) as source:
        first_record = source.readline(_HE_HEADER_PROBE_BYTES)
    required = KEYPOINT_TYPES.names
    # Numeric matrices can repeat coefficients in their first row. Run the
    # duplicate-checking CSV header parser only for a plausible landmark header.
    if not all(name.encode() in first_record for name in required):
        return False
    with BytesIO(first_record) as source:
        fields = csv_header(path, context=context, source=source)
    return all(name in fields for name in required)


def _he_registration(
    root: DatasetRoot, image_name: str, mode: HeAlignment, *, context: ReaderErrorContext
) -> ImageAlignment | None:
    """Find one matrix and one landmark file at most for the matched H&E image."""
    sample = image_name.removesuffix(_HE_SUFFIX)
    keypoint_context = replace(context, artifact="image alignment keypoints")
    keypoints_name = f"{sample}keypoints.csv"
    points = optional_metadata_file(root, keypoints_name, context=keypoint_context)
    if mode != "auto" and points is not None:
        return AlignmentKeypoints(points, model=mode)

    sidecar_name = f"{sample}he_imagealignment.csv"
    sidecar = optional_metadata_file(root, sidecar_name, context=context)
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
        preview = optional_metadata_file(root, preview_name, context=context)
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
        return AlignmentKeypoints(points, model="affine" if mode == "auto" else mode)
    if mode == "auto":
        return None
    raise ReaderFormatError(
        context=keypoint_context,
        path=root.path / image_name,
        found="no matching H&E keypoints",
        expected=f"landmark columns in {keypoints_name!r} or {sidecar_name!r} for he_alignment={mode!r}",
    )


def _aligned(root: DatasetRoot, experiment: Experiment, he_alignment: HeAlignment) -> tuple[AlignedImage, ...]:
    """Discover post-Xenium images and their optional registration artifacts."""
    context = experiment.context("post-Xenium images")
    entries = list_directory(root.path, context=context)
    images: list[AlignedImage] = []
    for suffix, kind in _ALIGNED_SUFFIXES:
        matches = [path for path in entries if path.name.endswith(suffix)]
        if len(matches) > 1:
            raise ReaderFormatError(
                context=context,
                path=root.path,
                found=f"{len(matches)} {kind.upper()} images {[path.name for path in matches]}",
                expected=f"at most one *{suffix}; read others with xenium_aligned_image",
            )
        if not matches and kind == "he" and he_alignment != "auto":
            raise ReaderFormatError(
                context=context,
                path=root.path,
                found="no H&E image",
                expected=f"one *{suffix} for he_alignment={he_alignment!r}",
            )
        if matches:
            match = matches[0]
            image = require_metadata_file(root, match, context=context)
            if kind == "he":
                alignment = _he_registration(root, match.name, he_alignment, context=context)
            else:
                name = match.name.removesuffix(".ome.tif") + "alignment.csv"
                alignment = optional_metadata_file(root, name, context=context)
            images.append(AlignedImage(image, kind, alignment))
    return tuple(images)


def _analysis(root: DatasetRoot, context: ReaderErrorContext) -> AnalysisSource:
    """Resolve the expanded analysis directory or fall back to its gzip archive."""
    directory = optional_metadata_directory(root, "analysis", context=context)
    if directory is not None:
        return AnalysisDirectory(
            tuple(
                (
                    PurePosixPath(file.relative_to(directory).as_posix()),
                    require_metadata_file(root, file, context=context),
                )
                for file in sorted(list_directory(directory, context=context, recursive=True))
                if file.name.endswith(".csv")
            )
        )
    return AnalysisArchive(require_metadata_file(root, "analysis.tar.gz", context=context))


def _count_inputs(
    root: DatasetRoot, experiment: Experiment, selection: Selection
) -> CountSource | TranscriptInputs | None:
    """Resolve one count source for a table, the transcript vocabulary, or both."""
    if selection.transcripts:
        source = _tabular(root, "transcripts", transcript_types(experiment.family), experiment.context("transcripts"))
        return TranscriptInputs(source, _counts(root, experiment.context("cell-feature matrix")))
    return _counts(root, experiment.context("cell-feature matrix")) if selection.table else None


def discover_layout(path: str | Path, selection: Selection, *, path_policy: PathPolicy = "strict") -> XeniumLayout:
    """Resolve the artifacts of one read without touching unselected products.

    Raises
    ------
    FileNotFoundError, NotADirectoryError, IsADirectoryError
        If the root or a required artifact is missing or of the wrong kind.
    ReaderFormatError
        If ``experiment.xenium`` is malformed or unsupported, a twin is
        ambiguous, transcripts exist only as gzip CSV, a requested image entry is
        absent, or post-Xenium images are ambiguous.
    """
    root = normalize_dataset_root(path, context=ReaderErrorContext("xenium", "dataset root"), path_policy=path_policy)
    experiment = read_experiment(
        require_metadata_file(root, "experiment.xenium", context=ReaderErrorContext("xenium", "experiment.xenium"))
    )

    context, family = experiment.context, experiment.family
    # A cell_labels table target is validated to include the cell labels.
    labels = selection.cell_labels or selection.nucleus_labels
    uses_store = labels or selection.table or selection.cell_polygons or selection.nucleus_polygons
    cells_store = (
        require_metadata_file(root, "cells.zarr.zip", context=context("cells.zarr.zip (labels and their table link)"))
        if labels
        else optional_metadata_file(root, "cells.zarr.zip", context=context("cells.zarr.zip"))
        if uses_store
        else None
    )
    return XeniumLayout(
        root=root,
        experiment=experiment,
        cells_store=cells_store,
        cells=_tabular(root, "cells", cell_types(family), context("cells table"))
        if selection.table or selection.cell_circles
        else None,
        cell_boundaries=_tabular(root, "cell_boundaries", boundary_types(family), context("cell boundaries"))
        if selection.cell_polygons
        else None,
        nucleus_boundaries=_tabular(root, "nucleus_boundaries", boundary_types(family), context("nucleus boundaries"))
        if selection.nucleus_polygons
        else None,
        counts=_count_inputs(root, experiment, selection),
        focus=_morphology(root, experiment, "morphology_focus_filepath", "morphology focus image")
        if selection.morphology_focus
        else None,
        mip=_morphology(root, experiment, "morphology_mip_filepath", "maximum-intensity projection")
        if selection.morphology_mip
        else None,
        aligned=_aligned(root, experiment, selection.aligned_images) if selection.aligned_images is not None else (),
        analysis=_analysis(root, context("analysis")) if selection.analysis else None,
        metrics=optional_metadata_file(root, "metrics_summary.csv", context=context("metrics_summary.csv")),
        gene_panel=optional_metadata_file(root, "gene_panel.json", context=context("gene_panel.json")),
        protein_panel=optional_metadata_file(root, "protein_panel.json", context=context("protein_panel.json")),
    )
