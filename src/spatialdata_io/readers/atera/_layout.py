"""Resolve the native Atera artifacts needed for one extracted ROI.

``experiment.spatial`` names the cell and transcript ZIPs, the primary matrix,
its optional CSC index, and the 2D and 3D OME entry files. Resolve only
selected manifest references, with paths contained in the ROI under the strict
policy. A selected native morphology grid uses the declared XY spacing and the
volume also uses its Z step. A feature-only projection can select the CSC.
Cell queries use the primary CSR spans.

Require one sibling TIFF per selected post-run stain. An alignment matrix
shares its TIFF's stem through ``he_image`` or ``if_image``. H&E keypoints can
use the image stem or the sample stem. Reject competing landmark files. In
auto mode an exported matrix takes precedence over a fit. The manifest's
full-resolution XY spacing applies regardless of which morphology levels are
requested. The layout records selected sources, queries, versions and calibration.
It contains no open archives or pixel arrays.

References
----------
- `10x Genomics, Atera output bundle
  <https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/analysis/output-understanding-outputs>`_
- `10x Genomics, Atera experiment file metadata and versions
  <https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/advanced/experiment-file>`_
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._explorer.alignment import AlignedImage, AlignmentKeypoints, AlignmentPair
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.paths.artifacts import DatasetRoot
from spatialdata_io.readers._utils.paths.discovery import list_directory
from spatialdata_io.readers.atera._metadata import read_manifest
from spatialdata_io.readers.atera._schemas import CONTROL_FEATURE_TYPES

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata_io.readers._explorer.alignment import HeAlignment, ImageAlignment
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, PathPolicy
    from spatialdata_io.readers.atera._metadata import Manifest, ManifestSection


Element = Literal[
    "table",
    "cell_labels",
    "nucleus_labels",
    "cell_boundaries",
    "nucleus_boundaries",
    "transcripts",
    "morphology_focus",
    "morphology_3d",
    "he_image",
    "if_image",
]
type TableTarget = Literal["cell_labels", "cell_boundaries"]
type Box = tuple[float, float, float, float]
DEFAULT_ELEMENTS: frozenset[Element] = frozenset(("morphology_focus", "cell_labels"))
BOUNDARIES: frozenset[Element] = frozenset(("cell_boundaries", "nucleus_boundaries"))
MASKS: frozenset[Element] = frozenset(("cell_labels", "nucleus_labels"))
SEGMENTATION = MASKS | BOUNDARIES
RASTERS = MASKS | {"morphology_focus", "morphology_3d", "he_image", "if_image"}


@dataclass(frozen=True, slots=True)
class GriddedCellSelection:
    """Native detail level and optional physical window for cell outlines."""

    level: int
    bbox: Box | None


@dataclass(frozen=True, slots=True)
class TableQuery:
    """Validated row and feature projections and the target that can restrict rows."""

    target: TableTarget | None
    cell_ids: tuple[int, ...] | None = None
    bbox: Box | None = None
    feature_types: tuple[str, ...] | Literal["all"] | None = None
    feature_ids: tuple[str, ...] | None = None

    def use_csc(self, grid: GriddedCellSelection | None) -> bool:
        """Allow CSC for feature IDs or control types when no row filter is requested.

        A boundary window filters expression only if the table targets
        those boundaries. Other boundary selections leave the row query unchanged.
        """
        if self.cell_ids is not None or self.bbox is not None:
            return False
        if self.target == "cell_boundaries" and grid is not None and grid.bbox is not None:
            return False
        return self.feature_ids is not None or (
            isinstance(self.feature_types, tuple) and CONTROL_FEATURE_TYPES.issuperset(self.feature_types)
        )


_ALIGNED_SUFFIXES: tuple[tuple[str, Literal["he", "if"]], ...] = (
    ("he_image.ome.tif", "he"),
    ("if_image.ome.tif", "if"),
)


@dataclass(frozen=True, slots=True)
class Morphology:
    """One selected native OME series and its stored XY level."""

    path: ArtifactFile
    level: int


@dataclass(frozen=True, slots=True)
class Volume(Morphology):
    """Native stain stack retaining all Z planes at the declared interval."""

    z_step: float


@dataclass(frozen=True, slots=True)
class CellSource:
    """One cells archive and the outputs that need it.

    A table box alone needs the identity axis and physical boxes. Only
    masks and outlines depend on grid calibration. In discovery mode,
    the archive determines which of those layers are present. When a
    table or transcripts share the segmentation, they need its complete
    cell ID axis even if the only requested layer is a mask.
    """

    path: ArtifactFile
    layers: frozenset[Element]
    shared_ids: bool
    grid: GriddedCellSelection | None = None
    discover_all: bool = False


@dataclass(frozen=True, slots=True)
class CountSource:
    """Authoritative annotation and count store, with optional column-oriented counts."""

    csr: ArtifactFile
    csc: ArtifactFile | None
    query: TableQuery


@dataclass(frozen=True, slots=True)
class AteraLayout:
    """Manifest versions and selected artifact, calibration and query details for one ROI."""

    root: DatasetRoot
    version: str
    analysis_version: str | None
    counts: CountSource | None
    cells: CellSource | None
    transcripts: ArtifactFile | None
    morphology: Morphology | None
    volume: Volume | None
    aligned: tuple[AlignedImage, ...]
    pixel_size: float | None


def _require_file(root: DatasetRoot, manifest: Manifest, section: ManifestSection, key: str) -> ArtifactFile:
    """Resolve a required manifest reference with its field-specific error context."""
    reference, context = manifest.required_reference(section, key)
    with reading(context):
        return root.file(reference)


def _registration(
    root: DatasetRoot, image_name: str, suffix: str, *, mode: HeAlignment, context: SourceIdentity
) -> ImageAlignment | None:
    """Find a stain's alignment and matching H&E landmarks when supplied.

    In automatic mode retain both H&E inputs for a residual check.
    An explicit fit bypasses the matrix and requires a unique landmark
    file. With no registration, the image keeps its own pixel frame.
    """
    stem = image_name.removesuffix(".ome.tif")
    with reading(context):
        matrix = root.optional_file(stem + "alignment.csv") if mode == "auto" else None
    is_he = suffix == "he_image.ome.tif"
    if matrix is not None and not is_he:
        return matrix

    keypoint_context = replace(context, artifact="image alignment keypoints")
    full_name = stem + "_keypoints.csv"
    with reading(keypoint_context):
        points = root.optional_file(full_name)
    sample_name = image_name.removesuffix(suffix) + "keypoints.csv"
    if is_he:
        with reading(keypoint_context):
            sample = root.optional_file(sample_name)
        if points is not None and sample is not None:
            message = f"Expected one H&E keypoint file. Found {full_name} and {sample_name}."
            failure = ReaderFormatError(message)
            add_source_note(failure, keypoint_context, root.path)
            raise failure
        points = points or sample

    if mode != "auto":
        if points is None:
            message = (
                f"Expected {full_name!r} or {sample_name!r} for he_alignment={mode!r}. Found no matching H&E keypoints."
            )
            failure = ReaderFormatError(message)
            add_source_note(failure, keypoint_context, root.path / image_name)
            raise failure
        return AlignmentKeypoints(points, model=mode)
    if points is None:
        return matrix
    if matrix is not None:
        return AlignmentPair(matrix, points)
    return AlignmentKeypoints(points, automatic=True)


def _post_run_images(
    root: DatasetRoot, version: str, selected: frozenset[Element], mode: HeAlignment, *, optional: bool
) -> tuple[AlignedImage, ...]:
    """Pair only requested stains in the logical ROI directory."""
    if selected.isdisjoint(("he_image", "if_image")):
        return ()
    context = SourceIdentity("atera", "post-Atera images", version)
    with reading(context, root.path):
        entries = list_directory(root.path)
    images: list[AlignedImage] = []
    for suffix, kind in _ALIGNED_SUFFIXES:
        if f"{kind}_image" not in selected:
            continue
        with reading(context, root.path):
            matches = [path for path in entries if path.name.endswith(suffix)]
            if not matches and optional and (kind != "he" or mode == "auto"):
                continue
            if len(matches) != 1:
                message = f"Expected exactly one *{suffix}. Found {[p.name for p in matches]!r}."
                raise ReaderFormatError(message)
            path = matches[0]
            file = root.file(path)
        alignment = _registration(root, path.name, suffix, mode=mode if kind == "he" else "auto", context=context)
        images.append(AlignedImage(file, kind, alignment))
    return tuple(images)


def _available(
    manifest: Manifest, table: TableQuery | None, grid: GriddedCellSelection | None, focus_level: int, volume_level: int
) -> tuple[frozenset[Element], TableQuery | None]:
    """Resolve declared roles and any additional requirements of explicit queries."""
    products: set[Element] = {"he_image", "if_image"}
    if manifest.declares("images", "morphology_2d_filepath") or focus_level:
        products.add("morphology_focus")
    if manifest.declares("images", "morphology_3d_filepath") or volume_level:
        products.add("morphology_3d")

    if manifest.declares("explorer_files", "transcripts_zarr_filepath"):
        products.add("transcripts")
    if manifest.declares("explorer_files", "cells_zarr_filepath") or grid is not None:
        products.update(SEGMENTATION)

    if manifest.declares("explorer_files", "cell_feature_zarr_filepath"):
        products.add("table")
        if table is not None and table.target is not None:
            products.add(table.target)
    elif table == TableQuery("cell_labels"):
        table = None
    else:
        message = "Row or feature selection and nondefault table_target require table."
        raise ValueError(message)

    return frozenset(products), table


def discover_layout(  # noqa: PLR0913 - Each selection affects a distinct artifact.
    path: str | Path,
    selected: frozenset[Element] | Literal["all"],
    *,
    table: TableQuery | None = None,
    grid: GriddedCellSelection | None = None,
    he_alignment: HeAlignment = "auto",
    focus_level: int = 0,
    volume_level: int = 0,
    path_policy: PathPolicy = "strict",
) -> AteraLayout:
    """Resolve the selected files, identity dependencies and applicable calibration once.

    An unlinked table can use the cell archive solely for a bounding-box
    query. A segmentation needs mask calibration. Consider the optional
    column-oriented matrix only for eligible feature projections.
    """
    context = SourceIdentity("atera", "experiment.spatial")
    with reading(context):
        root = DatasetRoot.open(path, path_policy=path_policy)
    try:
        with reading(context):
            file = root.file("experiment.spatial")
    except FileNotFoundError as error:
        if (root.path / "experiment.xenium").is_file():
            message = "Expected native experiment.spatial. Found a Xenium-format export (experiment.xenium)."
            failure = ReaderFormatError(message)
            add_source_note(failure, context, root.path)
            raise failure from error
        raise
    manifest = read_manifest(file)
    discover_all = selected == "all"
    if discover_all:
        selected, table = _available(manifest, table, grid, focus_level, volume_level)

    counts = None
    if table is not None:
        csr = _require_file(root, manifest, "explorer_files", "cell_feature_zarr_filepath")
        csc = None
        if table.use_csc(grid) and (ref := manifest.csc_reference()) is not None:
            reference, identity = ref
            with reading(identity):
                csc = root.optional_file(reference)
        counts = CountSource(csr, csc, table)

    layers = selected & SEGMENTATION
    cells = None
    if layers or (table is not None and table.bbox is not None):
        archive = _require_file(root, manifest, "explorer_files", "cells_zarr_filepath")
        cells = CellSource(
            archive,
            layers,
            shared_ids=table is not None or "transcripts" in selected,
            grid=grid,
            discover_all=discover_all,
        )

    focus = None
    if "morphology_focus" in selected:
        focus = Morphology(_require_file(root, manifest, "images", "morphology_2d_filepath"), focus_level)

    volume = None
    if "morphology_3d" in selected:
        volume = Volume(
            _require_file(root, manifest, "images", "morphology_3d_filepath"),
            volume_level,
            manifest.spacing("z_step_size"),
        )

    transcripts = None
    if "transcripts" in selected:
        transcripts = _require_file(root, manifest, "explorer_files", "transcripts_zarr_filepath")
    aligned = _post_run_images(root, manifest.version, selected, he_alignment, optional=discover_all)

    # All registrations use the same full-resolution XY pitch. Box-only queries
    # already have physical coordinates, and unregistered stains stay in pixels.
    needs_pitch = layers or focus or volume or any(image.alignment is not None for image in aligned)
    return AteraLayout(
        root=root,
        version=manifest.version,
        analysis_version=manifest.analysis_version,
        counts=counts,
        cells=cells,
        transcripts=transcripts,
        morphology=focus,
        volume=volume,
        aligned=aligned,
        pixel_size=manifest.pixel_size() if needs_pitch else None,
    )
