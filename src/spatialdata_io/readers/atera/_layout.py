"""Resolve the native Atera artifacts needed for one extracted ROI.

``experiment.spatial`` names the cell and transcript ZIPs, the primary
matrix, its optional CSC index, and the 2D and 3D OME entry files. Resolve
only selected manifest references, with paths contained in the ROI under
the strict policy. A selected native morphology grid uses the declared
XY spacing and the volume also uses its Z step. A feature-only projection
can select the CSC; cell queries use the primary CSR spans.

Optional post-run stains live beside the manifest. An alignment matrix
shares its TIFF's stem through ``he_image`` or ``if_image``. H&E keypoints
can use the same sample stem. The manifest's full-resolution
XY spacing applies regardless of which morphology levels are requested.
The immutable layout holds paths and calibration only. Archive metadata
and pixel payloads are owned by their element readers.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._utils._alignment import AlignedImage, AlignmentKeypoints, AlignmentPair
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths import (
    list_directory,
    normalize_dataset_root,
    optional_metadata_file,
    require_metadata_file,
)
from spatialdata_io.readers.atera._metadata import read_manifest
from spatialdata_io.readers.atera._schemas import CONTROL_FEATURE_TYPES

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata_io.readers._utils._alignment import HeAlignment, ImageAlignment
    from spatialdata_io.readers._utils.paths import ArtifactFile, DatasetRoot, PathPolicy
    from spatialdata_io.readers.atera._metadata import Manifest, ManifestSection
    from spatialdata_io.readers.atera._options import Products

_ALIGNED_SUFFIXES: tuple[tuple[str, Literal["he", "if"]], ...] = (
    ("he_image.ome.tif", "he"),
    ("if_image.ome.tif", "if"),
)


@dataclass(frozen=True, slots=True)
class Morphology:
    """One selected native OME series and its manifest calibration."""

    path: ArtifactFile
    level: int
    pixel_size: float
    z_step: float | None


@dataclass(frozen=True, slots=True)
class Segmentation:
    """Cells archive and the independent manifest calibration for its mask grid."""

    path: ArtifactFile
    pixel_size: float


@dataclass(frozen=True, slots=True)
class CountSource:
    """Authoritative annotation and count store, with optional column-oriented counts."""

    csr: ArtifactFile
    csc: ArtifactFile | None


@dataclass(frozen=True, slots=True)
class PostRunImages:
    """Discovered H&E/IF files and the full-resolution fixed DAPI pixel size."""

    images: tuple[AlignedImage, ...]
    pixel_size: float


@dataclass(frozen=True, slots=True)
class AteraLayout:
    """Closed manifest and selected native sources for one ROI."""

    root: DatasetRoot
    version: str
    analysis_version: str | None
    counts: CountSource | None
    cells: Segmentation | None
    transcripts: ArtifactFile | None
    morphology: Morphology | None
    volume: Morphology | None
    aligned: PostRunImages | None = None


def _require_file(root: DatasetRoot, manifest: Manifest, section: ManifestSection, key: str) -> ArtifactFile:
    """Resolve a required manifest reference with its field-specific error context."""
    reference, context = manifest.required_reference(section, key)
    return require_metadata_file(root, reference, context=context)


def _registration(
    root: DatasetRoot, image_name: str, suffix: str, *, mode: HeAlignment, context: ReaderErrorContext
) -> ImageAlignment | None:
    """Find a stain's alignment and matching H&E landmarks when supplied."""
    stem = image_name.removesuffix(".ome.tif")
    matrix = optional_metadata_file(root, stem + "alignment.csv", context=context) if mode == "auto" else None
    is_he = suffix == "he_image.ome.tif"
    if matrix is not None and not is_he:
        return matrix

    keypoint_context = replace(context, artifact="image alignment keypoints")
    full_name = stem + "_keypoints.csv"
    points = optional_metadata_file(root, full_name, context=keypoint_context)
    sample_name = image_name.removesuffix(suffix) + "keypoints.csv"
    if points is None and is_he:
        points = optional_metadata_file(root, sample_name, context=keypoint_context)
    if mode != "auto":
        if points is None:
            raise ReaderFormatError(
                context=keypoint_context,
                path=root.path / image_name,
                found="no matching H&E keypoints",
                expected=f"{full_name!r} or {sample_name!r} for he_alignment={mode!r}",
            )
        return AlignmentKeypoints(points, model=mode)
    if points is None:
        return matrix
    if matrix is not None:
        return AlignmentPair(matrix, points)
    return AlignmentKeypoints(points, model="affine" if is_he else "similarity")


def _post_run_images(root: DatasetRoot, manifest: Manifest, he_alignment: HeAlignment) -> PostRunImages | None:
    """Resolve at most one TIFF per stain and retain the reference DAPI spacing."""
    context = ReaderErrorContext("atera", "post-Atera images", manifest.version)
    entries = list_directory(root.path, context=context)
    images: list[AlignedImage] = []
    for suffix, kind in _ALIGNED_SUFFIXES:
        matches = [path for path in entries if path.name.endswith(suffix)]
        if len(matches) > 1:
            raise ReaderFormatError(
                context=context,
                path=root.path,
                found=repr([p.name for p in matches]),
                expected=f"at most one *{suffix}",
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
            alignment = _registration(
                root, match.name, suffix, mode=he_alignment if kind == "he" else "auto", context=context
            )
            images.append(AlignedImage(image, kind, alignment))
    return PostRunImages(tuple(images), manifest.spacing("pixel_size")) if images else None


def discover_layout(path: str | Path, products: Products, *, path_policy: PathPolicy) -> AteraLayout:
    """Read the manifest once and resolve only the requested products."""
    context = ReaderErrorContext("atera", "experiment.spatial")
    root = normalize_dataset_root(path, context=context, path_policy=path_policy)
    try:
        file = require_metadata_file(root, "experiment.spatial", context=context)
    except FileNotFoundError as error:
        if (root.path / "experiment.xenium").is_file():
            raise ReaderFormatError(
                context=context,
                path=root.path,
                expected="native experiment.spatial",
                found="a Xenium-format export (experiment.xenium)",
            ) from error
        raise
    manifest = read_manifest(file)

    counts = None
    if products.table:
        csr = _require_file(root, manifest, "explorer_files", "cell_feature_zarr_filepath")
        csc = None
        # Control-only projections use few columns; gene expression typically spans every column chunk.
        selects_controls = isinstance(products.types, tuple) and CONTROL_FEATURE_TYPES.issuperset(products.types)
        if (
            (products.ids is not None or selects_controls)
            and products.table_cell_ids is None
            and products.table_bbox is None
            and (optional := manifest.csc_reference()) is not None
        ):
            reference, reference_context = optional
            csc = optional_metadata_file(root, reference, context=reference_context)
        counts = CountSource(csr, csc)

    cells = image = volume = None
    if products.cells or products.morphology is not None or products.volume is not None:
        xy = manifest.spacing("pixel_size")
        if products.cells:
            cells = Segmentation(_require_file(root, manifest, "explorer_files", "cells_zarr_filepath"), xy)
        if products.morphology is not None:
            image = Morphology(
                _require_file(root, manifest, "images", "morphology_2d_filepath"), products.morphology, xy, None
            )
        if products.volume is not None:
            volume = Morphology(
                _require_file(root, manifest, "images", "morphology_3d_filepath"),
                products.volume,
                xy,
                manifest.spacing("z_step_size"),
            )

    return AteraLayout(
        root,
        manifest.version,
        manifest.analysis_version,
        counts,
        cells,
        _require_file(root, manifest, "explorer_files", "transcripts_zarr_filepath") if products.transcripts else None,
        image,
        volume,
        _post_run_images(root, manifest, products.aligned_images) if products.aligned_images is not None else None,
    )
