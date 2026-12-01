"""Resolve the native Atera artifacts needed for one extracted ROI.

Discovery resolves references from the parsed ``experiment.spatial`` against
the ROI directory. It returns paths and calibration values for the requested
products. A selected morphology or segmentation grid needs XY spacing and
the volume also needs its Z step. Standalone expression and transcript reads
use their respective archives. A count request by feature ID can use the
optional CSC archive for contiguous column reads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths import normalize_dataset_root, optional_metadata_file, require_metadata_file
from spatialdata_io.readers.atera._metadata import read_manifest

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata_io.readers._utils.paths import ArtifactFile, DatasetRoot, PathPolicy
    from spatialdata_io.readers.atera._metadata import Manifest, ManifestSection
    from spatialdata_io.readers.atera._options import Products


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


def _require_file(root: DatasetRoot, manifest: Manifest, section: ManifestSection, key: str) -> ArtifactFile:
    reference, context = manifest.required_reference(section, key)
    return require_metadata_file(root, reference, context=context)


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
        if products.ids is not None and (optional := manifest.csc_reference()) is not None:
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
    )
