"""Resolve one Seeker primary export and its requested analysis files.

The sample directory contains one ``<sample>_anndata.h5ad``. Its logical
prefix identifies the companions even when files are staged via links.
The manual lists the files without an artifact-level version marker.
With analysis enabled, the reader requires all four reports with the same
prefix. Otherwise it leaves the reports unopened.

References
----------
Takara Bio USA, Cloud Analysis of Seeker and Trekker Data (050525), pp. 13-14.
https://knowledgebase.curiobioscience.com/wp-content/uploads/2025/05/Cloud-Analysis-of-Seeker-and-Trekker-Data-User-Manual-050525cb.pdf#page=13
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, DatasetRoot
from spatialdata_io.readers._utils.paths.discovery import list_directory, require_unique_path

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata_io.readers._utils.paths.artifacts import PathPolicy

H5AD = SourceIdentity("curio", "primary H5AD")
CLUSTERS = SourceIdentity("curio", "cluster assignments")
METRICS = SourceIdentity("curio", "metrics")
CLUSTER_FEATURES = SourceIdentity("curio", "cluster features")
MORAN = SourceIdentity("curio", "Moran features")
_SUFFIX = "_anndata.h5ad"


@dataclass(frozen=True, slots=True)
class AnalysisFiles:
    """The four reports from the selected sample."""

    clusters: ArtifactFile
    metrics: ArtifactFile
    cluster_features: ArtifactFile
    moran: ArtifactFile


@dataclass(frozen=True, slots=True)
class CurioLayout:
    """Validated sources with the sample identity from the staged filename."""

    root: DatasetRoot
    sample_id: str
    h5ad: ArtifactFile
    analysis: AnalysisFiles | None


def discover_layout(path: str | Path, *, analysis: bool, path_policy: PathPolicy) -> CurioLayout:
    """Resolve the primary file once and only inspect companions when requested.

    Use the staged H5AD filename to identify the sample. With analysis
    enabled, all four reports must share that prefix even when their
    symlinks point to differently named targets.
    """
    context = SourceIdentity("curio", "dataset layout")
    with reading(context):
        root = DatasetRoot.open(path, path_policy=path_policy)
        entries = list_directory(root.path)

    with reading(SourceIdentity("curio", f"primary H5AD (*{_SUFFIX})")):
        primary = require_unique_path(
            (entry for entry in entries if entry.name.endswith(_SUFFIX)),
            search_path=root.path,
        )
    sample_id = primary.name.removesuffix(_SUFFIX)
    if not sample_id:
        message = f"Expected a nonempty sample prefix. Found {primary.name}."
        failure = ReaderFormatError(message)
        add_source_note(failure, context, primary)
        raise failure
    with reading(H5AD):
        h5ad = root.file(primary)

    reports = None
    if analysis:
        with reading(SourceIdentity("curio", "analysis reports")):
            reports = AnalysisFiles(
                clusters=root.file(f"{sample_id}_cluster_assignment.txt"),
                metrics=root.file(f"{sample_id}_Metrics.csv"),
                cluster_features=root.file(f"{sample_id}_variable_features_clusters.txt"),
                moran=root.file(f"{sample_id}_variable_features_spatial_moransi.txt"),
            )
    return CurioLayout(root, sample_id, h5ad, reports)
