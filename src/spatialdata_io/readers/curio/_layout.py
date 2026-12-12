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

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, DatasetRoot
from spatialdata_io.readers._utils.paths.discovery import list_directory, require_unique_path

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata_io.readers._utils.paths.artifacts import PathPolicy

H5AD = ReaderErrorContext("curio", "primary H5AD")
CLUSTERS = ReaderErrorContext("curio", "cluster assignments")
METRICS = ReaderErrorContext("curio", "metrics")
CLUSTER_FEATURES = ReaderErrorContext("curio", "cluster features")
MORAN = ReaderErrorContext("curio", "Moran features")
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
    context = ReaderErrorContext("curio", "dataset layout")
    root = DatasetRoot.open(path, context=context, path_policy=path_policy)
    entries = list_directory(root.path, context=context)

    primary = require_unique_path(
        (entry for entry in entries if entry.name.endswith(_SUFFIX)),
        context=ReaderErrorContext("curio", f"primary H5AD (*{_SUFFIX})"),
        search_path=root.path,
    )
    sample_id = primary.name.removesuffix(_SUFFIX)
    if not sample_id:
        raise ReaderFormatError(context=context, path=primary, found=primary.name, expected="a nonempty sample prefix")
    h5ad = root.file(primary, context=H5AD)

    reports = None
    if analysis:
        reports = AnalysisFiles(
            clusters=root.file(f"{sample_id}_cluster_assignment.txt", context=CLUSTERS),
            metrics=root.file(f"{sample_id}_Metrics.csv", context=METRICS),
            cluster_features=root.file(f"{sample_id}_variable_features_clusters.txt", context=CLUSTER_FEATURES),
            moran=root.file(f"{sample_id}_variable_features_spatial_moransi.txt", context=MORAN),
        )
    return CurioLayout(root, sample_id, h5ad, reports)
