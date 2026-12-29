"""Resolve one Seeker primary export and its requested analysis files.

The staged H5AD prefix identifies the sample and any selected reports.
These filenames do not establish a pipeline version.

References
----------
University of Minnesota Spatialomics Initiative, Curio Seeker deliverables.
https://spatialomics.umn.edu/analysis/data-deliverables
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, reading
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
    """Select by staged filename before resolving any symlink targets."""
    with reading(SourceIdentity("curio", "dataset layout")):
        root = DatasetRoot.open(path, path_policy=path_policy)
        entries = list_directory(root.path)

    with reading(SourceIdentity("curio", f"primary H5AD (*{_SUFFIX})")):
        primary = require_unique_path(
            (entry for entry in entries if entry.name.endswith(_SUFFIX)),
            search_path=root.path,
        )
    with reading(H5AD, primary):
        sample_id = primary.name.removesuffix(_SUFFIX)
        if not sample_id:
            message = f"Expected a nonempty sample prefix. Found {primary.name}."
            raise ReaderFormatError(message)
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
