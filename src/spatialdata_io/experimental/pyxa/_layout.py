"""Resolve the selected Pyxa export roles and bind their Arrow projections.

Flat exports keep every artifact beside the mosaic. Instrument exports keep
RNA under ``ag_output/`` and the mosaic under ``Region/mosaic/``. Only selected RNA
filenames establish the revision. An image needs neither RNA nor a revision.
A directory mosaic has its own containment root for metadata and lazy chunks.

References
----------
https://huggingface.co/datasets/Stellaromics/demo
"""

from __future__ import annotations

import errno
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, get_args

from spatialdata_io.experimental.pyxa._schemas import (
    CALIBRATION_TYPES,
    ID_TYPES,
    METADATA_TYPES,
    STUDIO_TYPES,
    TRANSCRIPT_TYPES,
    bind_counts,
    bind_projected,
)
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, reading
from spatialdata_io.readers._utils.paths.artifacts import DatasetRoot
from spatialdata_io.readers._utils.paths.discovery import list_directory

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from spatialdata_io.experimental.pyxa._schemas import TabularSource
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, PathPolicy

Element = Literal["cells", "transcripts", "cell_boundaries", "cell_footprints", "mosaic_image", "cell_labels"]
SEGMENTATION = frozenset({"cell_boundaries", "cell_footprints", "cell_labels"})
_LAYOUT = SourceIdentity("pyxa", "region layout")
MOSAIC_CONTEXT = SourceIdentity("pyxa", "mosaic")
_MOSAIC_NAME = "mosaic_3d.ome.zarr"
_REVISION = re.compile(r"v[0-9]+")
# Logical RNA and mosaic directories are paired even when either is a staged link.
_EXPORT_DIRS = ((".", "."), ("ag_output", "Region/mosaic"))


@dataclass(frozen=True, slots=True)
class MosaicSource:
    """One validated store and the selected native levels."""

    store: DatasetRoot | ArtifactFile
    image_level: int | None
    label_level: int | None

    @property
    def path(self) -> Path:
        """Return the store path for diagnostics."""
        return self.store.path if isinstance(self.store, DatasetRoot) else self.store


@dataclass(frozen=True, slots=True)
class ImageOnly:
    """An independent image without an RNA export."""

    mosaic: MosaicSource


@dataclass(frozen=True, slots=True)
class FullCounts:
    """Expression and any additional sources referencing the same cells."""

    counts: TabularSource
    studio: TabularSource | None
    transcripts: TabularSource | None


@dataclass(frozen=True, slots=True)
class AxesOnly:
    """Molecule assignments validated against count IDs and the feature panel."""

    counts: TabularSource
    transcripts: TabularSource


@dataclass(frozen=True, slots=True)
class SegmentationSource:
    """One plane scan with optional boundary annotations and footprint unions."""

    path: ArtifactFile
    planes: bool
    footprints: bool


@dataclass(frozen=True, slots=True)
class RnaRegion:
    """One RNA revision with a single primary cell population."""

    format_version: str
    metadata: TabularSource
    expression: FullCounts | AxesOnly | None
    geometry: SegmentationSource | None
    mosaic: MosaicSource | None


def _entries_at(root: DatasetRoot, entries: tuple[Path, ...], directory: Path, *, required: bool) -> tuple[Path, ...]:
    """Reuse the root listing and distinguish absent optional parents from broken links."""
    if directory == root.path:
        return entries
    if required:
        return list_directory(root.directory(directory))

    parent = root.path
    for part in directory.relative_to(root.path).parts:
        child = root.optional_directory(parent / part)
        if child is None:
            return ()
        parent = child
    return list_directory(parent)


def _matches(entries: tuple[Path, ...], roles: dict[str, str]) -> dict[str, str]:
    """Match logical filenames before following staged symlinks."""
    versions: dict[str, str] = {}
    for entry in entries:
        role, _, version = entry.stem.rpartition("_")
        if roles.get(role) != entry.suffix or not _REVISION.fullmatch(version):
            continue
        if role in versions:
            message = (
                f"Expected one versioned artifact for the selected role. "
                f"Found competing artifacts {role}_{versions[role]}{entry.suffix} and {entry.name}."
            )
            with reading(SourceIdentity("pyxa", role), entry.parent):
                raise ReaderFormatError(message)
        versions[role] = version
    return versions


@dataclass(frozen=True, slots=True)
class _RnaFiles:
    """Selected RNA artifacts from one export revision and location."""

    version: str
    files: Mapping[str, ArtifactFile]
    mosaic_parent: Path


def _rna_files(
    root: DatasetRoot, entries: tuple[Path, ...], roles: dict[str, str], *, discover_all: bool
) -> _RnaFiles | None:
    """Choose one table root and require a common suffix across selected roles.

    Look for the selected roles at the root and under ``ag_output``.
    Mixing the two locations or multiple revision suffixes is ambiguous.
    Ignore revisions belonging only to unrequested products.
    """
    versions: dict[str, str] = {}
    tables = mosaic_parent = root.path
    for table_dir, mosaic_dir in _EXPORT_DIRS:
        parent = root.path / table_dir
        with reading(_LAYOUT):
            candidates = _entries_at(root, entries, parent, required=False)
        matches = _matches(candidates, roles)
        if matches and versions:
            with reading(_LAYOUT, root.path):
                message = "Expected one export. Found selected flat tables alongside ag_output tables."
                raise ReaderFormatError(message)
        if matches:
            versions, tables, mosaic_parent = matches, parent, root.path / mosaic_dir

    if discover_all:
        # A present product requires the same companions as an explicit request.
        roles = _roles(
            cells="cell_by_gene" in versions,
            transcripts="cell_assigned_gene" in versions,
            segmentation="segmentation_geometries" in versions,
            analysis="pyxa_studio" in roles,
        )
        if not roles:
            return None

    with reading(_LAYOUT, tables):
        if not versions:
            message = "Expected cell_metadata_v<digits>.csv. Found no selected RNA artifacts."
            raise FileNotFoundError(errno.ENOENT, message, str(tables))
        if len(set(versions.values())) != 1:
            names = [f"{role}_{revision}{roles[role]}" for role, revision in versions.items()]
            message = f"Expected the same export profile for all selected artifacts. Found mixed versions in {names}."
            raise ReaderFormatError(message)

    version = next(iter(versions.values()))
    with reading(SourceIdentity("pyxa", "RNA tables", version)):
        files = {role: root.file(tables / f"{role}_{version}{suffix}") for role, suffix in roles.items()}
    return _RnaFiles(version, files, mosaic_parent)


def _mosaic_store(
    root: DatasetRoot,
    override: str | Path | None,
    entries: tuple[Path, ...],
    *,
    parents: tuple[Path, ...],
    optional: bool = False,
) -> DatasetRoot | ArtifactFile | None:
    """Search both locations only when no RNA root fixes the layout.

    An override may name a ZIP file or an unpacked directory. A directory
    becomes the root for subsequent metadata and chunk access under the
    original path policy. A ZIP remains a single file for later range reads.
    """
    with reading(MOSAIC_CONTEXT, root.path):
        if override is not None:
            try:
                return root.caller_root(override)
            except NotADirectoryError:
                return root.caller_file(override)

        matches = [
            entry
            for parent in parents
            for entry in _entries_at(root, entries, parent, required=len(parents) == 1 and not optional)
            if entry.name in {_MOSAIC_NAME, _MOSAIC_NAME + ".zip"}
        ]
        if len(matches) > 1:
            message = f"Expected one mosaic or an explicit mosaic_source. Found competing mosaics {matches}."
            raise ReaderFormatError(message)

        if optional and not matches:
            return None
        path = matches[0] if matches else parents[0] / _MOSAIC_NAME
        if path.name.endswith(".zip"):
            return root.file(path)
        return root.subroot(path)


def _roles(*, cells: bool, transcripts: bool, segmentation: bool, analysis: bool) -> dict[str, str]:
    """Require metadata for any RNA product and a count panel for every expression consumer."""
    if not (cells or transcripts or segmentation or analysis):
        return {}
    roles = {"cell_metadata": ".csv"}
    if cells or transcripts or analysis:
        roles["cell_by_gene"] = ".csv"
    if transcripts:
        roles["cell_assigned_gene"] = ".csv"
    if analysis:
        roles["pyxa_studio"] = ".csv"
    if segmentation:
        roles["segmentation_geometries"] = ".parquet"
    return roles


def discover_layout(  # noqa: PLR0913 - explicit validated selections determine source requirements.
    path: str | Path,
    *,
    elements: frozenset[Element] | Literal["all"],
    analysis: bool,
    mosaic_source: str | Path | None,
    image_level: int | None,
    label_level: int | None,
    path_policy: PathPolicy,
) -> ImageOnly | RnaRegion:
    """Match one RNA revision and project only the fields needed by the selected outputs.

    An image alone needs no RNA revision. Other reads identify a single
    table root. Metadata supplies IDs for transcripts, paired coordinates
    for segmentation calibration and the complete annotation set for cells.
    """
    discover_all = elements == "all"
    selected: frozenset[Element] = frozenset(get_args(Element)) if discover_all else elements
    roles = _roles(
        cells="cells" in selected,
        transcripts="transcripts" in selected,
        segmentation=bool(selected & SEGMENTATION),
        analysis=analysis,
    )
    with reading(_LAYOUT):
        root = DatasetRoot.open(path, path_policy=path_policy)
        entries = list_directory(root.path) if roles or mosaic_source is None else ()

    rna = _rna_files(root, entries, roles, discover_all=discover_all) if roles else None

    mosaic = None
    if selected & {"mosaic_image", "cell_labels"}:
        parents = (rna.mosaic_parent,) if rna else tuple(root.path / folder for _, folder in _EXPORT_DIRS)
        store = _mosaic_store(root, mosaic_source, entries, parents=parents, optional=discover_all)
        if store is not None:
            labels = "cell_labels" in selected and rna is not None and "segmentation_geometries" in rna.files
            mosaic = MosaicSource(
                store,
                image_level=(image_level or 0) if "mosaic_image" in selected else None,
                label_level=(label_level or 0) if labels else None,
            )

    if rna is not None:
        return _bind_region(rna, mosaic, selected)
    if mosaic is None:
        with reading(_LAYOUT, root.path):
            message = "Expected RNA products or a mosaic. Found no available elements."
            raise ReaderFormatError(message)
    return ImageOnly(mosaic)


def _bind_region(rna: _RnaFiles, mosaic: MosaicSource | None, selected: frozenset[Element]) -> RnaRegion:
    """Bind the minimal metadata and count projections for the resolved products."""
    version, files = rna.version, rna.files
    geometry = None
    if path := files.get("segmentation_geometries"):
        geometry = SegmentationSource(
            path, planes="cell_boundaries" in selected, footprints="cell_footprints" in selected
        )

    # Segmentation needs coordinates for calibration. Transcript assignments need only IDs.
    cells = "cells" in selected and "cell_by_gene" in files
    projection = CALIBRATION_TYPES if geometry is not None else ID_TYPES
    with reading(SourceIdentity("pyxa", "cell metadata", version), files["cell_metadata"]):
        metadata = bind_projected(files["cell_metadata"], METADATA_TYPES if cells else projection)

    expression = None
    if path := files.get("cell_by_gene"):
        with reading(SourceIdentity("pyxa", "count matrix", version), path):
            counts = bind_counts(path)
        studio = transcripts = None
        if path := files.get("pyxa_studio"):
            with reading(SourceIdentity("pyxa", "Studio annotations", version), path):
                studio = bind_projected(path, STUDIO_TYPES)
        if path := files.get("cell_assigned_gene"):
            with reading(SourceIdentity("pyxa", "transcripts", version), path):
                transcripts = bind_projected(path, TRANSCRIPT_TYPES)
        if cells:
            expression = FullCounts(counts, studio, transcripts)
        elif transcripts is not None:
            expression = AxesOnly(counts, transcripts)

    return RnaRegion(version, metadata, expression, geometry, mosaic)
