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
from typing import TYPE_CHECKING, Literal

from spatialdata_io.experimental.pyxa._schemas import (
    CALIBRATION_TYPES,
    ID_TYPES,
    METADATA_TYPES,
    STUDIO_TYPES,
    TRANSCRIPT_TYPES,
    BoundarySource,
    bind_counts,
    bind_projected,
)
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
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
_MOSAIC = SourceIdentity("pyxa", "mosaic")
_MOSAIC_NAME = "mosaic_3d.ome.zarr"
_VERSIONED_NAME = re.compile(r"([a-z_]+)_(v[0-9]+)(\.csv|\.parquet)")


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
class RnaRegion:
    """One RNA revision with a single primary cell population."""

    format_version: str
    metadata: TabularSource
    expression: FullCounts | AxesOnly | None
    geometry: BoundarySource | None
    mosaic: MosaicSource | None


def _matches(entries: tuple[Path, ...], roles: dict[str, str]) -> dict[str, str]:
    """Match logical filenames before following staged symlinks."""
    versions: dict[str, str] = {}
    for entry in entries:
        match = _VERSIONED_NAME.fullmatch(entry.name)
        if match is None:
            continue
        role, version, suffix = match.groups()
        if roles.get(role) != suffix:
            continue
        if role in versions:
            message = (
                f"Expected one versioned artifact for the selected role. "
                f"Found competing artifacts {role}_{versions[role]}{suffix} and {entry.name}."
            )
            failure = ReaderFormatError(message)
            add_source_note(failure, SourceIdentity("pyxa", role), entry.parent)
            raise failure
        versions[role] = version
    return versions


@dataclass(frozen=True, slots=True)
class _RnaFiles:
    """Selected RNA artifacts from one export revision and location."""

    version: str
    files: Mapping[str, ArtifactFile]
    location: Literal["flat", "instrument"]


def _rna_files(
    root: DatasetRoot, entries: tuple[Path, ...], roles: dict[str, str], *, discover_all: bool
) -> _RnaFiles | None:
    """Choose one table root and require a common suffix across selected roles.

    Look for the selected roles at the root and under ``ag_output``.
    Mixing the two locations or multiple revision suffixes is ambiguous.
    Ignore revisions belonging only to unrequested products.
    """
    versions = _matches(entries, roles)
    tables = root.path
    instrument = root.path / "ag_output"
    if instrument in entries:
        with reading(_LAYOUT):
            nested = _matches(list_directory(root.directory(instrument)), roles)
        if nested and versions:
            message = "Expected one flat or instrument export. Found selected flat tables alongside ag_output tables."
            failure = ReaderFormatError(message)
            add_source_note(failure, _LAYOUT, root.path)
            raise failure
        if nested:
            versions = nested
            tables = instrument

    if discover_all:
        required = set(versions) | {"cell_metadata"}
        if "pyxa_studio" in roles:
            required.add("pyxa_studio")
        if required.intersection(("cell_assigned_gene", "pyxa_studio")):
            required.add("cell_by_gene")
        if required == {"cell_metadata"}:
            return None
        roles = {name: roles[name] for name in roles if name in required}

    if not versions:
        message = "Expected cell_metadata_v<digits>.csv. Found no selected RNA artifacts."
        failure = FileNotFoundError(errno.ENOENT, message, str(tables))
        add_source_note(failure, _LAYOUT, tables)
        raise failure
    if len(set(versions.values())) != 1:
        names = [f"{role}_{revision}{roles[role]}" for role, revision in versions.items()]
        message = f"Expected the same export profile for all selected artifacts. Found mixed versions in {names}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _LAYOUT, tables)
        raise failure

    version = next(iter(versions.values()))
    files = {role: root.file(tables / f"{role}_{version}{suffix}") for role, suffix in roles.items()}
    return _RnaFiles(version, files, "instrument" if tables == instrument else "flat")


def _mosaic_store(
    root: DatasetRoot,
    override: str | Path | None,
    entries: tuple[Path, ...],
    *,
    location: Literal["flat", "instrument"] | None,
    optional: bool = False,
) -> DatasetRoot | ArtifactFile | None:
    """Search both locations only when no RNA root fixes the layout.

    An override may name a ZIP file or an unpacked directory. A directory
    becomes the root for subsequent metadata and chunk access under the
    original path policy. A ZIP remains a single file for later range reads.
    """
    with reading(_MOSAIC, root.path):
        if override is not None:
            try:
                return root.caller_root(override)
            except NotADirectoryError:
                return root.caller_file(override)

        candidates = [] if location == "instrument" else list(entries)
        nested = root.path / "Region" / "mosaic"
        mosaic_directory = None
        if location == "instrument" and not optional:
            mosaic_directory = root.directory(nested)
        elif location != "flat" and nested.parent in entries:
            mosaic_directory = root.optional_directory(nested)
        if mosaic_directory is not None:
            candidates.extend(list_directory(mosaic_directory))

        matches = [entry for entry in candidates if entry.name in {_MOSAIC_NAME, _MOSAIC_NAME + ".zip"}]
        if len(matches) > 1:
            message = f"Expected one mosaic or an explicit mosaic_source. Found competing mosaics {matches}."
            raise ReaderFormatError(message)

        if optional and not matches:
            return None
        default_root = nested if location == "instrument" else root.path
        path = matches[0] if matches else default_root / _MOSAIC_NAME
        if path.name.endswith(".zip"):
            return root.file(path)
        return root.subroot(path)


def _roles(elements: frozenset[Element], *, analysis: bool) -> dict[str, str]:
    """Match only RNA roles that can contribute to the selected products."""
    roles = {"cell_metadata": ".csv"}
    if elements & {"cells", "transcripts"}:
        roles["cell_by_gene"] = ".csv"
    if "transcripts" in elements:
        roles["cell_assigned_gene"] = ".csv"
    if analysis:
        roles["pyxa_studio"] = ".csv"
    if elements & SEGMENTATION:
        roles["segmentation_geometries"] = ".parquet"
    return roles


def discover_layout(  # noqa: PLR0913 - explicit validated selections determine source requirements.
    path: str | Path,
    *,
    elements: frozenset[Element],
    discover_all: bool = False,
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
    with reading(_LAYOUT):
        root = DatasetRoot.open(path, path_policy=path_policy)
    image_only = elements == {"mosaic_image"}
    with reading(_LAYOUT):
        entries = () if image_only and mosaic_source is not None else list_directory(root.path)
    roles = _roles(elements, analysis=analysis)
    rna = None if image_only else _rna_files(root, entries, roles, discover_all=discover_all)

    mosaic = None
    if image_level is not None or label_level is not None:
        location = rna.location if rna is not None else None
        store = _mosaic_store(root, mosaic_source, entries, location=location, optional=discover_all)
        if store is not None:
            if discover_all and (rna is None or "segmentation_geometries" not in rna.files):
                label_level = None
            mosaic = MosaicSource(store, image_level, label_level)

    if rna is None:
        if mosaic is None:
            message = "Expected RNA products or a mosaic. Found no available elements."
            failure = ReaderFormatError(message)
            add_source_note(failure, _LAYOUT, root.path)
            raise failure
        return ImageOnly(mosaic)

    cells = "cell_by_gene" in rna.files if discover_all else "cells" in elements
    return _bind_region(rna, mosaic, cells=cells, analysis=analysis)


def _bind_region(rna: _RnaFiles, mosaic: MosaicSource | None, *, cells: bool, analysis: bool) -> RnaRegion:
    """Bind the minimal metadata and count projections for the resolved products."""
    version, files = rna.version, rna.files

    geometry = None
    if "segmentation_geometries" in files:
        geometry = BoundarySource(
            files["segmentation_geometries"], SourceIdentity("pyxa", "segmentation geometries", version)
        )

    # Segmentation needs coordinates for calibration. Transcript assignments
    # only need IDs. A cell table always takes the full annotation set.
    required = CALIBRATION_TYPES if geometry is not None else ID_TYPES
    projection = METADATA_TYPES if cells else required
    with reading(SourceIdentity("pyxa", "cell metadata", version), files["cell_metadata"]):
        metadata = bind_projected(files["cell_metadata"], projection)

    expression = None
    if cells or "cell_assigned_gene" in files:
        with reading(SourceIdentity("pyxa", "count matrix", version), files["cell_by_gene"]):
            counts = bind_counts(files["cell_by_gene"])
        studio = transcripts = None
        if cells and analysis:
            with reading(SourceIdentity("pyxa", "Studio annotations", version), files["pyxa_studio"]):
                studio = bind_projected(files["pyxa_studio"], STUDIO_TYPES)
        if "cell_assigned_gene" in files:
            with reading(SourceIdentity("pyxa", "transcripts", version), files["cell_assigned_gene"]):
                transcripts = bind_projected(files["cell_assigned_gene"], TRANSCRIPT_TYPES)
        if cells:
            expression = FullCounts(counts, studio, transcripts)
        elif transcripts is not None:
            expression = AxesOnly(counts, transcripts)

    return RnaRegion(version, metadata, expression, geometry, mosaic)
