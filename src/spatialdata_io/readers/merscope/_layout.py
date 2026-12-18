"""Discover the artifacts of one MERSCOPE region and an optional VPT analysis.

The resolved instrument region supplies acquisition identity, mosaic TIFFs
and calibration. An explicit VPT directory replaces the cell sources. Both
roots use the same path policy. A VPT reanalysis can have a different
segmentation and feature vocabulary. Only an absent reassignment file
permits fallback to instrument events and their own count header.

Discovery resolves selected files without opening payloads. Logical names
identify segmentation methods even when files are staged via symlinks.
The filenames do not establish an instrument or software release.

References
----------
https://vizgen.github.io/vizgen-postprocessing/analysis_vignettes/segmentation_heart_dataset_cellpose2.html
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.paths.artifacts import (
    ArtifactFile,
    DatasetRoot,
)
from spatialdata_io.readers._utils.paths.discovery import list_directory, require_unique_path
from spatialdata_io.readers.merscope._schemas import BOUNDARIES, COUNTS, METADATA, TRANSCRIPTS

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers._utils.paths.artifacts import PathPolicy

_MOSAIC_NAME = re.compile(r"mosaic_(?P<stain>.+)_z(?P<z>[0-9]+)\.tif")
_TRANSFORM_FILE = "images/micron_to_mosaic_pixel_transform.csv"
_SEGMENTATIONS = ("cellpose", "cellpose2", "watershed")
_ROOT_CONTEXT = SourceIdentity("merscope", "region root")
_VPT_CONTEXT = SourceIdentity("merscope", "VPT directory")
_CHANNEL_CONTEXT = SourceIdentity("merscope", "mosaic channel")
_COUNTS_CONTEXT = SourceIdentity("merscope", COUNTS)
_TRANSCRIPT_CONTEXT = SourceIdentity("merscope", TRANSCRIPTS)
_BOUNDARY_CONTEXT = SourceIdentity("merscope", BOUNDARIES)
_MOSAIC_CONTEXT = SourceIdentity("merscope", "mosaic image grid")


Element = Literal["table", "cell_boundaries", "cell_boundary_slices", "transcripts", "mosaics"]


@dataclass(frozen=True, slots=True)
class Acquisition:
    """Independent sample identifiers from caller overrides or the canonical instrument root."""

    slide_id: str | None
    region_id: str | None

    @property
    def dataset_id(self) -> str | None:
        """Return a descriptive label when both components are available."""
        if self.slide_id is None or self.region_id is None:
            return None
        return f"{self.slide_id}_{self.region_id}"


@dataclass(frozen=True, slots=True)
class BoundarySource:
    """One segmentation for all-plane footprints, selected slices or both."""

    path: ArtifactFile
    segmentation: str
    footprints: bool
    layers: tuple[int, ...] | None


@dataclass(frozen=True, slots=True)
class TableFiles:
    """Counts and the cell annotations of the same population."""

    counts: ArtifactFile
    metadata: ArtifactFile


@dataclass(frozen=True, slots=True)
class TranscriptSource:
    """Events paired with their own count vocabulary and segmentation identity."""

    path: ArtifactFile
    vocabulary: ArtifactFile
    assignment: Literal["current", "original"]


@dataclass(frozen=True, slots=True)
class MosaicChannel:
    """One stain's single-plane TIFF."""

    stain: str
    path: ArtifactFile


@dataclass(frozen=True, slots=True)
class MosaicLayer:
    """One z plane with its stains in lexical order."""

    z: int
    channels: tuple[MosaicChannel, ...]


@dataclass(frozen=True, slots=True)
class Mosaics:
    """Selected mosaic planes and the optional micron-to-mosaic calibration beside them."""

    layers: tuple[MosaicLayer, ...]
    transform: ArtifactFile | None


@dataclass(frozen=True, slots=True)
class MerscopeLayout:
    """Artifacts of the selected products from the instrument or a VPT analysis."""

    root: DatasetRoot
    acquisition: Acquisition
    analysis: Literal["instrument", "vpt"]
    tables: TableFiles | None
    images: Mosaics | None
    boundaries: BoundarySource | None
    transcripts: TranscriptSource | None

    def metadata(self) -> dict[str, JsonValue]:
        """Publish only acquisition labels and the logical origins of selected products."""
        fields: dict[str, JsonValue] = {"analysis": self.analysis}
        if self.acquisition.slide_id is not None:
            fields["slide_id"] = self.acquisition.slide_id
        if self.acquisition.region_id is not None:
            fields["region_id"] = self.acquisition.region_id
        if self.acquisition.dataset_id is not None:
            fields["dataset_id"] = self.acquisition.dataset_id
        if self.boundaries is not None:
            fields["segmentation"] = self.boundaries.segmentation
        if self.transcripts is not None:
            fields["event_origin"] = "instrument" if self.transcripts.assignment == "original" else self.analysis
        return fields


def _vpt_boundaries(analysis: DatasetRoot) -> tuple[ArtifactFile, str]:
    """Preserve the logical segmentation method even for staged files."""
    candidates = [
        (candidate, kind)
        for kind in _SEGMENTATIONS
        if (candidate := analysis.optional_file(f"{kind}_micron_space.parquet")) is not None
    ]
    require_unique_path([path for path, _ in candidates], search_path=analysis.path)
    return candidates[0]


def _mosaics(
    root: DatasetRoot, z_layers: tuple[int, ...] | None, stains: frozenset[str] | None, *, optional: bool
) -> Mosaics | None:
    """Require one file per selected stain and numeric plane, sorting stains lexically.

    A plane number identifies the same plane regardless of zero padding.
    With no stain selection, every chosen plane must supply the union
    of available stains. A caller can specify plane order independently
    of channel order.
    """
    with reading(SourceIdentity("merscope", "images")):
        directory = root.directory("images")
    files: dict[tuple[str, int], ArtifactFile] = {}
    available_layers: set[int] = set()

    with reading(_MOSAIC_CONTEXT, directory):
        entries = list_directory(directory)
    for entry in entries:
        match = _MOSAIC_NAME.fullmatch(entry.name)
        if match is None:
            continue
        stain, z = match["stain"], int(match["z"])
        available_layers.add(z)
        if (z_layers is not None and z not in z_layers) or (stains is not None and stain not in stains):
            continue
        key = (stain, z)
        if key in files:
            message = f"Expected one file per stain/z pair. Found multiple files for stain/z {key!r}."
            failure = ReaderFormatError(message)
            add_source_note(failure, _MOSAIC_CONTEXT, directory)
            raise failure
        with reading(_CHANNEL_CONTEXT):
            files[key] = root.file(entry)

    if not available_layers:
        if optional:
            return None
        message = "Expected mosaic_<stain>_z<index>.tif files. Found no supported mosaic files."
        failure = ReaderFormatError(message)
        add_source_note(failure, _MOSAIC_CONTEXT, directory)
        raise failure

    channels = sorted({stain for stain, _ in files} if stains is None else stains)
    selected = tuple(sorted(available_layers)) if z_layers is None else z_layers
    if not channels:
        message = (
            f"Expected mosaics at the requested layers {selected!r}. "
            f"Found available mosaic layers {sorted(available_layers)!r}."
        )
        failure = ReaderFormatError(message)
        add_source_note(failure, _MOSAIC_CONTEXT, directory)
        raise failure

    missing = [(stain, z) for z in selected for stain in channels if (stain, z) not in files]
    if missing:
        message = f"Expected every requested plane for every stain. Found missing stain/z pairs {missing!r}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _MOSAIC_CONTEXT, directory)
        raise failure

    layers = tuple(MosaicLayer(z, tuple(MosaicChannel(stain, files[stain, z]) for stain in channels)) for z in selected)
    with reading(SourceIdentity("merscope", "micron-to-mosaic transform")):
        transform = root.optional_file(
            _TRANSFORM_FILE,
        )
    return Mosaics(layers, transform)


def _available(root: DatasetRoot, analysis: DatasetRoot, *, require_planes: bool) -> frozenset[Element]:
    """Keep instrument events and mosaics distinct from VPT cell products."""
    with reading(_ROOT_CONTEXT, root.path):
        instrument = {path.name for path in list_directory(root.path)}
    names = instrument
    if analysis is not root:
        with reading(_VPT_CONTEXT, analysis.path):
            names = {path.name for path in list_directory(analysis.path)}

    products: set[Element] = set()
    if {"cell_by_gene.csv", "cell_metadata.csv"} <= names:
        products.add("table")
    if "detected_transcripts.csv" in names or "detected_transcripts.csv" in instrument:
        products.add("transcripts")

    polygons = (
        "cell_boundaries.parquet" in names
        if analysis is root
        else any(f"{kind}_micron_space.parquet" in names for kind in _SEGMENTATIONS)
    )
    if polygons or require_planes:
        products.add("cell_boundaries")
    if "images" in instrument:
        products.add("mosaics")

    return frozenset(products)


def _require_products(root: DatasetRoot, products: frozenset[Element], images: Mosaics | None) -> None:
    """Reject an all-elements discovery with neither a non-mosaic product nor a resolved mosaic."""
    if not products.difference({"mosaics"}) and images is None:
        message = "Expected a supported MERSCOPE product. Found no available elements."
        failure = ReaderFormatError(message)
        add_source_note(failure, _ROOT_CONTEXT, root.path)
        raise failure


def discover_layout(  # noqa: PLR0913 - Only normalized product and source choices enter discovery.
    path: str | Path,
    *,
    elements: frozenset[Element],
    discover_all: bool = False,
    slide_id: str | None = None,
    region_id: str | None = None,
    vpt_directory: str | Path | None = None,
    boundary_z_layers: tuple[int, ...] = (),
    mosaic_z_layers: tuple[int, ...] | None = None,
    stains: frozenset[str] | None = None,
    path_policy: PathPolicy = "strict",
) -> MerscopeLayout:
    """Resolve each selected artifact once, including dependencies for identity and calibration.

    The instrument root always supplies acquisition labels and mosaics.
    A VPT root replaces the cell sources. Fall back to the instrument
    event file and its own count header only when the VPT event file
    is absent.
    """
    with reading(_ROOT_CONTEXT):
        root = DatasetRoot.open(path, path_policy=path_policy)
    acquisition = Acquisition(slide_id or root.path.parent.name or None, region_id or root.path.name or None)

    with reading(_VPT_CONTEXT):
        analysis = root if vpt_directory is None else root.caller_root(vpt_directory)

    if discover_all:
        elements = _available(root, analysis, require_planes=bool(boundary_z_layers))

    tables = None
    if "table" in elements:
        with reading(_COUNTS_CONTEXT):
            counts_file = analysis.file("cell_by_gene.csv")
        with reading(SourceIdentity("merscope", METADATA)):
            metadata_file = analysis.file("cell_metadata.csv")
        tables = TableFiles(
            counts_file,
            metadata_file,
        )

    boundaries = None
    if "cell_boundaries" in elements or boundary_z_layers:
        with reading(_BOUNDARY_CONTEXT):
            file, method = (
                (root.file("cell_boundaries.parquet"), "instrument")
                if vpt_directory is None
                else _vpt_boundaries(analysis)
            )
        boundaries = BoundarySource(
            file,
            method,
            "cell_boundaries" in elements,
            None if discover_all and not boundary_z_layers else boundary_z_layers,
        )

    transcripts = None
    if "transcripts" in elements:
        name = "detected_transcripts.csv"
        with reading(_TRANSCRIPT_CONTEXT):
            current = root.file(name) if vpt_directory is None else analysis.optional_file(name)
        if current is None:
            with reading(_TRANSCRIPT_CONTEXT):
                original = root.file(name)
            with reading(_COUNTS_CONTEXT):
                vocabulary = root.file("cell_by_gene.csv")
            transcripts = TranscriptSource(original, vocabulary, "original")
        else:
            with reading(_COUNTS_CONTEXT):
                vocabulary = tables.counts if tables is not None else analysis.file("cell_by_gene.csv")
            transcripts = TranscriptSource(current, vocabulary, "current")

    images = _mosaics(root, mosaic_z_layers, stains, optional=discover_all) if "mosaics" in elements else None
    if discover_all:
        _require_products(root, elements, images)
    return MerscopeLayout(
        root, acquisition, "vpt" if vpt_directory is not None else "instrument", tables, images, boundaries, transcripts
    )
