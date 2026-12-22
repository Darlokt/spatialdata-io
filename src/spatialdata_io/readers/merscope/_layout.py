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
from itertools import islice, product
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, reading
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, DatasetRoot
from spatialdata_io.readers._utils.paths.discovery import list_directory, require_unique_path

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers._utils.paths.artifacts import PathPolicy

_MOSAIC_NAME = re.compile(r"mosaic_(?P<stain>.+)_z(?P<z>[0-9]+)\.tif")
_COUNTS_FILE = "cell_by_gene.csv"
_METADATA_FILE = "cell_metadata.csv"
_TRANSCRIPTS_FILE = "detected_transcripts.csv"
_BOUNDARIES_FILE = "cell_boundaries.parquet"
_VPT_FILES = {f"{method}_micron_space.parquet": method for method in ("cellpose", "cellpose2", "watershed")}

_ROOT_CONTEXT = SourceIdentity("merscope", "region root")
_VPT_CONTEXT = SourceIdentity("merscope", "VPT directory")
COUNTS = SourceIdentity("merscope", "count matrix")
METADATA = SourceIdentity("merscope", "cell metadata")
TRANSCRIPTS = SourceIdentity("merscope", "transcripts")
BOUNDARIES = SourceIdentity("merscope", "cell boundaries")
MOSAIC_GRID = SourceIdentity("merscope", "mosaic image grid")
CHANNEL = SourceIdentity("merscope", "mosaic channel")
TRANSFORM = SourceIdentity("merscope", "micron-to-mosaic transform")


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
class MosaicLayer:
    """One z plane in the common stain order."""

    z: int
    files: tuple[ArtifactFile, ...]


@dataclass(frozen=True, slots=True)
class Mosaics:
    """Selected mosaic planes and the optional micron-to-mosaic calibration beside them."""

    stains: tuple[str, ...]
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
    """Use the logical filename to identify the segmentation even for staged files."""
    candidates: dict[Path, ArtifactFile] = {
        analysis.path / name: path for name in _VPT_FILES if (path := analysis.optional_file(name)) is not None
    }
    selected = require_unique_path(candidates, search_path=analysis.path)
    return candidates[selected], _VPT_FILES[selected.name]


def _mosaics(
    root: DatasetRoot, z_layers: tuple[int, ...] | None, stains: frozenset[str] | None, *, optional: bool
) -> Mosaics | None:
    """Determine the complete grid from logical filenames before resolving only selected TIFFs."""
    with reading(SourceIdentity("merscope", "images")):
        directory = root.directory("images")
    with reading(MOSAIC_GRID, directory):
        files: dict[tuple[str, int], Path] = {}
        available: set[int] = set()
        for entry in list_directory(directory):
            if (match := _MOSAIC_NAME.fullmatch(entry.name)) is None:
                continue
            stain, z = match["stain"], int(match["z"])
            # Stain selection must not hide a plane missing that stain.
            available.add(z)
            if (z_layers is not None and z not in z_layers) or (stains is not None and stain not in stains):
                continue
            if (stain, z) in files:
                message = f"Expected one file per stain/z pair. Found multiple files for stain/z {(stain, z)!r}."
                raise ReaderFormatError(message)
            files[stain, z] = entry

        if not available:
            if optional:
                return None
            message = "Expected mosaic_<stain>_z<index>.tif files. Found no supported mosaic files."
            raise ReaderFormatError(message)

        planes = z_layers or tuple(sorted(available))
        channels = tuple(sorted(stains or {stain for stain, _ in files}))
        if not channels:
            message = f"Expected mosaics at layers {planes!r}. Found available layers {sorted(available)!r}."
            raise ReaderFormatError(message)
        missing = list(islice((pair for pair in product(channels, planes) if pair not in files), 10))
        if missing:
            message = (
                f"Expected every requested plane for every stain. Found missing stain/z pairs including {missing!r}."
            )
            raise ReaderFormatError(message)

    with reading(CHANNEL):
        layers = tuple(MosaicLayer(z, tuple(root.file(files[stain, z]) for stain in channels)) for z in planes)
    with reading(TRANSFORM):
        transform = root.optional_file(directory / "micron_to_mosaic_pixel_transform.csv")
    return Mosaics(channels, layers, transform)


def _available(root: DatasetRoot, vpt: DatasetRoot | None) -> frozenset[Element]:
    """Require both table filenames since the count header can serve transcripts alone."""
    with reading(_ROOT_CONTEXT, root.path):
        instrument = {path.name for path in list_directory(root.path)}
    if vpt is None:
        names = instrument
        polygons = _BOUNDARIES_FILE in names
    else:
        with reading(_VPT_CONTEXT, vpt.path):
            names = {path.name for path in list_directory(vpt.path)}
        polygons = not names.isdisjoint(_VPT_FILES)

    products: set[Element] = set()
    if {_COUNTS_FILE, _METADATA_FILE} <= names:
        products.add("table")
    if _TRANSCRIPTS_FILE in names or _TRANSCRIPTS_FILE in instrument:
        products.add("transcripts")
    if polygons:
        products.add("cell_boundaries")
    if "images" in instrument:
        products.add("mosaics")
    return frozenset(products)


def _transcripts(root: DatasetRoot, vpt: DatasetRoot | None, tables: TableFiles | None) -> TranscriptSource:
    """Only absent VPT events permit fallback, always paired with the original count header."""
    with reading(TRANSCRIPTS):
        reassigned = vpt.optional_file(_TRANSCRIPTS_FILE) if vpt is not None else None
        events = reassigned or root.file(_TRANSCRIPTS_FILE)
    with reading(COUNTS):
        if vpt is not None and reassigned is None:
            return TranscriptSource(events, root.file(_COUNTS_FILE), "original")
        counts = tables.counts if tables is not None else (vpt or root).file(_COUNTS_FILE)
        return TranscriptSource(events, counts, "current")


def discover_layout(  # noqa: PLR0913 - Only normalized product and source choices enter discovery.
    path: str | Path,
    *,
    elements: frozenset[Element] | Literal["all"],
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
        vpt = None if vpt_directory is None else root.caller_root(vpt_directory)
    analysis = vpt or root
    selected = _available(root, vpt) if elements == "all" else elements

    tables = None
    if "table" in selected:
        with reading(COUNTS):
            counts = analysis.file(_COUNTS_FILE)
        with reading(METADATA):
            tables = TableFiles(counts, analysis.file(_METADATA_FILE))

    boundaries = None
    if "cell_boundaries" in selected or boundary_z_layers:
        with reading(BOUNDARIES):
            file, method = (root.file(_BOUNDARIES_FILE), "instrument") if vpt is None else _vpt_boundaries(vpt)
        layers = None if elements == "all" and not boundary_z_layers else boundary_z_layers
        boundaries = BoundarySource(file, method, "cell_boundaries" in selected, layers)

    transcripts = _transcripts(root, vpt, tables) if "transcripts" in selected else None
    images = _mosaics(root, mosaic_z_layers, stains, optional=elements == "all") if "mosaics" in selected else None
    if not (tables or boundaries or transcripts or images):
        with reading(_ROOT_CONTEXT, root.path):
            message = "Expected a supported MERSCOPE product. Found no available elements."
            raise ReaderFormatError(message)
    return MerscopeLayout(root, acquisition, "vpt" if vpt else "instrument", tables, images, boundaries, transcripts)
