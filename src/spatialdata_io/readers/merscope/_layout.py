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

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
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
_ROOT_CONTEXT = ReaderErrorContext("merscope", "region root")
_VPT_CONTEXT = ReaderErrorContext("merscope", "VPT directory")
_MOSAIC_CONTEXT = ReaderErrorContext("merscope", "mosaic image grid")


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


def _file(root: DatasetRoot, name: str, artifact: str) -> ArtifactFile:
    """Resolve one required vendor artifact inside its region or VPT root."""
    return root.file(name, context=ReaderErrorContext("merscope", artifact))


def _vpt_boundaries(analysis: DatasetRoot) -> tuple[ArtifactFile, str]:
    """Preserve the logical segmentation method even for staged files."""
    context = ReaderErrorContext("merscope", BOUNDARIES)
    candidates = [
        (candidate, kind)
        for kind in _SEGMENTATIONS
        if (candidate := analysis.optional_file(f"{kind}_micron_space.parquet", context=context)) is not None
    ]
    require_unique_path([path for path, _ in candidates], context=context, search_path=analysis.path)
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
    directory = root.directory("images", context=ReaderErrorContext("merscope", "images"))
    files: dict[tuple[str, int], ArtifactFile] = {}
    available_layers: set[int] = set()

    for entry in list_directory(directory, context=_MOSAIC_CONTEXT):
        match = _MOSAIC_NAME.fullmatch(entry.name)
        if match is None:
            continue
        stain, z = match["stain"], int(match["z"])
        available_layers.add(z)
        if (z_layers is not None and z not in z_layers) or (stains is not None and stain not in stains):
            continue
        key = (stain, z)
        if key in files:
            raise ReaderFormatError(
                context=_MOSAIC_CONTEXT,
                path=directory,
                found=f"multiple files for stain/z {key!r}",
                expected="one file per stain/z pair",
            )
        files[key] = _file(root, f"images/{entry.name}", "mosaic channel")

    if not available_layers:
        if optional:
            return None
        raise ReaderFormatError(
            context=_MOSAIC_CONTEXT,
            path=directory,
            found="no supported mosaic files",
            expected="mosaic_<stain>_z<index>.tif files",
        )

    channels = sorted({stain for stain, _ in files} if stains is None else stains)
    selected = tuple(sorted(available_layers)) if z_layers is None else z_layers
    if not channels:
        raise ReaderFormatError(
            context=_MOSAIC_CONTEXT,
            path=directory,
            found=f"available mosaic layers {sorted(available_layers)!r}",
            expected=f"mosaics at the requested layers {selected!r}",
        )

    missing = [(stain, z) for z in selected for stain in channels if (stain, z) not in files]
    if missing:
        raise ReaderFormatError(
            context=_MOSAIC_CONTEXT,
            path=directory,
            found=f"missing stain/z pairs {missing!r}",
            expected="every requested plane for every stain",
        )

    layers = tuple(MosaicLayer(z, tuple(MosaicChannel(stain, files[stain, z]) for stain in channels)) for z in selected)
    transform = root.optional_file(
        _TRANSFORM_FILE, context=ReaderErrorContext("merscope", "micron-to-mosaic transform")
    )
    return Mosaics(layers, transform)


def _available(root: DatasetRoot, analysis: DatasetRoot, *, require_planes: bool) -> frozenset[Element]:
    """Keep instrument events and mosaics distinct from VPT cell products."""
    instrument = {path.name for path in list_directory(root.path, context=_ROOT_CONTEXT)}
    names = (
        instrument if analysis is root else {path.name for path in list_directory(analysis.path, context=_VPT_CONTEXT)}
    )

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
        raise ReaderFormatError(
            context=_ROOT_CONTEXT,
            path=root.path,
            found="no available elements",
            expected="a supported MERSCOPE product",
        )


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
    root = DatasetRoot.open(path, context=_ROOT_CONTEXT, path_policy=path_policy)
    acquisition = Acquisition(slide_id or root.path.parent.name or None, region_id or root.path.name or None)

    analysis = root
    if vpt_directory is not None:
        directory = root.caller_directory(vpt_directory, context=_VPT_CONTEXT)
        analysis = DatasetRoot.open(directory, context=_VPT_CONTEXT, path_policy=root.path_policy)

    if discover_all:
        elements = _available(root, analysis, require_planes=bool(boundary_z_layers))

    tables = None
    if "table" in elements:
        tables = TableFiles(_file(analysis, "cell_by_gene.csv", COUNTS), _file(analysis, "cell_metadata.csv", METADATA))

    boundaries = None
    if "cell_boundaries" in elements or boundary_z_layers:
        file, method = (
            (_file(root, "cell_boundaries.parquet", BOUNDARIES), "instrument")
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
        current = (
            _file(root, name, TRANSCRIPTS)
            if vpt_directory is None
            else analysis.optional_file(name, context=ReaderErrorContext("merscope", TRANSCRIPTS))
        )
        if current is None:
            transcripts = TranscriptSource(
                _file(root, name, TRANSCRIPTS), _file(root, "cell_by_gene.csv", COUNTS), "original"
            )
        else:
            vocabulary = tables.counts if tables is not None else _file(analysis, "cell_by_gene.csv", COUNTS)
            transcripts = TranscriptSource(current, vocabulary, "current")

    images = _mosaics(root, mosaic_z_layers, stains, optional=discover_all) if "mosaics" in elements else None
    if discover_all:
        _require_products(root, elements, images)
    return MerscopeLayout(
        root, acquisition, "vpt" if vpt_directory is not None else "instrument", tables, images, boundaries, transcripts
    )
