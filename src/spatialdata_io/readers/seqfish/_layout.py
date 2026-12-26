"""Resolve the flat, unversioned Spatial Genomics export in one directory listing.

Automatic discovery uses only the primary files of requested products. A
calibration or vocabulary file alone does not establish a mask or events.
Explicit ROI prefixes are checked against all recognized filenames.

References
----------
Spatial Genomics example export, https://exampledata.scverse.org/spatialdata/raw_data/seqfish-2-test-dataset.zip
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.names import colliding_element_names, sanitize_element_name
from spatialdata_io.readers._utils.paths.artifacts import DatasetRoot
from spatialdata_io.readers._utils.paths.discovery import list_directory

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, PathPolicy

Element = Literal["table", "dapi_image", "cell_labels", "transcripts", "cell_boundaries", "cell_circles"]
DEFAULT_ELEMENTS: tuple[Element, ...] = ("table", "dapi_image", "cell_labels", "transcripts", "cell_boundaries")
_CONTEXT = SourceIdentity("seqfish", "ROI layout")
_COUNTS = "_CellxGene.csv"
_CELLS = "_CellCoordinates.csv"
_EVENTS = "_TranscriptList.csv"
_DAPI = "_DAPI.tiff"
_MASK = "_Segmentation.tiff"
_OUTLINES = "_Boundaries.geojson"
_PRIMARY: dict[Element, tuple[str, ...]] = {
    "table": (_COUNTS, _CELLS),
    "dapi_image": (_DAPI,),
    "cell_labels": (_MASK,),
    "transcripts": (_EVENTS,),
    "cell_boundaries": (_OUTLINES,),
    "cell_circles": (_CELLS,),
}


@dataclass(frozen=True, slots=True)
class TableFiles:
    """Full expression and matched coordinates, optionally shared with points."""

    counts: ArtifactFile
    cells: ArtifactFile
    events: ArtifactFile | None


@dataclass(frozen=True, slots=True)
class EventFiles:
    """Points without a table still require the feature header and possibly cell IDs."""

    counts: ArtifactFile
    events: ArtifactFile


@dataclass(frozen=True, slots=True)
class PixelFiles:
    """One calibrated reference for all pixel-based products."""

    dapi: ArtifactFile
    labels: ArtifactFile | None
    boundaries: ArtifactFile | None


@dataclass(frozen=True, slots=True)
class RoiLayout:
    """Keep the original prefix separate from its storage-safe spelling."""

    prefix: str
    discriminator: str
    frame: str
    expression: TableFiles | EventFiles | None
    standalone_cells: ArtifactFile | None
    pixels: PixelFiles | None
    elements: frozenset[Element]

    def key(self, element: Element) -> str:
        """Keep the ROI suffix on each product key even in a single-ROI read."""
        return f"{element}_{self.discriminator}"


@dataclass(frozen=True, slots=True)
class SeqfishLayout:
    """Validated paths in the requested acquisition order."""

    root: DatasetRoot
    rois: tuple[RoiLayout, ...]


def discover_layout(
    path: str | Path,
    elements: frozenset[Element] | Literal["all"],
    *,
    rois: tuple[str, ...] | None = None,
    path_policy: PathPolicy = "strict",
) -> SeqfishLayout:
    """Resolve explicit prefixes against all roles and inferred prefixes against selected roles.

    Explicit selections keep caller order. Automatically discovered ROIs
    follow lexical prefix order. Resolve each requested product within its
    own ROI and reject collisions after repairing the output names.
    """
    with reading(_CONTEXT):
        root = DatasetRoot.open(path, path_policy=path_policy)
        entries = {entry.name for entry in list_directory(root.path)}
    suffixes = {
        suffix
        for kind in (_PRIMARY if rois is not None or elements == "all" else elements)
        for suffix in _PRIMARY[kind]
    }
    # A matrix can supply transcript axes, but alone it establishes no ROI product.
    if elements == "all" and rois is None:
        suffixes.discard(_COUNTS)

    prefixes = {name.removesuffix(suffix) for name in entries for suffix in suffixes if name.endswith(suffix)}

    if rois is None:
        if not prefixes:
            message = (
                f"Expected ROI prefixes followed by one of {sorted(suffixes)!r}. Found no ROI files for the selection."
            )
            failure = ReaderFormatError(message)
            add_source_note(failure, _CONTEXT, root.path)
            raise failure
        rois = tuple(sorted(prefixes))
    elif unknown := sorted(set(rois) - prefixes):
        message = f"Expected ROIs in {sorted(prefixes)!r}. Found unknown ROIs {unknown!r}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _CONTEXT, root.path)
        raise failure

    def products(prefix: str) -> frozenset[Element]:
        """Require both cell files for a table even when points use the count header."""
        if elements != "all":
            return elements

        available = frozenset(
            kind for kind, primary in _PRIMARY.items() if all(prefix + part in entries for part in primary)
        )
        if not available:
            message = f"Expected at least one supported ROI product. Found no available elements for {prefix!r}."
            failure = ReaderFormatError(message)
            add_source_note(failure, _CONTEXT, root.path)
            raise failure
        return available

    layouts = tuple(_roi_layout(root, prefix, products(prefix), single=len(rois) == 1) for prefix in rois)
    # Even disjoint product sets would share a frame if their ROI names collided.
    if conflicts := colliding_element_names(roi.discriminator for roi in layouts):
        message = (
            "Expected distinct repaired ROI names for keys and frames. "
            f"Found repeated names equal ignoring case, including {conflicts[:3]!r}."
        )
        failure = ReaderFormatError(message)
        add_source_note(failure, _CONTEXT, root.path)
        raise failure
    return SeqfishLayout(root, layouts)


def _roi_layout(root: DatasetRoot, prefix: str, elements: frozenset[Element], *, single: bool) -> RoiLayout:
    """Resolve each required artifact exactly once, without following unrelated links."""

    def artifact(suffix: str) -> ArtifactFile:
        """Resolve a case-sensitive filename using the original ROI prefix."""
        role = suffix[1:].split(".", maxsplit=1)[0]
        with reading(SourceIdentity("seqfish", role)):
            return root.file(prefix + suffix)

    name = sanitize_element_name(prefix, source="seqfish: the ROI file prefix", parameter=None)
    expression = None
    if "table" in elements:
        expression = TableFiles(
            artifact(_COUNTS), artifact(_CELLS), artifact(_EVENTS) if "transcripts" in elements else None
        )
    elif "transcripts" in elements:
        expression = EventFiles(artifact(_COUNTS), artifact(_EVENTS))

    cells = artifact(_CELLS) if "cell_circles" in elements and "table" not in elements else None

    pixels = None
    if elements.intersection(("dapi_image", "cell_labels", "cell_boundaries")):
        pixels = PixelFiles(
            artifact(_DAPI),
            artifact(_MASK) if "cell_labels" in elements else None,
            artifact(_OUTLINES) if "cell_boundaries" in elements else None,
        )
    return RoiLayout(prefix, name, "global" if single else f"roi_{name}", expression, cells, pixels, elements)
