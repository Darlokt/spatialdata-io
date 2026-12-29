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

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, reading
from spatialdata_io.readers._utils.names import colliding_element_names, sanitize_element_name
from spatialdata_io.readers._utils.paths.artifacts import DatasetRoot
from spatialdata_io.readers._utils.paths.discovery import list_directory

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, PathPolicy

Element = Literal["table", "dapi_image", "cell_labels", "transcripts", "cell_boundaries", "cell_circles"]
DEFAULT_ELEMENTS: tuple[Element, ...] = ("table", "dapi_image", "cell_labels", "transcripts", "cell_boundaries")
_CONTEXT = SourceIdentity("seqfish", "ROI layout")
_COUNTS = "CellxGene.csv"
_CELLS = "CellCoordinates.csv"
_EVENTS = "TranscriptList.csv"
_DAPI = "DAPI.tiff"
_MASK = "Segmentation.tiff"
_OUTLINES = "Boundaries.geojson"
_PRIMARY: dict[Element, set[str]] = {
    "table": {_COUNTS, _CELLS},
    "dapi_image": {_DAPI},
    "cell_labels": {_MASK},
    "transcripts": {_EVENTS},
    "cell_boundaries": {_OUTLINES},
    "cell_circles": {_CELLS},
}
_ARTIFACTS = frozenset().union(*_PRIMARY.values())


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


def _roi_products(
    root: DatasetRoot, elements: frozenset[Element] | Literal["all"], rois: tuple[str, ...] | None
) -> dict[str, frozenset[Element]]:
    """Match complete primary sets for discovery and any primary file for required products."""
    files: dict[str, set[str]] = {}
    for entry in list_directory(root.path):
        prefix, separator, artifact = entry.name.rpartition("_")
        if separator and artifact in _ARTIFACTS:
            files.setdefault(prefix, set()).add(artifact)

    if rois is not None and (unknown := sorted(set(rois) - files.keys())):
        message = f"Expected known ROI prefixes. Found unknown ROIs {unknown[:3]!r}."
        raise ReaderFormatError(message)

    selected: dict[str, frozenset[Element]] = {}
    for prefix in sorted(files) if rois is None else rois:
        present = files[prefix]
        if elements == "all":
            available = frozenset(kind for kind, primary in _PRIMARY.items() if primary <= present)
            if available:
                selected[prefix] = available
            elif rois is not None:
                message = f"Expected at least one supported ROI product. Found no available elements for {prefix!r}."
                raise ReaderFormatError(message)
        elif rois is not None or any(_PRIMARY[kind] & present for kind in elements):
            selected[prefix] = elements

    if not selected:
        expected = _ARTIFACTS if elements == "all" else set().union(*(_PRIMARY[kind] for kind in elements))
        message = f"Expected filenames ending in one of {sorted(expected)!r}. Found no ROI files for the selection."
        raise ReaderFormatError(message)
    return selected


def discover_layout(
    path: str | Path,
    elements: frozenset[Element] | Literal["all"],
    *,
    rois: tuple[str, ...] | None = None,
    path_policy: PathPolicy = "strict",
) -> SeqfishLayout:
    """Resolve each ROI in caller or lexical order, keeping acquisition frames distinct."""
    with reading(_CONTEXT):
        root = DatasetRoot.open(path, path_policy=path_policy)
    with reading(_CONTEXT, root.path):
        products = _roi_products(root, elements, rois)
        names = {
            prefix: sanitize_element_name(prefix, source="seqfish: the ROI file prefix", parameter=None)
            for prefix in products
        }
        # Even disjoint product sets would share a frame if their ROI names collided.
        if conflicts := colliding_element_names(names.values()):
            message = (
                "Expected distinct repaired ROI names for keys and frames. "
                f"Found repeated names equal ignoring case, including {conflicts[:3]!r}."
            )
            raise ReaderFormatError(message)

    layouts = tuple(
        _roi_layout(root, prefix, names[prefix], selected, single=len(products) == 1)
        for prefix, selected in products.items()
    )
    return SeqfishLayout(root, layouts)


def _roi_layout(root: DatasetRoot, prefix: str, name: str, elements: frozenset[Element], *, single: bool) -> RoiLayout:
    """Resolve each required artifact exactly once, without following unrelated links."""

    def artifact(filename: str) -> ArtifactFile:
        """Resolve a case-sensitive filename using the original ROI prefix."""
        with reading(SourceIdentity("seqfish", filename.partition(".")[0])):
            return root.file(f"{prefix}_{filename}")

    expression = None
    cells = None
    if "table" in elements:
        expression = TableFiles(
            artifact(_COUNTS), artifact(_CELLS), artifact(_EVENTS) if "transcripts" in elements else None
        )
    else:
        if "transcripts" in elements:
            expression = EventFiles(artifact(_COUNTS), artifact(_EVENTS))
        if "cell_circles" in elements:
            cells = artifact(_CELLS)

    pixels = None
    if elements.intersection(("dapi_image", "cell_labels", "cell_boundaries")):
        pixels = PixelFiles(
            artifact(_DAPI),
            artifact(_MASK) if "cell_labels" in elements else None,
            artifact(_OUTLINES) if "cell_boundaries" in elements else None,
        )
    return RoiLayout(prefix, name, "global" if single else f"roi_{name}", expression, cells, pixels, elements)
