"""Discover selected flat TIFF families by their literal source filenames.

Match ``ome/<stem>.ome.tiff`` to ``masks/<stem>.tiff`` by the original
acquisition name ``<stem>.tiff``. Selected image and mask sets must agree.
The concatenated ``cells.h5ad`` always requires masks. Explicit mask and
table overrides assert that the two exports belong together.

Multiple acquisitions use sanitized stem suffixes. Reject collisions before
reading TIFF or H5AD content. The project has no reliable version marker.

References
----------
https://bodenmillergroup.github.io/steinbock/latest/directories/
https://bodenmillergroup.github.io/steinbock/latest/file-types/
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, get_args

from spatialdata_io.readers._utils.elements import select_elements
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, reading
from spatialdata_io.readers._utils.names import colliding_element_names, sanitize_element_name
from spatialdata_io.readers._utils.paths.artifacts import DatasetRoot
from spatialdata_io.readers._utils.paths.discovery import list_directory
from spatialdata_io.readers.steinbock._schemas import CELL_TABLE, IMAGE_METADATA_CONTEXT

if TYPE_CHECKING:
    from collections.abc import Sequence

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, PathPolicy

Element = Literal["fullres_image", "cell_labels", "table"]
_LAYOUT = SourceIdentity("steinbock", "project")
_TABLE = "cells.h5ad"
_PAIRING_ERROR = "For a linked table, specify both mask_directory and table_file or omit both."


@dataclass(frozen=True, slots=True)
class Acquisition:
    """One literal TIFF owner and the shared discriminator for its products and frames."""

    name: str
    token: str
    multiple: bool

    def key(self, product: Literal["fullres_image", "cell_labels"]) -> str:
        """Use bare product names for a single acquisition."""
        return f"{product}_{self.token}" if self.multiple else product


@dataclass(frozen=True, slots=True)
class ImageOnly(Acquisition):
    """Image without a selected segmentation."""

    image: ArtifactFile


@dataclass(frozen=True, slots=True)
class Segmented(Acquisition):
    """Required mask and its optional paired image."""

    mask: ArtifactFile
    image: ArtifactFile | None


@dataclass(frozen=True, slots=True)
class TableSource:
    """The measured segmentation and its concatenated observations."""

    file: ArtifactFile
    filename: str
    mask_name: str
    pairing: Literal["default", "explicit"]


@dataclass(frozen=True, slots=True)
class Layout:
    """Selected acquisitions in literal filename order and their shared declarations."""

    acquisitions: tuple[ImageOnly | Segmented, ...]
    metadata: ArtifactFile | None
    table: TableSource | None


def _validate_selection(
    elements: Sequence[Element] | Literal["all"] | None,
    mask_directory: str | Path | None,
    table_file: str | Path | None,
) -> frozenset[Element] | Literal["all"]:
    """Validate the selection and include the mask family for any table request.

    A custom segmentation and its measurements must be supplied together.
    Matching filenames alone cannot establish that they describe the same cells.
    """
    products = get_args(Element)
    selected = select_elements(elements, products) or frozenset[Element](products)
    for name, value in (("mask_directory", mask_directory), ("table_file", table_file)):
        if value is not None and not isinstance(value, str | Path):
            message = f"{name} must be a string or Path."
            raise TypeError(message)
        if isinstance(value, str) and not value.strip():
            message = f"{name} cannot be blank."
            raise ValueError(message)

    if selected == "all":
        if table_file is not None and mask_directory is None:
            raise ValueError(_PAIRING_ERROR)
        return selected
    if "table" in selected:
        if (mask_directory is None) != (table_file is None):
            raise ValueError(_PAIRING_ERROR)
        return selected.union(("cell_labels",))
    if table_file is not None or (mask_directory is not None and "cell_labels" not in selected):
        message = "table_file requires table and mask_directory requires cell_labels."
        raise ValueError(message)
    return selected


def _files(
    root: DatasetRoot, family: Literal["ome", "masks"], directory: Path | None = None
) -> dict[str, ArtifactFile]:
    """Index visible files by original acquisition name, preserving the literal TIFF stem."""
    suffix = ".ome.tiff" if family == "ome" else ".tiff"
    context = SourceIdentity("steinbock", family)
    with reading(context):
        if directory is None:
            folder = root.directory(family)
        else:
            root, folder = root.caller_directory(directory)
    with reading(context, folder):
        files = {
            entry.name.removesuffix(suffix) + ".tiff": root.file(entry)
            for entry in list_directory(folder)
            if not entry.name.startswith(".") and entry.name.endswith(suffix)
        }
        if not files:
            message = f"Expected at least one <stem>{suffix}. Found no matching files."
            raise ReaderFormatError(message)
        return files


def _acquisitions(images: dict[str, ArtifactFile], masks: dict[str, ArtifactFile]) -> tuple[ImageOnly | Segmented, ...]:
    """Pair by literal filename before repairing the shared stem for keys and frames."""
    if images and masks and images.keys() != masks.keys():
        message = (
            f"Expected one image and mask per acquisition. "
            f"Found images without masks {sorted(images.keys() - masks.keys())[:5]}, "
            f"masks without images {sorted(masks.keys() - images.keys())[:5]}."
        )
        raise ReaderFormatError(message)

    files = masks or images
    if not files:
        message = "Expected images or masks. Found no available elements."
        raise ReaderFormatError(message)
    tokens = {
        name: sanitize_element_name(name.removesuffix(".tiff"), source="Steinbock acquisition", parameter=None)
        for name in sorted(files)
    }
    if collisions := colliding_element_names(tokens.values()):
        message = f"Expected distinct names ignoring case after sanitization. Found colliding stems {collisions[:5]}."
        raise ReaderFormatError(message)
    multiple = len(files) > 1
    return tuple(
        Segmented(name, token, multiple, masks[name], images.get(name))
        if masks
        else ImageOnly(name, token, multiple, images[name])
        for name, token in tokens.items()
    )


def discover_layout(
    path: str | Path,
    *,
    elements: Sequence[Element] | Literal["all"] | None,
    mask_directory: str | Path | None,
    table_file: str | Path | None,
    path_policy: PathPolicy,
) -> Layout:
    """Resolve each selected family once, including masks required by discovered tables."""
    selected = _validate_selection(elements, mask_directory, table_file)
    with reading(_LAYOUT):
        root = DatasetRoot.open(path, path_policy=path_policy)
        if selected == "all":
            names = {p.name for p in list_directory(root.path)}
            want_images = "ome" in names
            want_table = table_file is not None or _TABLE in names
            want_masks = mask_directory is not None or "masks" in names or want_table
            if want_table and mask_directory is not None and table_file is None:
                raise ValueError(_PAIRING_ERROR)
        else:
            want_images = "fullres_image" in selected
            want_table = "table" in selected
            want_masks = "cell_labels" in selected

    directory = Path(mask_directory).expanduser() if mask_directory is not None else None
    images = _files(root, "ome") if want_images else {}
    masks = _files(root, "masks", directory) if want_masks else {}
    with reading(_LAYOUT, root.path):
        acquisitions = _acquisitions(images, masks)
    with reading(IMAGE_METADATA_CONTEXT):
        metadata = root.optional_file("images.csv")
    table = None
    if want_table:
        with reading(CELL_TABLE):
            if table_file is not None and directory is not None:
                file = root.caller_file(table_file)
                table = TableSource(file, file.name, directory.name or root.path.name, "explicit")
            else:
                table = TableSource(root.file(_TABLE), _TABLE, "masks", "default")
    return Layout(acquisitions, metadata, table)
