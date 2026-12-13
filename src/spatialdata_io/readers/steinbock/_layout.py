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
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.names import colliding_element_names, sanitize_element_name
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, DatasetRoot
from spatialdata_io.readers._utils.paths.discovery import list_directory
from spatialdata_io.readers.steinbock._schemas import CELL_TABLE_CONTEXT, IMAGE_METADATA_CONTEXT

if TYPE_CHECKING:
    from collections.abc import Sequence

    from spatialdata_io.readers._utils.paths.artifacts import PathPolicy

Element = Literal["fullres_image", "cell_labels", "table"]
_LAYOUT = ReaderErrorContext("steinbock", "project")
_IMAGES = ReaderErrorContext("steinbock", "OME images")
_MASKS = ReaderErrorContext("steinbock", "masks")


@dataclass(frozen=True, slots=True)
class ImageSource:
    """One OME export identified by its original TIFF name and final key."""

    name: str
    token: str
    file: ArtifactFile
    key: str


@dataclass(frozen=True, slots=True)
class MaskSource:
    """One segmentation and its image when both products are selected."""

    name: str
    token: str
    file: ArtifactFile
    key: str
    image: ImageSource | None


@dataclass(frozen=True, slots=True)
class ImageLayout:
    """Only OME images are selected."""

    acquisitions: tuple[ImageSource, ...]
    metadata: ArtifactFile | None


@dataclass(frozen=True, slots=True)
class MaskLayout:
    """Every measurement target has a validated mask."""

    acquisitions: tuple[MaskSource, ...]
    metadata: ArtifactFile | None
    table: ArtifactFile | None
    mask_name: str


def validate_selection(
    elements: Sequence[Element] | Literal["all"] | None,
    mask_directory: str | Path | None,
    table_file: str | Path | None,
) -> frozenset[Element] | Literal["all"]:
    """Validate the selection and include the mask family for any table request.

    A custom segmentation and its measurements must be supplied together.
    Matching filenames alone cannot establish that they describe the same cells.
    """
    selection = select_elements(elements, get_args(Element))
    selected = frozenset[Element](get_args(Element)) if selection is None else selection
    for name, value in (("mask_directory", mask_directory), ("table_file", table_file)):
        if value is not None and not isinstance(value, str | Path):
            message = f"{name} must be a string or Path."
            raise TypeError(message)
        if isinstance(value, str) and not value.strip():
            message = f"{name} cannot be blank."
            raise ValueError(message)

    if selected == "all":
        if table_file is not None and mask_directory is None:
            message = "For a linked table, specify both mask_directory and table_file or omit both."
            raise ValueError(message)
        return selected
    if "table" in selected:
        if (mask_directory is None) != (table_file is None):
            message = "For a linked table, specify both mask_directory and table_file or omit both."
            raise ValueError(message)
        return selected.union(("cell_labels",))
    if table_file is not None or (mask_directory is not None and "cell_labels" not in selected):
        message = "table_file requires table and mask_directory requires cell_labels."
        raise ValueError(message)
    return selected


def _files(
    root: DatasetRoot, product: Literal["fullres_image", "cell_labels"], override: Path | None = None
) -> dict[str, ArtifactFile]:
    """Index visible files by original acquisition name, preserving the literal TIFF stem."""
    context, suffix, default = (
        (_IMAGES, ".ome.tiff", "ome") if product == "fullres_image" else (_MASKS, ".tiff", "masks")
    )
    if override is None:
        directory = Path(default)
        folder = root.directory(directory, context=context)
    else:
        directory = override
        folder = root.caller_directory(directory, context=context)
        if directory.is_absolute():
            root = DatasetRoot.open(folder, context=context, path_policy=root.path_policy)
            folder = directory = root.path
    # Retain the lexical parent for staged ancestors pointing outside the project.
    files = {
        entry.name.removesuffix(suffix) + ".tiff": root.file(directory / entry.name, context=context)
        for entry in list_directory(folder, context=context)
        if not entry.name.startswith(".") and entry.name.endswith(suffix)
    }
    if not files:
        raise ReaderFormatError(
            context=context, path=folder, found="no matching files", expected=f"at least one <stem>{suffix}"
        )
    return files


def _available(
    root: DatasetRoot, mask_directory: str | Path | None, table_file: str | Path | None
) -> frozenset[Element]:
    """Resolve complete families and enforce paired segmentation overrides."""
    names = {p.name for p in list_directory(root.path, context=_LAYOUT)}
    products: set[Element] = set()
    if "ome" in names:
        products.add("fullres_image")
    if mask_directory is not None or "masks" in names:
        products.add("cell_labels")
    if table_file is not None or "cells.h5ad" in names:
        if mask_directory is not None and table_file is None:
            message = "For a linked table, specify both mask_directory and table_file or omit both."
            raise ValueError(message)
        products.update(("table", "cell_labels"))
    if not products:
        raise ReaderFormatError(
            context=_LAYOUT, path=root.path, found="no available elements", expected="images or masks"
        )
    return frozenset(products)


def discover_layout(
    path: str | Path,
    *,
    selected: frozenset[Element] | Literal["all"],
    mask_directory: str | Path | None,
    table_file: str | Path | None,
    path_policy: PathPolicy,
) -> ImageLayout | MaskLayout:
    """Match flat export directories by literal acquisition names.

    Require identical image and mask inventories when both are selected.
    Assign output keys in filename order and check for collisions before
    opening any TIFFs or the optional H5AD.
    """
    root = DatasetRoot.open(path, context=_LAYOUT, path_policy=path_policy)
    if selected == "all":
        selected = _available(root, mask_directory, table_file)
    images = _files(root, "fullres_image") if "fullres_image" in selected else {}
    directory = Path(mask_directory).expanduser() if mask_directory is not None else None
    masks = _files(root, "cell_labels", directory) if "cell_labels" in selected else {}
    if images and masks and images.keys() != masks.keys():
        raise ReaderFormatError(
            context=_LAYOUT,
            path=root.path,
            found=f"images without masks {sorted(images.keys() - masks.keys())[:5]}, "
            f"masks without images {sorted(masks.keys() - images.keys())[:5]} in {directory or 'masks'}",
            expected="one image and mask per acquisition",
        )

    files = masks or images
    image_sources: list[ImageSource] = []
    mask_sources: list[MaskSource] = []
    for name in sorted(files):
        token = sanitize_element_name(name.removesuffix(".tiff"), source="Steinbock acquisition", parameter=None)
        suffix = f"_{token}" if len(files) > 1 else ""
        image = ImageSource(name, token, images[name], "fullres_image" + suffix) if images else None
        if masks:
            mask_sources.append(MaskSource(name, token, masks[name], "cell_labels" + suffix, image))
        elif image is not None:
            image_sources.append(image)

    # Every family and frame role uses a distinct prefix and the same token.
    collisions = colliding_element_names(source.key for source in mask_sources or image_sources)
    if collisions:
        raise ReaderFormatError(
            context=_LAYOUT,
            path=root.path,
            found=f"colliding keys {collisions[:5]}",
            expected="distinct names ignoring case after sanitization",
        )

    metadata = root.optional_file("images.csv", context=IMAGE_METADATA_CONTEXT)
    if not masks:
        return ImageLayout(tuple(image_sources), metadata)
    table = None
    if "table" in selected:
        table = (
            root.file("cells.h5ad", context=CELL_TABLE_CONTEXT)
            if table_file is None
            else root.caller_file(table_file, context=CELL_TABLE_CONTEXT)
        )
    return MaskLayout(
        tuple(mask_sources), metadata, table, (directory.name or root.path.name) if directory is not None else "masks"
    )
