"""Resolve selected files for a single prepared, unversioned DBiT acquisition.

Spots require a unique top-level H5AD or an explicit table file, plus
``barcode_list.txt`` by default. An image-only selection skips both. The
default image name is ``tissue_lowres_image.png``.
Relative overrides use the dataset root. Logical suffixes select encodings
even when staged links point to extensionless files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.image.raster import image_format
from spatialdata_io.readers._utils.names import sanitize_element_name
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, DatasetRoot
from spatialdata_io.readers._utils.paths.discovery import list_directory

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.image.raster import ImageFormat
    from spatialdata_io.readers._utils.paths.artifacts import PathPolicy

Element = Literal["spots", "tissue_image"]
_DEFAULT_IMAGE = "tissue_lowres_image.png"
_LAYOUT_CONTEXT = SourceIdentity("dbit", "dataset layout")
TABLE_CONTEXT = SourceIdentity("dbit", "expression table")
BARCODE_CONTEXT = SourceIdentity("dbit", "barcode positions")
IMAGE_CONTEXT = SourceIdentity("dbit", "tissue image")


@dataclass(frozen=True, slots=True)
class ImageSource:
    """Image file and encoding selected by its logical name."""

    path: ArtifactFile
    kind: ImageFormat


@dataclass(frozen=True, slots=True)
class SpotsLayout:
    """Complete spot inputs, optionally accompanied by a tissue image."""

    root: DatasetRoot
    dataset_id: str
    table: ArtifactFile
    barcode_positions: ArtifactFile
    image: ImageSource | None


@dataclass(frozen=True, slots=True)
class ImageOnlyLayout:
    """Independent image selection with no table or barcode dependencies."""

    root: DatasetRoot
    dataset_id: str
    image: ImageSource


def validate_overrides(
    table_file: str | Path | None, barcode_positions_file: str | Path | None, tissue_image_file: str | Path | None
) -> tuple[str | Path, ImageFormat] | None:
    """Check caller types and choose the logical image codec before opening the root."""
    for name, value in (
        ("table_file", table_file),
        ("barcode_positions_file", barcode_positions_file),
        ("tissue_image_file", tissue_image_file),
    ):
        if value is not None and not isinstance(value, (str, Path)):
            message = f"{name} must be a string or Path."
            raise TypeError(message)

    if tissue_image_file is None:
        return None
    return tissue_image_file, image_format(tissue_image_file, parameter="tissue_image_file")


def _table(root: DatasetRoot, table_file: str | Path | None, *, optional: bool) -> ArtifactFile | None:
    """Choose one H5AD independently of barcode and image files."""
    if table_file is None:
        candidates = [p for p in list_directory(root.path) if p.suffix.lower() == ".h5ad"]
        if optional and not candidates:
            return None
        with reading(TABLE_CONTEXT):
            return root.unique_file(candidates)

    with reading(TABLE_CONTEXT):
        table = root.caller_file(table_file)
    if table.suffix.lower() != ".h5ad":
        message = f"Expected an .h5ad expression table. Found {table_file!s}."
        failure = ReaderFormatError(message)
        add_source_note(failure, TABLE_CONTEXT, table)
        raise failure
    return table


def discover_layout(  # noqa: PLR0913 - Explicit selected sources and discovery policy.
    path: str | Path,
    *,
    elements: frozenset[Element] | Literal["all"] | None,
    dataset_id: str | None,
    table_file: str | Path | None,
    barcode_positions_file: str | Path | None,
    image_override: tuple[str | Path, ImageFormat] | None,
    path_policy: PathPolicy,
) -> SpotsLayout | ImageOnlyLayout:
    """Resolve required products and use the canonical directory name as the default frame ID.

    Default and all-product discovery allow a missing tissue image. An image-only
    request bypasses table discovery, including the requirement for a
    unique top-level H5AD when no table override is supplied.
    """
    with reading(_LAYOUT_CONTEXT):
        root = DatasetRoot.open(path, path_policy=path_policy)
    if dataset_id is None:
        dataset_id = sanitize_element_name(root.path.name, source="dbit: dataset directory", parameter="dataset_id")

    image = None
    if image_override is not None:
        filename, kind = image_override
        with reading(IMAGE_CONTEXT):
            image = ImageSource(root.caller_file(filename), kind)
    elif elements is not None and "tissue_image" in elements:
        with reading(IMAGE_CONTEXT):
            image = ImageSource(root.file(_DEFAULT_IMAGE), "png")
    elif elements is None or elements == "all":
        with reading(IMAGE_CONTEXT):
            optional = root.optional_file(_DEFAULT_IMAGE)
        if optional is not None:
            image = ImageSource(optional, "png")

    if isinstance(elements, frozenset) and "spots" not in elements and image is not None:
        return ImageOnlyLayout(root, dataset_id, image)

    table = _table(root, table_file, optional=elements == "all" and barcode_positions_file is None)
    if table is None:
        if image is None:
            message = "Expected an H5AD or tissue image. Found no available elements."
            failure = ReaderFormatError(message)
            add_source_note(failure, _LAYOUT_CONTEXT, root.path)
            raise failure
        return ImageOnlyLayout(root, dataset_id, image)
    with reading(BARCODE_CONTEXT):
        positions = (
            root.file("barcode_list.txt")
            if barcode_positions_file is None
            else root.caller_file(barcode_positions_file)
        )
    return SpotsLayout(root, dataset_id, table, positions, image)
