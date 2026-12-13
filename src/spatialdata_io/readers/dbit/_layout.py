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

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.names import sanitize_element_name
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, DatasetRoot
from spatialdata_io.readers._utils.paths.discovery import list_directory, require_unique_path

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.paths.artifacts import PathPolicy

Element = Literal["spots", "tissue_image"]
ImageKind = Literal["tiff", "png", "jpeg"]
_IMAGE_FORMATS: dict[str, ImageKind] = {
    ".tif": "tiff",
    ".tiff": "tiff",
    ".btf": "tiff",
    ".png": "png",
    ".jpg": "jpeg",
    ".jpeg": "jpeg",
}
_DEFAULT_IMAGE = "tissue_lowres_image.png"
_LAYOUT_CONTEXT = ReaderErrorContext("dbit", "dataset layout")
TABLE_CONTEXT = ReaderErrorContext("dbit", "expression table")
BARCODE_CONTEXT = ReaderErrorContext("dbit", "barcode positions")
IMAGE_CONTEXT = ReaderErrorContext("dbit", "tissue image")


@dataclass(frozen=True, slots=True)
class ImageSource:
    """Image file and encoding selected by its logical name."""

    path: ArtifactFile
    kind: ImageKind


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
) -> tuple[str | Path, ImageKind] | None:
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
    suffix = Path(tissue_image_file).suffix.lower()
    if suffix not in _IMAGE_FORMATS:
        message = f"tissue_image_file must name a TIFF/BTF, PNG or JPEG image, got suffix {suffix!r}."
        raise ValueError(message)
    return tissue_image_file, _IMAGE_FORMATS[suffix]


def _table(root: DatasetRoot, table_file: str | Path | None, *, optional: bool) -> ArtifactFile | None:
    """Choose one H5AD independently of barcode and image files."""
    if table_file is None:
        candidates = [p for p in list_directory(root.path, context=_LAYOUT_CONTEXT) if p.suffix.lower() == ".h5ad"]
        if optional and not candidates:
            return None
        candidate = require_unique_path(candidates, context=TABLE_CONTEXT, search_path=root.path)
        table = root.file(candidate, context=TABLE_CONTEXT)
    else:
        table = root.caller_file(table_file, context=TABLE_CONTEXT)
        if Path(table_file).suffix.lower() != ".h5ad":
            raise ReaderFormatError(
                context=TABLE_CONTEXT, path=table, found=str(table_file), expected="an .h5ad expression table"
            )

    return table


def discover_layout(  # noqa: PLR0913 - Explicit selected sources and discovery policy.
    path: str | Path,
    *,
    elements: frozenset[Element] | Literal["all"] | None,
    dataset_id: str | None,
    table_file: str | Path | None,
    barcode_positions_file: str | Path | None,
    image_override: tuple[str | Path, ImageKind] | None,
    path_policy: PathPolicy,
) -> SpotsLayout | ImageOnlyLayout:
    """Resolve required products and use the canonical directory name as the default frame ID.

    Default and all-product discovery allow a missing tissue image. An image-only
    request bypasses table discovery, including the requirement for a
    unique top-level H5AD when no table override is supplied.
    """
    root = DatasetRoot.open(path, context=_LAYOUT_CONTEXT, path_policy=path_policy)
    if dataset_id is None:
        dataset_id = sanitize_element_name(root.path.name, source="dbit: dataset directory", parameter="dataset_id")

    image = None
    if image_override is not None:
        filename, kind = image_override
        image = ImageSource(root.caller_file(filename, context=IMAGE_CONTEXT), kind)
    elif elements is not None and "tissue_image" in elements:
        image = ImageSource(root.file(_DEFAULT_IMAGE, context=IMAGE_CONTEXT), "png")
    elif elements is None or elements == "all":
        optional = root.optional_file(_DEFAULT_IMAGE, context=IMAGE_CONTEXT)
        if optional is not None:
            image = ImageSource(optional, "png")

    if isinstance(elements, frozenset) and "spots" not in elements and image is not None:
        return ImageOnlyLayout(root, dataset_id, image)

    table = _table(root, table_file, optional=elements == "all" and barcode_positions_file is None)
    if table is None:
        if image is None:
            raise ReaderFormatError(
                context=_LAYOUT_CONTEXT,
                path=root.path,
                found="no available elements",
                expected="an H5AD or tissue image",
            )
        return ImageOnlyLayout(root, dataset_id, image)
    positions = (
        root.file("barcode_list.txt", context=BARCODE_CONTEXT)
        if barcode_positions_file is None
        else root.caller_file(barcode_positions_file, context=BARCODE_CONTEXT)
    )
    return SpotsLayout(root, dataset_id, table, positions, image)
