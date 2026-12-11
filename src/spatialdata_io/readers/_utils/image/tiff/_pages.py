"""Read the physical TIFF tags and ImageJ plane labels that readers interpret."""

from __future__ import annotations

from operator import index
from typing import TYPE_CHECKING

from spatialdata_io.readers._utils.errors import RasterFormatError

if TYPE_CHECKING:
    import tifffile


_MAX_PAGE_TEXT_BYTES = 2**20
_MAX_IMAGEJ_METADATA_BYTES = 16 * 2**20


def page_text(page: tifffile.TiffPage, code: int) -> str:
    """Read an optional bounded text tag, defaulting to empty text when absent."""
    tag = page.tags.get(code)
    if tag is None:
        return ""
    if tag.count <= _MAX_PAGE_TEXT_BYTES and isinstance(value := tag.value, str):
        return value
    message = f"TIFF IFD {page.index} needs {tag.name} as text of at most {_MAX_PAGE_TEXT_BYTES} bytes."
    raise RasterFormatError(message)


def rational_tag(page: tifffile.TiffPage, code: int) -> tuple[int, int] | None:
    """Preserve an optional rational tag as its original numerator and denominator."""
    tag = page.tags.get(code)
    if tag is None:
        return None
    value: object = tag.value
    match value:
        case (int() as numerator, int() as denominator):
            return numerator, denominator
    message = f"TIFF IFD {page.index} needs a rational {tag.name} tag."
    raise RasterFormatError(message)


def integer_tag(page: tifffile.TiffPage, code: int) -> int | None:
    """Read an optional integer tag while normalizing integer subclasses."""
    tag = page.tags.get(code)
    if tag is None:
        return None
    value: object = tag.value
    if isinstance(value, int):
        return index(value)
    message = f"TIFF IFD {page.index} needs an integer {tag.name} tag."
    raise RasterFormatError(message)


def sample_tag(page: tifffile.TiffPage, code: int) -> int | float | tuple[int | float, ...] | None:
    """Read an optional scalar or per-sample numeric tag, including byte-valued samples."""
    tag = page.tags.get(code)
    if tag is None:
        return None
    value: object = tag.value
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, bytes):
        return value[0] if len(value) == 1 else tuple(value)
    if isinstance(value, tuple) and all(isinstance(item, (int, float)) for item in value):
        return value
    message = f"TIFF IFD {page.index} needs numeric {tag.name} values."
    raise RasterFormatError(message)


def imagej_labels(tiff: tifffile.TiffFile) -> tuple[str, ...] | None:
    """Read ordered ImageJ plane labels from the bounded IJMetadata tag."""
    if not tiff.is_imagej or (tag := tiff.pages.first.tags.get(50839)) is None:
        return None
    # tifffile decodes IJMetadata when it reads the IFD, including overlays
    # and LUTs. This limit applies to the tag accepted for label inspection.
    metadata: object = tag.value
    if tag.count > _MAX_IMAGEJ_METADATA_BYTES or not isinstance(metadata, dict):
        message = f"ImageJ Labels need a decoded IJMetadata tag of at most {_MAX_IMAGEJ_METADATA_BYTES} bytes."
        raise RasterFormatError(message)
    labels: object = metadata.get("Labels")
    if labels is None:
        return None
    if isinstance(labels, str):
        return (labels,)
    if isinstance(labels, (list, tuple)) and all(isinstance(label, str) for label in labels):
        return tuple(labels)
    message = "ImageJ Labels must contain text entries."
    raise RasterFormatError(message)
