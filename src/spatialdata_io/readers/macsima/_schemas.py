"""MACSiQView annotation vocabularies, identifiers and exposure units.

Both Image discriminators use the same acquisition code mapping.
Keep unfamiliar codes as text without assigning them a scientific role.
Parse padded decimal cycle and ROI identifiers as exact uint64 values.
ExposureTime and Exposure time denote milliseconds in the examples.
The reader assumes milliseconds when no unit is present and represents
missing values separately from zero.

References
----------
- `OMAP-10 MICS measurements <https://doi.org/10.5281/zenodo.18196366>`_
- `OMAP-23 ScanType measurements <https://doi.org/10.5281/zenodo.18196452>`_
"""

from __future__ import annotations

import math
from decimal import Decimal, InvalidOperation
from typing import Literal

from spatialdata_io.readers._utils.errors import ReaderFormatError

type ImageType = Literal["stain", "bleach", "autofluorescence"]
type AnnotationProfile = Literal["MICS cycle type", "ScanType"]

_IMAGE_TYPES: dict[str, ImageType] = {
    "AntigenCycle": "stain",
    "BleachCycle": "bleach",
    "S": "stain",
    "B": "bleach",
    "AF": "autofluorescence",
}

MAX_ID = 2**64 - 1


def identifier(text: str, field: str) -> int:
    """Accept zero-padded ASCII decimal IDs within the uint64 range."""
    token = text.strip()
    if token.isascii() and token.isdecimal():
        digits = token.lstrip("0") or "0"
        if len(digits) <= len(str(MAX_ID)) and (value := int(digits)) <= MAX_ID:
            return value
    message = f"Expected a decimal {field} in uint64 range. Found {field} {text[:64]!r}."
    raise ReaderFormatError(message)


def _decimal(text: str, field: str) -> Decimal:
    """Parse finite ASCII decimals without Python's digit separators or binary rounding."""
    token = text.strip()
    message = f"Expected a finite decimal {field}. Found {text[:64]!r}."
    if not token.isascii() or "_" in token:
        raise ReaderFormatError(message)
    try:
        value = Decimal(token)
    except InvalidOperation as error:
        raise ReaderFormatError(message) from error
    if not value.is_finite():
        raise ReaderFormatError(message)
    return value


def pixel_offset(text: str) -> int:
    """Check integrality before conversion to avoid rounding fractional positions."""
    value = _decimal(text, "plane position")
    if value.copy_abs() >= 2**53 or value != value.to_integral_value():
        message = f"Expected an integral pixel position with magnitude below 2**53. Found {text[:64]!r}."
        raise ReaderFormatError(message)
    return int(value)


def exposure_ms(text: str, unit: str | None) -> float:
    """Read decimal milliseconds, preserving the distinction between zero and underflow."""
    if unit not in (None, "ms"):
        message = f"Expected ms. Found exposure unit {unit!r}."
        raise ReaderFormatError(message)
    value = _decimal(text, "exposure")
    result = float(value)
    if value < 0 or not math.isfinite(result) or (result == 0 and value != 0):
        message = f"Expected representable nonnegative milliseconds. Found exposure {text[:64]!r}."
        raise ReaderFormatError(message)
    return result


def normalize_image_type(value: str) -> ImageType | None:
    """Keep unknown codes separate from roles even when the literal code is 'stain'."""
    return _IMAGE_TYPES.get(value)
