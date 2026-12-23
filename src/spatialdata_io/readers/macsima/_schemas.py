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
import re
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._utils.errors import ReaderFormatError

if TYPE_CHECKING:
    from collections.abc import Mapping


type ImageType = Literal["stain", "bleach", "autofluorescence"]
type AnnotationProfile = Literal["MICS cycle type", "ScanType"]

_IMAGE_TYPES: Mapping[str, ImageType] = MappingProxyType(
    {
        "AntigenCycle": "stain",
        "BleachCycle": "bleach",
        "S": "stain",
        "B": "bleach",
        "AF": "autofluorescence",
    }
)

# MACSiQView writes exposure times in milliseconds; an absent unit annotation
# is read as milliseconds.
EXPOSURE_UNIT = "ms"
MAX_ID = 2**64 - 1
_MAX_DECIMAL_DIGITS = 4300


def identifier(text: str, field: str) -> int:
    """Accept zero-padded ASCII decimal IDs within the uint64 range."""
    token = text.strip()
    if len(token) <= _MAX_DECIMAL_DIGITS and token.isascii() and token.isdecimal():
        digits = token.lstrip("0") or "0"
        if len(digits) <= len(str(MAX_ID)) and (value := int(digits)) <= MAX_ID:
            return value
    message = f"Expected a decimal {field} in uint64 range. Found {field} {text!r}."
    raise ReaderFormatError(message)


def exposure_ms(text: str | None, unit: str | None) -> float | None:
    """Read optional decimal milliseconds, rounded once to binary64."""
    if text is None:
        return None
    if unit not in (None, EXPOSURE_UNIT):
        message = f"Expected ms. Found exposure unit {unit!r}."
        raise ReaderFormatError(message)
    if re.fullmatch(r"[+-]?(?:[0-9]+(?:[.][0-9]*)?|[.][0-9]+)(?:[eE][+-]?[0-9]+)?", text.strip()):
        value = float(text)
        if math.isfinite(value) and value >= 0:
            return value
    message = f"Expected finite nonnegative decimal milliseconds. Found exposure {text!r}."
    raise ReaderFormatError(message)


def normalize_image_type(value: str) -> ImageType | None:
    """Keep unknown codes separate from roles even when the literal code is 'stain'."""
    return _IMAGE_TYPES.get(value)
