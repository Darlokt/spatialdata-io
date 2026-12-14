"""MACSiQView annotation vocabularies, units, and the channel-table contract.

Both Image discriminators use the same acquisition code mapping.
Keep unfamiliar codes as text without assigning them a scientific role.
Parse padded decimal cycle and ROI identifiers as exact uint64 values.
ExposureTime and Exposure time denote milliseconds in the examples.
The reader assumes milliseconds when no unit is present and represents
missing values separately from zero. The Arrow schema fixes the column
order, types and optional fields of each eager channel table.

References
----------
- `OMAP-10 MICS measurements <https://doi.org/10.5281/zenodo.18196366>`_
- `OMAP-23 ScanType measurements <https://doi.org/10.5281/zenodo.18196452>`_
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import pyarrow as pa

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError, warn_user

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


type ImageType = Literal["stain", "bleach", "autofluorescence"]
type AcquisitionProfile = Literal["MICS cycle type", "ScanType"]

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


@dataclass(frozen=True, slots=True)
class ChannelMetadata:
    """Acquisition annotations of one channel, normalized across profiles.

    ``marker`` retains the unsuffixed biological name. Cycles and ROI
    identifiers are nonnegative uint64 values and ``exposure_ms`` is in milliseconds.
    """

    marker: str
    cycle: int
    image_type: str
    well: str | None
    roi_id: int | None
    fluorophore: str | None
    clone: str | None
    exposure_ms: float | None


CHANNEL_SCHEMA = pa.schema(
    [
        pa.field("marker", pa.string(), nullable=False),
        pa.field("cycle", pa.uint64(), nullable=False),
        pa.field("image_type", pa.string(), nullable=False),
        pa.field("well", pa.string()),
        pa.field("roi_id", pa.uint64()),
        pa.field("fluorophore", pa.string()),
        pa.field("clone", pa.string()),
        pa.field("exposure_ms", pa.float64()),
    ]
)
MAX_ID = 2**64 - 1
_MAX_DECIMAL_DIGITS = 4300


def identifier(text: str, field: str, *, context: ReaderErrorContext, path: Path) -> int:
    """Accept zero-padded ASCII decimal IDs within the uint64 range."""
    token = text.strip()
    if len(token) <= _MAX_DECIMAL_DIGITS and token.isascii() and token.isdecimal():
        digits = token.lstrip("0") or "0"
        if len(digits) <= len(str(MAX_ID)) and (value := int(digits)) <= MAX_ID:
            return value
    raise ReaderFormatError(
        context=context, path=path, found=f"{field} {text!r}", expected=f"a decimal {field} in uint64 range"
    )


def exposure_ms(text: str | None, unit: str | None, *, context: ReaderErrorContext, path: Path) -> float | None:
    """Read optional decimal milliseconds, rounded once to binary64."""
    if text is None:
        return None
    if unit not in (None, EXPOSURE_UNIT):
        raise ReaderFormatError(context=context, path=path, found=f"exposure unit {unit!r}", expected="ms")
    if re.fullmatch(r"[+-]?(?:[0-9]+(?:[.][0-9]*)?|[.][0-9]+)(?:[eE][+-]?[0-9]+)?", text.strip()):
        value = float(text)
        if math.isfinite(value) and value >= 0:
            return value
    raise ReaderFormatError(
        context=context, path=path, found=f"exposure {text!r}", expected="finite nonnegative decimal milliseconds"
    )


def normalize_image_type(value: str, *, context: ReaderErrorContext, path: Path) -> ImageType | None:
    """Keep unknown codes separate from roles even when the literal code is 'stain'."""
    role = _IMAGE_TYPES.get(value)
    if role is None:
        warn_user(f"{context.describe(path=path)} has unknown image type {value!r}. Keeping the original label.")
    return role
