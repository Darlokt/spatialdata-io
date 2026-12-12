"""MACSiQView annotation vocabularies, units, and the channel-table contract.

The Image discriminator selects the MICS or ScanType vocabulary.
Keep padded decimal cycle and ROI identifiers exact through uint64.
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

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path


type ImageType = Literal["stain", "bleach", "autofluorescence"]
type AcquisitionProfile = Literal["MICS cycle type", "ScanType"]

_IMAGE_TYPES: Mapping[AcquisitionProfile, Mapping[str, ImageType]] = MappingProxyType(
    {
        "MICS cycle type": MappingProxyType({"AntigenCycle": "stain", "BleachCycle": "bleach"}),
        "ScanType": MappingProxyType({"S": "stain", "B": "bleach", "AF": "autofluorescence"}),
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
    image_type: ImageType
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
    """Parse a padded decimal identifier before any floating-point inference."""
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


def normalize_image_type(
    value: str, *, profile: AcquisitionProfile, context: ReaderErrorContext, path: Path
) -> ImageType:
    """Map one acquisition annotation to the canonical image type."""
    vocabulary = _IMAGE_TYPES[profile]
    if value not in vocabulary:
        raise ReaderFormatError(
            context=context, path=path, found=f"image type {value!r}", expected=f"one of {sorted(vocabulary)}"
        )
    return vocabulary[value]
