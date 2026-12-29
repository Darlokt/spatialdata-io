"""Read the supported fields of ``images.csv`` with their declared Arrow types.

One binary stream owns header inspection and the projected read. Arrow checks
the width of each record and parses supported fields in every row. It skips
decoding and NUL checks on extra fields. The schema validates
every image identity, then the dimensions and extents of the selected images.
The file is closed on success and failure. Each grid reconciles CSV, OME and
embedded declarations in memory without inspecting mask pixels. A complete
XY pair from ``images.csv`` takes precedence over H5AD extents, followed
by the image OME spacing. Mask OME sizes serve only as consistency checks.

References
----------
https://bodenmillergroup.github.io/steinbock/latest/file-types/
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import pyarrow.csv as pacsv

from spatialdata_io.readers._utils.csv.header import csv_header
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderFormatError, reading
from spatialdata_io.readers._utils.image.ome import require_matching_pixel_sizes
from spatialdata_io.readers.steinbock._schemas import (
    IMAGE_METADATA_CONTEXT,
    image_metadata_types,
    normalize_image_metadata,
)

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.steinbock._layout import Acquisition
    from spatialdata_io.readers.steinbock._schemas import ImageMetadata


def read_image_metadata(path: ArtifactFile, selected: set[str]) -> dict[str, ImageMetadata]:
    """Return the normalized ``images.csv`` records of the ``selected`` image names."""
    with reading(IMAGE_METADATA_CONTEXT, path):
        with open_csv_stream(path) as source:
            types = image_metadata_types(csv_header(source))
            source.seek(0)
            table = pacsv.read_csv(
                source,
                read_options=pacsv.ReadOptions(use_threads=False),
                parse_options=pacsv.ParseOptions(newlines_in_values=True),
                # Only an empty extent is missing; an empty image name stays an empty string.
                convert_options=pacsv.ConvertOptions(
                    column_types=types, include_columns=types.names, null_values=[""], strings_can_be_null=False
                ),
            )
        return normalize_image_metadata(table, selected)


type _Source = Literal["images.csv", "H5AD", "image OME"]
# In order of preference. Mask spacing constrains these sources but cannot calibrate a grid.
CALIBRATION_SOURCES: dict[_Source, str] = {"images.csv": "images_csv", "H5AD": "h5ad", "image OME": "image_ome"}


@dataclass(frozen=True, slots=True)
class Calibration:
    """Complete XY spacing in micrometres per pixel and its origin."""

    source: _Source
    spacing: tuple[float, float]


@dataclass(slots=True)
class Grid:
    """Collect calibration evidence for one acquisition in native YX order.

    Each source must agree with all preceding declarations. The reader can
    update calibration while reconciling embedded H5AD metadata, so raster
    transforms are built only after the table is inspected.
    """

    acquisition: Acquisition
    shape: tuple[int, int]
    image_channels: int | None = None
    input_channels: int | None = field(default=None, init=False)
    _sizes: dict[str, tuple[float | None, float | None]] = field(default_factory=dict, init=False)

    @property
    def calibration(self) -> Calibration | None:
        """Choose the first complete source independently of inspection order."""
        for source in CALIBRATION_SOURCES:
            x, y = self._sizes.get(source, (None, None))
            if x is not None and y is not None:
                return Calibration(source, (x, y))
        return None

    @property
    def frame(self) -> str:
        """Keep independent local origins distinct even for equal scales."""
        if self.calibration is None:
            return f"pixels_{self.acquisition.token}"
        return f"um_{self.acquisition.token}" if self.acquisition.multiple else "global"

    def add_metadata(self, row: ImageMetadata, *, source: Literal["images.csv", "H5AD"]) -> None:
        """Compare input channel counts across declarations, allowing filtered OME planes."""
        if row.shape != self.shape or (self.input_channels is not None and row.count != self.input_channels):
            channels = f" and images.csv num_channels {self.input_channels}" if self.input_channels is not None else ""
            message = (
                f"Expected raster YX {self.shape}{channels}. "
                f"Found {source} {self.acquisition.name} YX {row.shape}, num_channels {row.count}."
            )
            raise ReaderFormatError(message)
        if self.image_channels is not None and self.image_channels > row.count:
            message = (
                f"Expected at most num_channels={row.count} planes for {self.acquisition.name}. "
                f"Found {self.image_channels} in the OME image."
            )
            raise ReaderFormatError(message)
        self.input_channels = row.count
        if row.spacing_um is not None:
            self.add_sizes(row.spacing_um, source=source)

    def add_sizes(self, sizes: tuple[float | None, float | None], *, source: _Source | Literal["mask OME"]) -> None:
        """Check all overlapping axes and the full extent of each usable calibration."""
        for origin, reference in self._sizes.items():
            try:
                require_matching_pixel_sizes(sizes, reference, axes="xy")
            except ReaderFormatError as error:
                error.add_note(f"Comparing {source} and {origin} for {self.acquisition.name}")
                raise

        self._sizes[source] = sizes
        x, y = sizes
        if x is None or y is None or source == "mask OME":
            return
        for axis, n, s in zip("XY", reversed(self.shape), (x, y), strict=True):
            if s * 0.5 <= 0 or not math.isfinite(n * s):
                message = (
                    f"Expected positive finite first pixel centre and outer edge. "
                    f"Found {self.acquisition.name} {source} {axis} size {n}, spacing {s}."
                )
                raise ReaderFormatError(message)
