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

from spatialdata_io.readers._utils.csv.header import csv_errors, csv_header
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError, add_reader_context
from spatialdata_io.readers._utils.image.ome import require_matching_pixel_sizes
from spatialdata_io.readers.steinbock._schemas import (
    IMAGE_METADATA_CONTEXT,
    image_metadata_types,
    normalize_image_metadata,
)

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.steinbock._layout import ImageSource, MaskSource
    from spatialdata_io.readers.steinbock._schemas import ImageMetadata


_GRID = ReaderErrorContext("steinbock", "acquisition grid")


def read_image_metadata(path: ArtifactFile, selected: set[str]) -> dict[str, ImageMetadata]:
    """Return the normalized ``images.csv`` records of the ``selected`` image names."""
    try:
        with path.open("rb") as source, csv_errors(context=IMAGE_METADATA_CONTEXT, path=path):
            types = image_metadata_types(csv_header(path, source=source, context=IMAGE_METADATA_CONTEXT), path)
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
    except OSError as error:
        add_reader_context(error, context=IMAGE_METADATA_CONTEXT, path=path)
        raise
    return normalize_image_metadata(table, selected, path)


@dataclass(frozen=True, slots=True)
class Calibration:
    """Complete XY spacing in micrometres per pixel and its origin."""

    source: str
    spacing: tuple[float, float]


@dataclass(slots=True)
class Grid:
    """Collect calibration evidence for one acquisition in native YX order.

    Each source must agree with all preceding declarations. The reader can
    update calibration while reconciling embedded H5AD metadata, so raster
    transforms are built only after the table is inspected.
    """

    acquisition: ImageSource | MaskSource
    shape: tuple[int, int]
    multiple: bool
    calibration: Calibration | None = field(default=None, init=False)
    _count: int | None = field(default=None, init=False)
    _sizes: dict[str, tuple[float | None, float | None]] = field(default_factory=dict, init=False)

    @property
    def frame(self) -> str:
        """Keep independent local origins distinct even for equal scales."""
        if self.calibration is None:
            return f"pixels_{self.acquisition.token}"
        return f"um_{self.acquisition.token}" if self.multiple else "global"

    def add_metadata(self, row: ImageMetadata, *, source: Literal["images.csv", "H5AD"], path: ArtifactFile) -> None:
        """Compare input channel counts across declarations, allowing filtered OME planes."""
        if row.shape != self.shape or (self._count is not None and row.count != self._count):
            raise ReaderFormatError(
                context=_GRID,
                path=path,
                found=f"{source} {self.acquisition.name} YX {row.shape}, num_channels {row.count}",
                expected=f"raster YX {self.shape}"
                + (f" and images.csv num_channels {self._count}" if self._count is not None else ""),
            )
        self._count = row.count
        if row.spacing_um is not None:
            self.add_sizes(row.spacing_um, source=source, path=path)

    def add_sizes(
        self,
        sizes: tuple[float | None, float | None],
        *,
        source: Literal["mask OME", "image OME", "images.csv", "H5AD"],
        path: ArtifactFile,
    ) -> None:
        """Compare overlapping axes and retain one complete XY spacing in micrometres.

        Mask OME spacing only constrains other declarations. Prefer acquisition
        extents over rounded image OME spacing and the CSV over embedded extents.
        """
        for origin, reference in self._sizes.items():
            require_matching_pixel_sizes(
                sizes,
                reference,
                axes="xy",
                context=_GRID,
                path=path,
                expected=f"{source} and {origin} calibration in agreement for {self.acquisition.name}",
            )

        self._sizes[source] = sizes
        x, y = sizes
        if x is None or y is None or source == "mask OME":
            return
        for axis, n, s in zip("XY", reversed(self.shape), (x, y), strict=True):
            if s * 0.5 <= 0 or not math.isfinite(n * s):
                raise ReaderFormatError(
                    context=_GRID,
                    path=path,
                    found=f"{self.acquisition.name} {source} {axis} size {n}, spacing {s}",
                    expected="positive finite first pixel centre and outer edge",
                )

        # Prefer acquisition extents to OME rounding, with the CSV authoritative.
        if (
            self.calibration is None
            or source == "images.csv"
            or (source == "H5AD" and self.calibration.source == "image OME")
        ):
            self.calibration = Calibration(source, (x, y))
