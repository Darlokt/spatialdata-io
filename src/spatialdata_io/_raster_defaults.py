"""Central defaults for readers that expose generated pyramids or chunk sizes.

This module has no dependencies. Readers, converters, raster option validation
and the lightweight command-line interface import defaults directly from here.
The same value appears at the Python and CLI entry points for each option.
"""

from __future__ import annotations

DEFAULT_TILE_SIZE = 1024
"""Edge of the square y/x tiles of images and labels."""

DEFAULT_CHUNKS: tuple[int, int, int] = (1, DEFAULT_TILE_SIZE, DEFAULT_TILE_SIZE)
"""Image chunks in ``c, y, x`` order: one channel per chunk; labels use the y/x sizes."""

DEFAULT_VOLUME_CHUNKS: tuple[int, int, int, int] = (1, 8, 256, 256)
"""Volume chunks in ``c, z, y, x`` order. Labels use the spatial sizes."""

DEFAULT_SCALE_FACTORS = "auto"
"""Generate levels automatically using the output chunk sizes."""
