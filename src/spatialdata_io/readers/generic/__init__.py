"""Generic readers for one caller-selected image or GeoJSON file."""

from __future__ import annotations

from spatialdata_io.readers.generic._reader import generic, geojson, image

__all__ = ["generic", "geojson", "image"]
