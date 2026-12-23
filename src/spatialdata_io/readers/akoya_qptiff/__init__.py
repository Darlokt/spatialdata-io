"""Read processed Akoya PhenoCycler and PerkinElmer QPI scans.

The public entry point :func:`akoya_qptiff` accepts an individual scan or a
directory of regions and returns full-resolution measurements and any explicitly
associated instance masks.
"""

from __future__ import annotations

from spatialdata_io.readers.akoya_qptiff._reader import akoya_qptiff

__all__ = ["akoya_qptiff"]
