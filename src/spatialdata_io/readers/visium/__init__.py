"""Read classic 10x Genomics Visium libraries processed with Space Ranger.

Use ``visium`` for capture spots and registered tissue images. Binned and
segmented Visium HD outputs have a separate reader.
"""

from __future__ import annotations

from spatialdata_io.readers.visium._reader import visium

__all__ = ["visium"]
