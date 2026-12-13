"""Read Space Ranger Visium HD bins, segmentations and registered images.

Use ``visium_hd`` for one output directory. The native 2 µm grid calibrates
all selected products in a common physical frame, even when only coarser bins,
nucleus counts or images are requested. With no native grid, the default
fits registration from the finest selected bin positions and warns.

References
----------
- `10x Genomics, Space Ranger spatial outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
- `10x Genomics, Space Ranger feature-barcode matrices
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/space-ranger-feature-barcode-matrices>`_
- `10x Genomics, Space Ranger segmented outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/segmented-outputs>`_
"""

from __future__ import annotations

from spatialdata_io.readers.visium_hd._reader import visium_hd

__all__ = ["visium_hd"]
