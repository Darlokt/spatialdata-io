"""Read 10x Genomics Xenium bundles, post-run images and Explorer selections.

Use ``xenium`` for a bundle rooted at ``experiment.xenium``. To extend an existing
dataset, ``xenium_aligned_image`` registers a standalone image and
``xenium_explorer_selection`` reads exported regions. All three entry points
use the morphology image's calibrated micrometre frame for registered data.
"""

from __future__ import annotations

from spatialdata_io.readers.xenium._aligned import xenium_aligned_image
from spatialdata_io.readers.xenium._reader import xenium
from spatialdata_io.readers.xenium._selection import xenium_explorer_selection

__all__ = ["xenium", "xenium_aligned_image", "xenium_explorer_selection"]
