"""Read selected transcriptomic Stereo-seq products from one SAW run.

``stereoseq`` links raw and derived tables to their independent targets and
registers selected images in the chip frame when calibration is available.

References
----------
- `SAW 8.2 count outputs
  <https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/analysis/outputs/count-outputs>`_
- `STOmics gene expression format
  <https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/advanced/expression-matrix-format>`_
"""

from __future__ import annotations

from spatialdata_io.readers.stereoseq._reader import stereoseq

__all__ = ["stereoseq"]
