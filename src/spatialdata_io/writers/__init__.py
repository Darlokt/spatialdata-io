"""Write spatial-omics artifacts."""

from __future__ import annotations

from spatialdata_io.writers.atera import write_atera_cell_feature_matrix, write_atera_proseg

__all__ = ["write_atera_cell_feature_matrix", "write_atera_proseg"]
