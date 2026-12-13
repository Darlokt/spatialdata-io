"""Measure the 8 µm filtered HD selection with SPATIALDATA_IO_VISIUM_HD_BENCHMARK."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from spatialdata_io import visium_hd

if TYPE_CHECKING:
    from spatialdata import SpatialData


class IOBenchmarkVisiumHD:
    """Read and persist deposited bin positions without native calibration."""

    timeout = 3600
    repeat = 3
    number = 1

    def setup(self) -> None:
        """Locate the root containing binned_outputs."""
        self.root = Path(os.environ["SPATIALDATA_IO_VISIUM_HD_BENCHMARK"]).resolve(strict=True)

    def time_read(self) -> SpatialData:
        """Load the selected matrix and its points."""
        return visium_hd(self.root, elements=("bins",), bin_sizes=(8,), bin_geometry="source_points")

    def time_convert(self) -> None:
        """Include writing the complete linked product."""
        with TemporaryDirectory() as output:
            self.time_read().write(Path(output) / "bins.zarr")
