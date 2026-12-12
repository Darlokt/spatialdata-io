"""Measure Xenium construction and end-to-end Zarr conversion on the same bundle.

Set SPATIALDATA_IO_XENIUM_BENCHMARK to the directory containing experiment.xenium.
Use an XOA bundle with masks, both boundary files, transcripts and focus images.
Construction leaves pixels and points lazy. Conversion includes their decoding
and compression into a new temporary store for each invocation.
"""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from spatialdata_io import xenium

if TYPE_CHECKING:
    from spatialdata import SpatialData


class IOBenchmarkXenium:
    """Benchmark the same table, masks, polygons, circles, points and focus image."""

    timeout = 3600
    repeat = 3
    number = 1
    warmup_time = 0
    processes = 1

    def setup(self) -> None:
        """Resolve the caller's bundle independently of the ASV working directory."""
        self.root = Path(os.environ["SPATIALDATA_IO_XENIUM_BENCHMARK"]).resolve(strict=True)

    def time_read(self) -> SpatialData:
        """Construct the selected elements without computing lazy payloads."""
        return xenium(
            self.root,
            elements=(
                "table",
                "cell_labels",
                "nucleus_labels",
                "cell_boundaries",
                "nucleus_boundaries",
                "cell_circles",
                "transcripts",
                "morphology_focus",
            ),
        )

    def time_io(self) -> None:
        """Measure reading, writing and cleanup of a fresh store."""
        with TemporaryDirectory() as output:
            self.time_read().write(Path(output) / "xenium.zarr")

    def peakmem_io(self) -> None:
        """Measure the high-water mark of the same conversion."""
        self.time_io()
