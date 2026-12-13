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

    def time_all_io(self) -> None:
        """Discover and persist every available product, including optional images."""
        with TemporaryDirectory() as output:
            xenium(self.root, elements="all").write(Path(output) / "all.zarr")

    def peakmem_all_io(self) -> None:
        """Measure peak memory for the same all-products conversion."""
        self.time_all_io()

    def time_analysis(self) -> SpatialData:
        """Load the selected table with all supplied secondary analysis."""
        if not any((self.root / name).exists() for name in ("analysis", "analysis.tar.gz")):
            raise NotImplementedError
        return xenium(self.root, elements=("table",), table_target=None, analysis=True)

    def time_explorer_io(self) -> None:
        """Decode every Explorer event into a fresh store when available."""
        if not (self.root / "transcripts.zarr.zip").is_file():
            raise NotImplementedError
        with TemporaryDirectory() as output:
            xenium(self.root, elements=("transcripts",), transcripts_source="explorer").write(
                Path(output) / "events.zarr"
            )

    def peakmem_explorer_io(self) -> None:
        """Measure the high-water mark of Explorer conversion."""
        self.time_explorer_io()
