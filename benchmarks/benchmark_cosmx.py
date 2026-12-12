"""Measure CosMx construction and conversion on a caller-supplied flat export.

Set SPATIALDATA_IO_COSMX_BENCHMARK to one acquisition containing the matrix,
metadata, transcripts, composites and matching masks. Use separate runs for
plain CSV, record-aligned gzip members and single-stream gzip.
"""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal

from spatialdata_io import cosmx

if TYPE_CHECKING:
    from spatialdata import SpatialData

    from spatialdata_io.readers.cosmx._layout import Element


class IOBenchmarkCosmx:
    """Compare complete conversion with the cost of each independent product."""

    timeout = 3600
    repeat = 3
    number = 1
    warmup_time = 0
    processes = 1
    params = ("all", "table", "transcripts", "composite_images", "cell_labels")
    param_names = ("product",)

    def setup(self, _product: Element | Literal["all"]) -> None:
        """Resolve the same export for each selection."""
        self.root = Path(os.environ["SPATIALDATA_IO_COSMX_BENCHMARK"]).resolve(strict=True)

    def time_read(self, product: Element | Literal["all"]) -> SpatialData:
        """Construct selected elements without computing lazy payloads."""
        if product == "all":
            return cosmx(self.root, elements=("table", "transcripts", "composite_images", "cell_labels"))
        return cosmx(self.root, elements=(product,))

    def time_io(self, product: Element | Literal["all"]) -> None:
        """Write to a fresh temporary store and clean it up."""
        with TemporaryDirectory() as output:
            self.time_read(product).write(Path(output) / "cosmx.zarr")

    def peakmem_io(self, product: Element | Literal["all"]) -> None:
        """Measure peak memory for the same conversion."""
        self.time_io(product)
