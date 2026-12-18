"""Preserve categorical palettes during name repair.

Readers select retained columns and reserved names, then add any derived
annotations. Expression normalization follows these mutations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd

from spatialdata_io.readers._utils.errors import ReaderFormatError

if TYPE_CHECKING:
    from collections.abc import Mapping

    import anndata as ad


@dataclass(frozen=True, slots=True)
class CategoricalPalettes:
    """Track categorical color associations across order-preserving name repairs.

    Capture after removing unneeded source columns. The name sanitizers keep
    columns and top-level uns entries in order, and readers append new entries.
    Their positions therefore identify both sides of each association even
    when both names change. Only names and positions are retained.
    """

    owners: Mapping[tuple[str, int, int], str]

    @classmethod
    def capture(cls, table: ad.AnnData, /) -> CategoricalPalettes:
        """Record which obs and var categories own each top-level colors key."""
        colors = {key.removesuffix("_colors"): i for i, key in enumerate(table.uns) if key.endswith("_colors")}
        owners = {}
        if colors:
            for axis, frame in (("obs", table.obs), ("var", table.var)):
                for column, (name, dtype) in enumerate(frame.dtypes.items()):
                    if name in colors and isinstance(dtype, pd.CategoricalDtype):
                        owners[axis, column, colors[name]] = f"{axis}[{name!r}] and {name}_colors"
        return cls(owners)

    def validate(self, table: ad.AnnData, /) -> None:
        """Reject detached, redirected or newly claimed palettes on the finished annotations."""
        before = self.owners
        after = self.capture(table).owners
        if before.keys() != after.keys():
            lost = [before[key] for key in sorted(before.keys() - after.keys())]
            gained = [after[key] for key in sorted(after.keys() - before.keys())]
            message = (
                f"Expected stable categorical palettes, rename source columns and palettes together. "
                f"Found changed palette ownership, lost {lost!r}, gained {gained!r}."
            )
            raise ReaderFormatError(message)
