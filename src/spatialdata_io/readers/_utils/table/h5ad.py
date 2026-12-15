"""Read owned H5AD files and preserve categorical palettes during name repair.

Readers select retained columns and reserved names, then add any derived
annotations. Expression normalization follows these mutations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import anndata as ad
import pandas as pd

from spatialdata_io.readers._utils.errors import add_reader_context

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


def read_owned_h5ad(path: ArtifactFile, /, *, context: ReaderErrorContext) -> ad.AnnData:
    """Read an eager H5AD and annotate AnnData decoding failures with the source.

    The reader owns the result and normalizes expression after its final
    mutations. Preserve the original exception type and traceback, including
    registry errors from unknown encodings.
    """
    try:
        return ad.read_h5ad(path)
    except Exception as error:
        add_reader_context(error, context=context, path=path)
        raise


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

    def validate(self, table: ad.AnnData, /, *, context: ReaderErrorContext, path: Path) -> None:
        """Reject detached, redirected or newly claimed palettes on the finished annotations."""
        before = self.owners
        after = self.capture(table).owners
        if before.keys() != after.keys():
            lost = [before[key] for key in sorted(before.keys() - after.keys())]
            gained = [after[key] for key in sorted(after.keys() - before.keys())]
            raise context.error(
                path,
                found=f"changed palette ownership, lost {lost!r}, gained {gained!r}",
                expected="stable categorical palettes, rename source columns and palettes together",
            )
