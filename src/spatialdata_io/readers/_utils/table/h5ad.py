"""Repair owned H5AD annotation names and preserve categorical palettes.

Readers select retained columns and reserved names, then add any derived
annotations. Expression normalization follows these mutations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import pandas as pd

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.names import sanitize_column_names, sanitize_uns_keys

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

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


def sanitize_h5ad_names(  # noqa: PLR0913 - Each annotation namespace has distinct reserved names.
    table: ad.AnnData,
    /,
    *,
    source: str,
    reserved_obs: Collection[str],
    reserved_uns: Collection[str],
    reserved_var: Collection[str] = (),
    protect_index: bool = False,
) -> CategoricalPalettes:
    """Repair ``obs``, ``var`` and top-level ``uns`` names in place, preserving order.

    Drop unwanted columns first. Exact reserved names keep their spelling,
    so check for fields the reader would overwrite before calling this function.

    Parameters
    ----------
    table
        Reader-owned, in-memory AnnData with the retained source annotations.
    source
        Reader and artifact description used in name repair warnings.
    reserved_obs, reserved_uns, reserved_var
        Names the reader uses or adds in each namespace. Repairs avoid these
        names case-insensitively. No feature columns are reserved by default.
    protect_index
        If True, reject a repair that creates a new match with the name of
        the corresponding index, even if the values agree. For example,
        ``cell id`` cannot become ``cell_id`` when the index is named ``cell_id``.
        Existing matches are allowed. The default False defers index checks
        to the reader.

    Returns
    -------
    CategoricalPalettes
        Palette ownership before repair. Append derived columns and metadata,
        then call ``palettes.validate(table)`` to detect lost, redirected or
        newly claimed palettes.

    Raises
    ------
    ReaderFormatError
        If a repair creates a protected index match.
    ValueError
        If a source frame contains duplicate column names.

    Notes
    -----
    Check generated columns separately because they are added after repair.
    Readers requiring distinct keys reject every index and column name match
    on the final frames. Readers allowing identical annotations call
    :func:`validate_storage_key` after preparing each frame for storage.
    """
    palettes = CategoricalPalettes.capture(table)
    for slot, axis, reserved in (("obs", table.obs, reserved_obs), ("var", table.var, reserved_var)):
        # Unbacked read_h5ad materializes pandas frames. AnnData also types backed Dataset2D.
        frame = cast("pd.DataFrame", axis)
        columns = list(frame.columns)
        names = sanitize_column_names(columns, source=f"{source} {slot}", reserved=reserved)
        index = frame.index.name
        if protect_index and index in names and index not in columns:
            message = f"Repaired {slot} column {columns[names.index(index)]!r} conflicts with index name {index!r}."
            raise ReaderFormatError(message)
        frame.columns = names
    sanitize_uns_keys(table, source=f"{source} uns", reserved=reserved_uns)
    return palettes


def validate_storage_key(frame: pd.DataFrame, *, slot: str) -> None:
    """Check whether AnnData can store a named index and column under one key.

    Parameters
    ----------
    frame
        Final annotation frame after index changes and dtype conversion.
        The check leaves the frame unchanged.
    slot
        AnnData location to identify in errors, such as ``"obs"`` or ``"var"``.

    Raises
    ------
    ReaderFormatError
        If a column has the exact name of the index but differs in values,
        row order or dtype. An unnamed index or a distinct name needs no check.
    """
    name = frame.index.name
    if name is not None and name in frame and not pd.Series(frame.index, index=frame.index).equals(frame[name]):
        message = (
            f"Expected distinct storage keys or identical annotations. "
            f"Found {slot} index and column sharing {name!r} with different values or dtypes."
        )
        raise ReaderFormatError(message)
