"""Validate SpatialData element names and repair names imported from files.

Element names are unique across element types under ``str.lower()``. They
allow Unicode letters and numbers, underscores, hyphens and dots. Empty
names, ``.``, ``..`` and a leading double underscore are reserved. AnnData
``obs`` and ``var`` columns additionally reserve ``_index``.

Reject invalid caller choices. For names derived from files, warn about
repairs and keep valid names available before allocating replacements.
Check collisions again when combining independently named products.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._utils.errors import warn_user

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Sequence

    import anndata as ad

_RULE = "nonempty, only alphanumeric characters, '_', '-' or '.', not '.' or '..', and not starting with '__'"
_FALLBACK = "unnamed"
_INDEX_COLUMN = "_index"
# Unicode \w accepts str.isalnum() characters and underscore.
_INVALID_CHARACTER = re.compile(r"[^\w.-]")
_LEADING_UNDERSCORES = re.compile(r"^_{2,}")


def contains_element_name(names: Iterable[str], name: str, /) -> bool:
    """Check a single candidate against an existing namespace using SpatialData's lowercase rule."""
    key = name.lower()
    return any(existing.lower() == key for existing in names)


def colliding_element_names(names: Iterable[str], /) -> list[str]:
    """Return the sorted distinct spellings that collide in SpatialData's element namespace.

    Readers supply the final names of every selected product before constructing elements.
    Repeating the exact same spelling also creates a collision.
    """
    first: dict[str, str] = {}
    conflicts: set[str] = set()
    for name in names:
        folded = name.lower()
        if folded in first:
            conflicts.update((first[folded], name))
        else:
            first[folded] = name
    return sorted(conflicts)


def _follows_rule(name: str) -> bool:
    """Return whether ``name`` satisfies SpatialData's element-name rule."""
    return (
        bool(name) and name not in {".", ".."} and not name.startswith("__") and _INVALID_CHARACTER.search(name) is None
    )


def _repair(value: str) -> str:
    """Apply the character, leading-underscore and empty-name repairs to ``value``."""
    name = _INVALID_CHARACTER.sub("_", value)
    name = _LEADING_UNDERSCORES.sub("_", name)
    return _FALLBACK if name in {"", ".", ".."} else name


def _remedy(parameter: str | None) -> str:
    """Return the warning sentence telling the user how to choose a name."""
    if parameter is None:
        return "Rename the source files to choose the name explicitly."
    return f"Pass {parameter} to choose the name explicitly."


def validate_element_name(name: object, /, *, parameter: str, reserved: Collection[str] = ()) -> str:
    """Validate an explicit name against the element rules and reserved names.

    Use ``parameter`` to identify the option in errors. Non-string names raise
    ``TypeError`` and invalid or reserved names raise ``ValueError``.
    """
    if not isinstance(name, str):
        message = f"{parameter} must be a string; found {type(name).__name__}."
        raise TypeError(message)

    if not _follows_rule(name):
        message = f"{parameter} must be a valid SpatialData element name: {_RULE}; found {name!r}."
        raise ValueError(message)

    if contains_element_name(reserved, name):
        message = (
            f"{parameter} must be a valid SpatialData element name other than {sorted(reserved)!r} in any letter "
            f"case, because SpatialData compares element names case-insensitively; found {name!r}."
        )
        raise ValueError(message)

    return name


def sanitize_element_name(value: str, /, *, source: str, parameter: str | None, reserved: Collection[str] = ()) -> str:
    """Return a usable element name derived from a source string.

    Replace forbidden characters with underscores and collapse repeated
    leading underscores. Empty and dot-only special names become ``unnamed``.
    Avoid reserved names ignoring case. If the name changes, warn with the
    original and replacement and identify the override option when available.
    """
    reserved_names = {reserved_name.lower() for reserved_name in reserved}
    if _follows_rule(value) and value.lower() not in reserved_names:
        return value

    name = _repair(value)
    while name.lower() in reserved_names:
        name = _FALLBACK if name == "_" else f"{name}_"

    warn_user(f"{source} {value!r} is not a usable SpatialData element name; using {name!r}. {_remedy(parameter)}")
    return name


def sanitize_column_names(
    columns: Sequence[str], /, *, source: str, reserved: Collection[str] = (), kind: Literal["column", "uns"] = "column"
) -> list[str]:
    """Return valid, case-insensitively unique names in source order.

    Exact duplicates raise ``ValueError``. Preserve exact reserved spellings,
    then the first usable spelling of each other name. Repair the remaining
    names with numbered suffixes as needed, reporting all changes in one
    warning. For top-level ``uns`` keys, ``_index`` is allowed.
    """
    counts = Counter(columns)
    duplicates = sorted(name for name, count in counts.items() if count > 1)
    if duplicates:
        message = f"{source} has duplicate {'column names' if kind == 'column' else 'names'} {duplicates!r}."
        raise ValueError(message)

    # Reserve valid source names before assigning suffixes. A repaired name
    # must not displace a valid column appearing later in the header.
    forbidden = _INDEX_COLUMN if kind == "column" else None
    taken = {name.lower() for name in reserved}
    reserved_names = frozenset(reserved)
    kept: list[bool] = []
    for name in columns:
        keep = name in reserved_names or (_follows_rule(name) and name != forbidden and name.lower() not in taken)
        if keep:
            taken.add(name.lower())
        kept.append(keep)

    result: list[str] = []
    renamed: list[tuple[str, str]] = []
    for name, keep in zip(columns, kept, strict=True):
        if keep:
            result.append(name)
            continue

        repaired = _repair(name)
        candidate = "index" if repaired == forbidden else repaired
        # "_" plus a suffix would start with "__", so "_" is numbered "_1", "_2", ...
        stem, counter = ("" if candidate == "_" else candidate), 1
        while candidate.lower() in taken:
            candidate, counter = f"{stem}_{counter}", counter + 1
        taken.add(candidate.lower())
        result.append(candidate)
        renamed.append((name, candidate))

    if renamed:
        pairs = ", ".join(f"{name!r} -> {candidate!r}" for name, candidate in renamed)
        problem, remedy = (
            ("column names that a SpatialData table does not accept", "Rename the source columns")
            if kind == "column"
            else ("names that a SpatialData table does not accept as uns keys", "Rename them in the source")
        )
        warn_user(f"{source} has {problem}; using {pairs}. {remedy} to choose the names explicitly.")
    return result


def sanitize_uns_keys(table: ad.AnnData, /, *, source: str, reserved: Collection[str] = ()) -> None:
    """Repair top-level ``uns`` keys in place on a reader-owned AnnData.

    Apply :func:`sanitize_column_names` while keeping the insertion order,
    value identities and nested keys intact.
    """
    keys = sanitize_column_names(list(table.uns), source=source, reserved=reserved, kind="uns")
    if keys == list(table.uns):
        return
    values = list(table.uns.values())
    table.uns.clear()
    table.uns.update(zip(keys, values, strict=True))
