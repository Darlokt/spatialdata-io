"""Validate element and feature selection before discovering dataset contents.

Element choices form a fixed vocabulary. Feature names and identifiers
keep their spelling and order until the reader checks the source axes.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal


def select_elements[T: str](
    elements: Sequence[T] | Literal["all"] | None, choices: tuple[str, ...]
) -> frozenset[T] | Literal["all"] | None:
    """Preserve defaults and discovery, or require distinct known product names."""
    if elements is None:
        return None
    if isinstance(elements, str):
        if elements == "all":
            return "all"
        message = "elements must be 'all' or a sequence of element names."
        raise TypeError(message)

    if (
        isinstance(elements, bytes)
        or not isinstance(elements, Sequence)
        or not all(isinstance(item, str) for item in elements)
    ):
        message = "elements must be a sequence of strings or 'all'."
        raise TypeError(message)

    selected = frozenset(elements)
    if not selected or len(selected) != len(elements):
        message = "elements must contain distinct names and cannot be empty."
        raise ValueError(message)
    if unknown := selected.difference(choices):
        message = f"Unknown elements {sorted(unknown)!r}. Choose from {choices} or pass 'all' alone."
        raise ValueError(message)

    return selected


def select_names(values: Sequence[str] | None, option: str) -> tuple[str, ...] | None:
    """Keep distinct nonempty names in caller order with their original spelling."""
    if values is None:
        return None
    if (
        isinstance(values, (str, bytes))
        or not isinstance(values, Sequence)
        or not all(isinstance(v, str) for v in values)
    ):
        message = f"{option} requires a sequence of names."
        raise TypeError(message)
    names = tuple(values)
    if not names or any(not value.strip() for value in names) or len(set(names)) != len(names):
        message = f"{option} requires distinct nonempty names."
        raise ValueError(message)
    return names


def select_feature_types(values: Sequence[str] | Literal["all"] | None) -> tuple[str, ...] | Literal["all"] | None:
    """Reserve scalar ``"all"`` for every matrix type, including controls."""
    if isinstance(values, str) and values == "all":
        return "all"
    names = select_names(values, "feature_types")
    if names is not None and "all" in names:
        message = "Pass feature_types='all' alone to include all types."
        raise ValueError(message)
    return names
