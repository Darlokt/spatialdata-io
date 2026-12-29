"""Validate selection options before discovering dataset contents.

Element choices form a fixed vocabulary. Names and indices keep their
order until the reader applies its own vocabulary, ranges and ordering.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal


def select_elements[T: str](
    elements: Sequence[T] | Literal["all"] | None, choices: tuple[str, ...]
) -> frozenset[T] | Literal["all"] | None:
    """Preserve defaults and discovery, or require distinct known product names."""
    if isinstance(elements, str):
        if elements == "all":
            return "all"
        message = "elements must be 'all' or a sequence of element names."
        raise TypeError(message)

    names = _distinct(elements, "elements", str)
    if names is None:
        return None
    selected = frozenset(names)
    if unknown := selected.difference(choices):
        message = f"Unknown elements {sorted(unknown)!r}. Choose from {choices} or pass 'all' alone."
        raise ValueError(message)

    return selected


def _distinct[T: str | int](values: Sequence[T] | None, option: str, kind: type[str | int]) -> tuple[T, ...] | None:
    """Freeze a nonempty selection, excluding booleans from integer selectors."""
    if values is None:
        return None
    if isinstance(values, str | bytes) or not isinstance(values, Sequence):
        message = f"{option} requires a sequence."
        raise TypeError(message)
    items = tuple(values)
    if any(isinstance(item, bool) or not isinstance(item, kind) for item in items):
        expected = "strings" if kind is str else "integers"
        message = f"{option} requires a sequence of {expected}."
        raise TypeError(message)
    if not items:
        message = f"{option} cannot be empty."
        raise ValueError(message)
    if len(set(items)) != len(items):
        message = f"{option} must contain distinct values."
        raise ValueError(message)
    return items


def select_names(values: Sequence[str] | None, option: str) -> tuple[str, ...] | None:
    """Keep distinct nonblank names in caller order with their original spelling."""
    names = _distinct(values, option, str)
    if names is not None and any(not name.strip() for name in names):
        message = f"{option} requires nonblank names."
        raise ValueError(message)
    return names


def select_indices(values: Sequence[int] | None, option: str) -> tuple[int, ...] | None:
    """Keep distinct integer indices in caller order. Each reader owns its bounds."""
    return _distinct(values, option, int)


def select_feature_types(values: Sequence[str] | Literal["all"] | None) -> tuple[str, ...] | Literal["all"] | None:
    """Reserve scalar ``"all"`` for every matrix type, including controls."""
    if isinstance(values, str) and values == "all":
        return "all"
    names = select_names(values, "feature_types")
    if names is not None and "all" in names:
        message = "Pass feature_types='all' alone to include all types."
        raise ValueError(message)
    return names
