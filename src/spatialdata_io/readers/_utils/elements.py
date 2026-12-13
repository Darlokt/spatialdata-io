"""Validate the public selection syntax without interpreting product availability."""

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
