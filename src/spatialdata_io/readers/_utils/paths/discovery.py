"""List local paths and select unique candidates before artifact validation.

Readers filter the names by format. Selection consumes each iterable once
and returns the original path without checking its kind or resolving links.
Multiple matches raise ``ReaderFormatError`` listing conflicts in lexical order.
Listing errors propagate with the reader and search path attached.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError, add_reader_context
from spatialdata_io.readers._utils.paths.artifacts import _missing_error

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

# macOS writes "._<name>" AppleDouble metadata companions on foreign volumes.
_APPLE_DOUBLE_PREFIX = "._"


def _unique_candidate(
    paths: Iterable[Path],
    *,
    context: ReaderErrorContext,
    search_path: Path,
    expected: str,
) -> Path | None:
    """Return the only candidate, ``None`` when there is none, and reject several."""
    try:
        candidates = tuple(paths)
    except OSError as error:
        add_reader_context(error, context=context, path=search_path)
        raise
    if len(candidates) > 1:
        rendered = ", ".join(repr(str(path)) for path in sorted(candidates, key=Path.as_posix))
        raise ReaderFormatError(
            context=context,
            found=f"{len(candidates)} candidates ({rendered})",
            expected=expected,
            path=search_path,
        )
    return candidates[0] if candidates else None


def _raise(error: OSError) -> None:
    """Let :func:`os.walk` propagate a listing failure instead of skipping the directory."""
    raise error


def _walk(directory: Path, *, enter_hidden_directories: bool) -> Iterator[Path]:
    """Walk entries below the root, skipping AppleDouble names and never following directory links."""
    for parent, directories, files in os.walk(directory, onerror=_raise):
        # Pruning in place stops the walk from descending into AppleDouble entries.
        directories[:] = [name for name in directories if not name.startswith(_APPLE_DOUBLE_PREFIX)]
        base = Path(parent)
        yield from (base / name for name in directories)
        yield from (base / name for name in files if not name.startswith(_APPLE_DOUBLE_PREFIX))
        if not enter_hidden_directories:
            # Listed above, but never entered, so an unreadable one cannot fail the walk.
            directories[:] = [name for name in directories if not name.startswith(".")]


def list_directory(
    directory: Path,
    /,
    *,
    context: ReaderErrorContext,
    recursive: bool = False,
    enter_hidden_directories: bool = True,
) -> tuple[Path, ...]:
    """List entry paths in POSIX lexical order, omitting AppleDouble names (``._*``).

    Recursive searches list symlinked directories without descending into them.
    Set ``enter_hidden_directories=False`` to apply the same rule to hidden
    directories. This option requires ``recursive=True``. Hidden files remain
    visible in all visited directories.
    """
    if not (recursive or enter_hidden_directories):
        message = "enter_hidden_directories=False requires recursive=True."
        raise ValueError(message)
    try:
        if recursive:
            entries = _walk(directory, enter_hidden_directories=enter_hidden_directories)
        else:
            entries = (path for path in directory.iterdir() if not path.name.startswith(_APPLE_DOUBLE_PREFIX))
        return tuple(sorted(entries, key=Path.as_posix))
    except OSError as error:
        add_reader_context(error, context=context, path=directory)
        raise


def require_unique_path(
    paths: Iterable[Path],
    /,
    *,
    context: ReaderErrorContext,
    search_path: Path,
) -> Path:
    """Return the only candidate or raise ``FileNotFoundError`` if none match.

    Use ``search_path`` as the reported location for missing or ambiguous inputs.
    """
    candidate = _unique_candidate(paths, context=context, search_path=search_path, expected="exactly one candidate")
    if candidate is None:
        raise _missing_error(
            context=context,
            path=search_path,
            found="no candidates",
            expected="exactly one candidate",
        )
    return candidate


def optional_unique_path(
    paths: Iterable[Path],
    /,
    *,
    context: ReaderErrorContext,
    search_path: Path,
) -> Path | None:
    """Return the only candidate or ``None`` if none match. Ambiguity is an error."""
    return _unique_candidate(paths, context=context, search_path=search_path, expected="zero or one candidate")
