"""Discover candidate paths without interpreting format or artifact kind."""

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
    """Yield every entry below ``directory``, without following directory symlinks."""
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
    """List the entries of one directory in deterministic lexical order.

    macOS AppleDouble companions, entries whose name starts with ``._``, are
    left out: macOS writes one beside every file it copies to a volume
    without extended attributes, and they hold metadata, never data. Other
    hidden entries are listed.

    Parameters
    ----------
    directory
        Directory to list. Readers pass a validated artifact directory.
    context
        Reader context added to listing failures.
    recursive
        Whether to list the entries of every subdirectory too. Symlinked
        subdirectories are listed but not entered, and AppleDouble
        directories are not entered.
    enter_hidden_directories
        With ``recursive``, whether to enter subdirectories whose name starts
        with ``.``. ``False`` still lists such a directory but none of its
        entries, so an unreadable hidden directory (a cache, a ``.git``
        folder) cannot fail a reader that ignores hidden paths anyway.
        ``directory`` itself is always listed, and hidden files are
        unaffected.

    Returns
    -------
    tuple[Path, ...]
        Entry paths (``directory / name``), files and directories alike,
        sorted by POSIX lexical spelling. They are not resolved, accessed or
        filtered by kind.

    Raises
    ------
    ValueError
        If ``enter_hidden_directories`` is ``False`` without ``recursive``.
    OSError
        If ``directory`` or, with ``recursive``, an entered subdirectory
        cannot be listed. The original exception is retained with reader and
        directory context; no entered directory is skipped silently.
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
    """Return exactly one reader-filtered candidate.

    Parameters
    ----------
    paths
        Reader-filtered candidates. The iterable is consumed exactly once.
        Candidates may be files or directories; selection is kind-agnostic.
    context
        Reader context included in failures.
    search_path
        Directory or tree root that was searched. It is diagnostic context
        only and is not accessed or validated here.

    Returns
    -------
    Path
        Sole candidate without resolution or kind validation. Successful
        selection does not sort.

    Raises
    ------
    FileNotFoundError
        If there are no candidates.
    ReaderFormatError
        If there are multiple candidates. All conflicts are reported in
        deterministic lexical order.
    OSError
        If materializing a filesystem-backed iterable fails. The original
        exception is retained with reader and search-path context.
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
    """Return zero or one reader-filtered candidate.

    Parameters
    ----------
    paths
        Reader-filtered candidates. The iterable is consumed exactly once.
        Candidates may be files or directories; selection is kind-agnostic.
    context
        Reader context included in failures.
    search_path
        Directory or tree root that was searched. It is diagnostic context
        only and is not accessed or validated here.

    Returns
    -------
    Path | None
        ``None`` for no candidates or the sole candidate without resolution or
        kind validation. Successful selection does not sort.

    Raises
    ------
    ReaderFormatError
        If there are multiple candidates. All conflicts are reported in
        deterministic lexical order.
    OSError
        If materializing a filesystem-backed iterable fails. The original
        exception is retained with reader and search-path context.
    """
    return _unique_candidate(paths, context=context, search_path=search_path, expected="zero or one candidate")
