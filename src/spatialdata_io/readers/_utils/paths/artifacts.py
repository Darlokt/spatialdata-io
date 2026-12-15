"""Resolve local reader inputs according to who supplied each path.

Dataset names, discovered entries and paths from metadata must lie inside
the dataset root before following symlinks. Strict mode also checks the
resolved target and returns its canonical path. Relaxed mode permits external
targets and keeps the staged name. If the parent resolves outside the root,
the path keeps its original spelling so sibling discovery stays rooted.

Explicit caller options expand ``~`` first. Relative options follow the same
containment checks as dataset paths. Absolute options may point anywhere.
File overrides retain the supplied filename under its resolved parent.
Directory overrides return the owner for validating discovered children.

A missing required path or dangling symlink raises ``FileNotFoundError``.
A directory in place of a file raises ``IsADirectoryError``, and a regular
file in place of a directory raises ``NotADirectoryError``. Containment
violations and special files raise ``ReaderFormatError``. Filesystem failures
carry reader and path context.
"""

from __future__ import annotations

import errno
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NewType

from spatialdata_io.readers._utils.errors import ReaderErrorContext, add_reader_context
from spatialdata_io.readers._utils.paths.discovery import require_unique_path

if TYPE_CHECKING:
    from collections.abc import Iterable

ArtifactDirectory = NewType("ArtifactDirectory", Path)
ArtifactFile = NewType("ArtifactFile", Path)

type PathPolicy = Literal["strict", "relaxed"]
type _PathKind = Literal["file", "directory"]
_EXPECTED_KIND: dict[_PathKind, str] = {"file": "an existing regular file", "directory": "an existing directory"}


@dataclass(frozen=True, slots=True)
class DatasetRoot:
    """A validated dataset directory and its symlink policy.

    Use :meth:`open` to resolve the root once. Use ``caller_file``,
    ``caller_directory`` and ``caller_root`` only for explicit overrides. Paths from metadata
    always go through the dataset methods, even when they are absolute.
    """

    path: ArtifactDirectory
    path_policy: PathPolicy

    @classmethod
    def open(cls, path: str | Path, /, *, context: ReaderErrorContext, path_policy: PathPolicy) -> DatasetRoot:
        """Expand ``~`` and resolve a dataset directory to its canonical target.

        Validate ``path_policy`` before accessing the filesystem. Only the strings
        ``"strict"`` and ``"relaxed"`` are accepted.
        """
        policy = _validate_path_policy(path_policy, context=context)
        return cls(require_directory(Path(path).expanduser(), context=context), policy)

    @classmethod
    def open_input(
        cls, path: str | Path, /, *, context: ReaderErrorContext, path_policy: PathPolicy
    ) -> tuple[DatasetRoot, Path | None]:
        """Open a directory or a direct file's parent and return its caller override.

        The reader assigns the file's role and validates it with caller_file.
        A relative filename stays relative to the newly opened parent.
        """
        policy = _validate_path_policy(path_policy, context=context)
        source = Path(path).expanduser()
        try:
            mode = source.stat().st_mode
        except OSError as error:
            add_reader_context(error, context=context, path=source)
            raise
        if stat.S_ISREG(mode):
            parent = require_directory(source.parent, context=context)
            return cls(parent, policy), source if source.is_absolute() else Path(source.name)
        return cls(require_directory(source, context=context), policy), None

    def file(self, path: str | Path, /, *, context: ReaderErrorContext) -> ArtifactFile:
        """Resolve a required file named by the reader or dataset under this root."""
        lexical = self._lexical(path, context=context)
        return ArtifactFile(self._artifact(lexical, context=context, kind="file"))

    def directory(self, path: str | Path, /, *, context: ReaderErrorContext) -> ArtifactDirectory:
        """Resolve a required directory named by the reader or dataset under this root."""
        lexical = self._lexical(path, context=context)
        return ArtifactDirectory(self._artifact(lexical, context=context, kind="directory"))

    def optional_file(self, path: str | Path, /, *, context: ReaderErrorContext) -> ArtifactFile | None:
        """Resolve a dataset file or return ``None`` for a missing final entry.

        The parent must exist and satisfy the root policy. A dangling symlink
        or an existing entry of the wrong kind is an error.
        """
        result = self._optional(path, context=context, kind="file")
        return None if result is None else ArtifactFile(result)

    def optional_directory(self, path: str | Path, /, *, context: ReaderErrorContext) -> ArtifactDirectory | None:
        """Resolve a dataset directory or return ``None`` for a missing final entry.

        The same parent, symlink and entry checks apply as in :meth:`optional_file`.
        """
        result = self._optional(path, context=context, kind="directory")
        return None if result is None else ArtifactDirectory(result)

    def caller_file(self, path: str | Path, /, *, context: ReaderErrorContext) -> ArtifactFile:
        """Validate a file override, preserving the caller's filename and suffix.

        Only absolute overrides may bypass the dataset root's containment checks.
        """
        supplied = Path(path).expanduser()
        if supplied.is_absolute():
            _require_kind(supplied, context=context, kind="file")
            lexical = supplied
        else:
            lexical = self._lexical(supplied, context=context)
            self._target(lexical, context=context, kind="file")
        parent = _resolve_existing(lexical.parent, context=context, expected="an existing parent directory")
        return ArtifactFile(parent / lexical.name)

    def caller_directory(
        self, path: str | Path, /, *, context: ReaderErrorContext
    ) -> tuple[DatasetRoot, ArtifactDirectory]:
        """Return the root for validating children and the directory to list.

        Relative overrides remain in this project. An absolute override
        establishes its own boundary at the selected directory's target.
        """
        supplied = Path(path).expanduser()
        if supplied.is_absolute():
            owner = self.caller_root(supplied, context=context)
            return owner, owner.path
        return self, self.directory(supplied, context=context)

    def caller_root(self, path: str | Path, /, *, context: ReaderErrorContext) -> DatasetRoot:
        """Open an independent caller-selected root, checking relative paths against this dataset."""
        supplied = Path(path).expanduser()
        if supplied.is_absolute():
            return DatasetRoot(require_directory(supplied, context=context), self.path_policy)
        return self.subroot(supplied, context=context)

    def subroot(self, path: str | Path, /, *, context: ReaderErrorContext) -> DatasetRoot:
        """Open an independent root named by the dataset, inheriting its symlink policy."""
        lexical = self._lexical(path, context=context)
        target = self._target(lexical, context=context, kind="directory")
        return DatasetRoot(ArtifactDirectory(target), self.path_policy)

    def unique_file(self, paths: Iterable[Path], /, *, context: ReaderErrorContext) -> ArtifactFile:
        """Require one file from a dataset-wide search and validate it under this root."""
        return self.file(require_unique_path(paths, context=context, search_path=self.path), context=context)

    def _lexical(self, supplied: str | Path, *, context: ReaderErrorContext) -> Path:
        """Join ``supplied`` to ``root`` and reject a spelling that leaves it, without filesystem access."""
        lexical = (self.path / supplied).absolute()
        # Collapse ``.`` and ``..`` without resolving symlinks or requiring existence.
        normalized = Path(os.path.normpath(lexical))
        if not normalized.is_relative_to(self.path):
            raise context.error(
                lexical,
                found=f"a path lexically outside the dataset root at {str(normalized)!r}",
                expected=f"a path contained by dataset root {str(self.path)!r}",
            )
        return lexical

    def _require_contained_target(self, lexical: Path, target: Path, *, context: ReaderErrorContext) -> None:
        """Require a resolved dataset target to stay inside a strict root."""
        if self.path_policy == "strict" and not target.is_relative_to(self.path):
            raise context.error(
                lexical,
                found=f"a path resolving outside the dataset root to {str(target)!r}",
                expected=f"a path contained by dataset root {str(self.path)!r} "
                "(pass path_policy='relaxed' to accept symlinks to targets stored elsewhere)",
            )

    def _target(self, lexical: Path, *, context: ReaderErrorContext, kind: _PathKind) -> Path:
        """Resolve a lexically contained path and verify its destination and kind."""
        target = _resolve_existing(lexical, context=context, expected=_EXPECTED_KIND[kind])
        self._require_contained_target(lexical, target, context=context)
        return _require_resolved_kind(lexical, target, context=context, kind=kind)

    def _artifact(self, lexical: Path, *, context: ReaderErrorContext, kind: _PathKind) -> Path:
        """Return the validated dataset path in the spelling required by the policy."""
        target = self._target(lexical, context=context, kind=kind)
        if self.path_policy == "strict":
            return target

        # Preserve the suffix of content-addressed links. Related artifacts must
        # still be addressable under the root when the parent itself is a link.
        parent = _resolve_existing(lexical.parent, context=context, expected="an existing parent directory")
        return parent / lexical.name if parent.is_relative_to(self.path) else lexical

    def _optional(self, path: str | Path, *, context: ReaderErrorContext, kind: _PathKind) -> Path | None:
        """Return a validated metadata path, or ``None`` when only its final component is absent.

        The parent directory must exist and satisfy the path policy. A dangling
        symlink is not absent and raises.
        """
        lexical = self._lexical(path, context=context)
        try:
            lexical.lstat()
        except FileNotFoundError:
            parent = lexical.parent
            parent_target = _resolve_existing(
                parent,
                context=context,
                expected="an existing parent directory for an optional artifact",
            )
            self._require_contained_target(parent, parent_target, context=context)
            _require_resolved_kind(parent, parent_target, context=context, kind="directory")
            return None
        except OSError as error:
            add_reader_context(error, context=context, path=lexical)
            raise

        return self._artifact(lexical, context=context, kind=kind)


def require_file(path: str | Path, /, *, context: ReaderErrorContext) -> ArtifactFile:
    """Expand ``~`` and resolve a standalone regular file to its canonical target."""
    return ArtifactFile(_require_kind(Path(path).expanduser(), context=context, kind="file"))


def require_directory(path: Path, /, *, context: ReaderErrorContext) -> ArtifactDirectory:
    """Resolve a standalone directory to its canonical target without dataset containment."""
    return ArtifactDirectory(_require_kind(path, context=context, kind="directory"))


def _resolve_existing(path: Path, *, context: ReaderErrorContext, expected: str) -> Path:
    """Resolve ``path`` strictly, reporting a missing component as a contextual error."""
    try:
        return path.resolve(strict=True)
    except FileNotFoundError as error:
        raise context.missing(path, found="a missing path component or dangling symlink", expected=expected) from error
    # Python 3.12 reports symlink loops as RuntimeError, later versions as OSError.
    except (OSError, RuntimeError) as error:
        add_reader_context(error, context=context, path=path)
        raise


def _require_resolved_kind(
    lexical: Path,
    target: Path,
    *,
    context: ReaderErrorContext,
    kind: _PathKind,
) -> Path:
    """Return ``target`` if it has ``kind``, reporting failures at ``lexical``."""
    try:
        mode = target.stat().st_mode
    except FileNotFoundError as error:
        raise context.missing(
            lexical,
            found="a target that disappeared during validation",
            expected="an existing filesystem entry",
        ) from error
    except OSError as error:
        add_reader_context(error, context=context, path=lexical)
        raise

    if (kind == "file" and stat.S_ISREG(mode)) or (kind == "directory" and stat.S_ISDIR(mode)):
        return target
    expected = _EXPECTED_KIND[kind]
    if kind == "file" and stat.S_ISDIR(mode):
        message = context.describe_failure(found="a directory", expected=expected, path=lexical)
        raise IsADirectoryError(errno.EISDIR, message, str(lexical))
    if kind == "directory" and stat.S_ISREG(mode):
        message = context.describe_failure(found="a regular file", expected=expected, path=lexical)
        raise NotADirectoryError(errno.ENOTDIR, message, str(lexical))
    raise context.error(lexical, found="a non-regular, non-directory filesystem entry", expected=expected)


def _require_kind(path: Path, *, context: ReaderErrorContext, kind: _PathKind) -> Path:
    """Return the resolved target of ``path`` after checking that it has ``kind``."""
    lexical = path.absolute()
    target = _resolve_existing(lexical, context=context, expected=_EXPECTED_KIND[kind])
    return _require_resolved_kind(lexical, target, context=context, kind=kind)


def _validate_path_policy(value: object, *, context: ReaderErrorContext) -> PathPolicy:
    """Return a public ``path_policy`` value after checking its type and spelling."""
    if not isinstance(value, str):
        message = f"{context.reader}: path_policy must be a string, not {type(value).__name__}."
        raise TypeError(message)
    if value == "strict":
        return "strict"
    if value == "relaxed":
        return "relaxed"
    message = f"{context.reader}: path_policy must be 'strict' or 'relaxed', not {value!r}."
    raise ValueError(message)
