"""Deterministic local-filesystem primitives for private reader layouts.

Every artifact that a reader resolves from, or discovers under, a dataset root
obeys the root's path policy, chosen once per reader call:

- ``"strict"``: the artifact must resolve, symlinks followed, to a target
  inside the dataset root. Otherwise :class:`ReaderFormatError` is raised.
- ``"relaxed"``: the artifact may be a symlink whose target lies anywhere, as in
  git-annex and DVC datasets.

Paths have three origins:

- Dataset paths (a reader-owned name, a discovered entry, or a value read from
  metadata) must be lexically inside the root in both modes: an absolute path
  elsewhere or a ``..`` escape is rejected before any filesystem access. Their
  targets then follow the policy. A strict root returns the canonical target.
- Relative caller paths are joined to the root and follow the same rules,
  except that ``~`` is expanded first.
- Absolute caller paths may point anywhere under both policies.

Caller paths and relaxed dataset paths keep their final name. The validator
joins that name to the resolved parent. If that would put a relaxed dataset
path outside the root, it keeps the original spelling under the root so
readers can continue resolving related paths.
"""

from __future__ import annotations

import errno
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NewType

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError, add_reader_context

ArtifactDirectory = NewType("ArtifactDirectory", Path)
ArtifactFile = NewType("ArtifactFile", Path)

type PathPolicy = Literal["strict", "relaxed"]
type _PathKind = Literal["file", "directory"]
_EXPECTED_KIND: dict[_PathKind, str] = {"file": "an existing regular file", "directory": "an existing directory"}


@dataclass(frozen=True, slots=True)
class DatasetRoot:
    """A canonical dataset directory and the path policy of its artifacts.

    Use :meth:`open` to validate the directory and policy together.

    Attributes
    ----------
    path
        Canonical absolute dataset directory.
    path_policy
        ``"strict"`` if every dataset artifact must resolve inside ``path``;
        ``"relaxed"`` if dataset artifacts may be symlinks to targets elsewhere.
    """

    path: ArtifactDirectory
    path_policy: PathPolicy

    @classmethod
    def open(
        cls,
        path: str | Path,
        /,
        *,
        context: ReaderErrorContext,
        path_policy: PathPolicy,
    ) -> DatasetRoot:
        """Return a canonical existing dataset directory and its path policy.

        Parameters
        ----------
        path
            Local dataset-root path. User expansion and strict symlink resolution
            are applied before validating the directory kind.
        context
            Reader context included in failures.
        path_policy
            Public reader option deciding whether dataset artifacts must resolve
            inside the root (``"strict"``) or may be symlinks to targets elsewhere
            (``"relaxed"``). It is validated before any filesystem access.

        Returns
        -------
        DatasetRoot
            Canonical absolute directory with the validated policy. Every
            root-relative validator below reads the policy from this value.

        Raises
        ------
        TypeError
            If ``path_policy`` is not a string.
        ValueError
            If ``path_policy`` is neither ``"strict"`` nor ``"relaxed"``.
        FileNotFoundError
            If the root or a symlink target is missing.
        NotADirectoryError
            If the root resolves to a regular file.
        ReaderFormatError
            If the root resolves to another unsupported filesystem kind.
        OSError
            If another filesystem operation fails. The original exception is
            retained with reader context.
        """
        policy = _validate_path_policy(path_policy, context=context)
        directory = _require_kind(Path(path).expanduser(), context=context, kind="directory")
        return cls(ArtifactDirectory(directory), policy)

    def file(
        self,
        path: str | Path,
        /,
        *,
        context: ReaderErrorContext,
    ) -> ArtifactFile:
        """Resolve a dataset-determined file path under ``root`` with the root's path policy.

        Parameters
        ----------
        path
            Reader-owned name, discovered entry, or literal value read from
            metadata. User expansion is not applied. Relative values join
            ``root``; relative and absolute values must be lexically inside it.
        context
            Reader context included in failures.

        Returns
        -------
        ArtifactFile
            For a strict root, the canonical target inside ``root``. For a relaxed
            root, the resolved parent joined with the artifact's own name, or the
            original path under ``root`` if the parent resolves outside it.

        Raises
        ------
        FileNotFoundError
            If the path or a symlink target is missing.
        IsADirectoryError
            If the path resolves to a directory.
        ReaderFormatError
            If the path is lexically outside ``root``, a strict root's artifact
            resolves outside it, or the target has an unsupported filesystem kind.
        OSError
            If another filesystem operation fails.
        """
        lexical = self._lexical(path, context=context)
        return ArtifactFile(self._artifact(lexical, context=context, kind="file"))

    def directory(
        self,
        path: str | Path,
        /,
        *,
        context: ReaderErrorContext,
    ) -> ArtifactDirectory:
        """Resolve a dataset-determined directory path under ``root`` with the root's path policy.

        Parameters
        ----------
        path
            Reader-owned name, discovered entry, or literal value read from
            metadata. User expansion is not applied. Relative values join
            ``root``; relative and absolute values must be lexically inside it.
        context
            Reader context included in failures.

        Returns
        -------
        ArtifactDirectory
            For a strict root, the canonical target inside ``root``. For a relaxed
            root, the resolved parent joined with the directory's own name, or
            the original path under ``root`` if the parent resolves outside it.
            Its contents are not scanned.

        Raises
        ------
        FileNotFoundError
            If the path or a symlink target is missing.
        NotADirectoryError
            If the path resolves to a regular file.
        ReaderFormatError
            If the path is lexically outside ``root``, a strict root's artifact
            resolves outside it, or the target has an unsupported filesystem kind.
        OSError
            If another filesystem operation fails.
        """
        lexical = self._lexical(path, context=context)
        return ArtifactDirectory(self._artifact(lexical, context=context, kind="directory"))

    def optional_file(
        self,
        path: str | Path,
        /,
        *,
        context: ReaderErrorContext,
    ) -> ArtifactFile | None:
        """Resolve an optional dataset-determined file, or return ``None`` for an absent leaf.

        Parameters
        ----------
        path
            Path accepted by :meth:`file`. Only the final path
            component is optional; its parent must be an existing directory that
            satisfies the root's path policy.
        context
            Reader context included in failures.

        Returns
        -------
        ArtifactFile | None
            The value :meth:`file` returns, or ``None`` when only
            the final path component is absent.

        Raises
        ------
        FileNotFoundError
            If a parent is missing or dangling, or an existing leaf is a dangling
            symlink.
        NotADirectoryError
            If the leaf's parent is not a directory.
        IsADirectoryError
            If the leaf resolves to a directory.
        ReaderFormatError
            Under the conditions of :meth:`file`, or if an
            absent leaf's parent resolves outside a strict root.
        OSError
            If another filesystem operation fails.
        """
        result = self._optional(path, context=context, kind="file")
        return None if result is None else ArtifactFile(result)

    def optional_directory(
        self,
        path: str | Path,
        /,
        *,
        context: ReaderErrorContext,
    ) -> ArtifactDirectory | None:
        """Resolve an optional dataset-determined directory, or return ``None`` for an absent leaf.

        Parameters
        ----------
        path
            Path accepted by :meth:`directory`. Only the final
            path component is optional; its parent must be an existing directory
            that satisfies the root's path policy.
        context
            Reader context included in failures.

        Returns
        -------
        ArtifactDirectory | None
            The value :meth:`directory` returns, or ``None`` when
            only the final path component is absent. Contents are not scanned.

        Raises
        ------
        FileNotFoundError
            If a parent is missing or dangling, or an existing leaf is a dangling
            symlink.
        NotADirectoryError
            If the leaf or its parent resolves to a regular file.
        ReaderFormatError
            Under the conditions of :meth:`directory`, or if an
            absent leaf's parent resolves outside a strict root.
        OSError
            If another filesystem operation fails.
        """
        result = self._optional(path, context=context, kind="directory")
        return None if result is None else ArtifactDirectory(result)

    def caller_file(
        self,
        path: str | Path,
        /,
        *,
        context: ReaderErrorContext,
    ) -> ArtifactFile:
        """Resolve and validate a caller-provided regular file.

        Parameters
        ----------
        path
            Caller-provided path. User expansion is applied. Relative paths join
            ``root``, must be lexically inside it, and follow its path policy: a
            strict root requires the target to resolve inside it. Absolute paths
            may point anywhere under both policies.
        context
            Reader context included in failures.

        Returns
        -------
        ArtifactFile
            The resolved parent directory joined with the final name the caller
            gave, so its name and suffix are the caller's, not a link target's.

        Raises
        ------
        FileNotFoundError
            If the path or a symlink target is missing.
        IsADirectoryError
            If the path resolves to a directory.
        ReaderFormatError
            If a relative path is lexically outside ``root``, a strict root's
            relative path resolves outside it, or the target has an unsupported
            filesystem kind.
        OSError
            If another filesystem operation fails.
        """
        return ArtifactFile(self._caller(path, context=context, kind="file"))

    def caller_directory(
        self,
        path: str | Path,
        /,
        *,
        context: ReaderErrorContext,
    ) -> ArtifactDirectory:
        """Resolve and validate a caller-provided directory.

        Parameters
        ----------
        path
            Caller-provided path. User expansion is applied. Relative paths join
            ``root``, must be lexically inside it, and follow its path policy: a
            strict root requires the target to resolve inside it. Absolute paths
            may point anywhere under both policies.
        context
            Reader context included in failures.

        Returns
        -------
        ArtifactDirectory
            The resolved parent directory joined with the final name the caller
            gave, so its name and suffix are the caller's, not a link target's. Its contents are
            not scanned.

        Raises
        ------
        FileNotFoundError
            If the path or a symlink target is missing.
        NotADirectoryError
            If the path resolves to a regular file.
        ReaderFormatError
            If a relative path is lexically outside ``root``, a strict root's
            relative path resolves outside it, or the target has an unsupported
            filesystem kind.
        OSError
            If another filesystem operation fails.
        """
        return ArtifactDirectory(self._caller(path, context=context, kind="directory"))

    def _lexical(self, supplied: str | Path, *, context: ReaderErrorContext) -> Path:
        """Join ``supplied`` to ``root`` and reject a spelling that leaves it, without filesystem access."""
        lexical = (self.path / supplied).absolute()
        # Collapse ``.`` and ``..`` without resolving symlinks or requiring existence.
        normalized = Path(os.path.normpath(lexical))
        if not normalized.is_relative_to(self.path):
            raise ReaderFormatError(
                context=context,
                found=f"a path lexically outside the dataset root at {str(normalized)!r}",
                expected=f"a path contained by dataset root {str(self.path)!r}",
                path=lexical,
            )
        return lexical

    def _require_contained_target(self, lexical: Path, target: Path, *, context: ReaderErrorContext) -> None:
        """Require a resolved dataset target to stay inside a strict root."""
        if self.path_policy == "strict" and not target.is_relative_to(self.path):
            raise ReaderFormatError(
                context=context,
                found=f"a path resolving outside the dataset root to {str(target)!r}",
                expected=(
                    f"a path contained by dataset root {str(self.path)!r} "
                    "(pass path_policy='relaxed' to accept symlinks to targets stored elsewhere)"
                ),
                path=lexical,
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

    def _caller(self, path: str | Path, *, context: ReaderErrorContext, kind: _PathKind) -> Path:
        """Allow absolute overrides anywhere and preserve the caller's final name."""
        supplied = Path(path).expanduser()
        if supplied.is_absolute():
            _require_kind(supplied, context=context, kind=kind)
            lexical = supplied
        else:
            lexical = self._lexical(supplied, context=context)
            self._target(lexical, context=context, kind=kind)
        parent = _resolve_existing(lexical.parent, context=context, expected="an existing parent directory")
        return parent / lexical.name

    def _optional(
        self,
        path: str | Path,
        *,
        context: ReaderErrorContext,
        kind: _PathKind,
    ) -> Path | None:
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


def require_file(path: Path, /, *, context: ReaderErrorContext) -> ArtifactFile:
    """Return the canonical target of a required regular file outside any dataset root.

    Use it for a single caller-selected file without a dataset root or for a
    file inside a reader-created directory. Artifacts under a dataset root use
    the root-relative validators, which apply the root's path policy.

    Parameters
    ----------
    path
        Local file path. User expansion is not applied.
    context
        Reader context included in failures.

    Returns
    -------
    ArtifactFile
        Canonical absolute path to the validated regular file.

    Raises
    ------
    FileNotFoundError
        If the path or a symlink target is missing.
    IsADirectoryError
        If the path resolves to a directory.
    ReaderFormatError
        If the path resolves to another unsupported filesystem kind.
    OSError
        If another filesystem operation fails.
    """
    return ArtifactFile(_require_kind(path, context=context, kind="file"))


def require_directory(path: Path, /, *, context: ReaderErrorContext) -> ArtifactDirectory:
    """Return the canonical target of a required directory outside any dataset root.

    Use it for a reader-created directory such as an extraction target.
    Directories under a dataset root use the root-relative validators.

    Parameters
    ----------
    path
        Local directory path. User expansion is not applied.
    context
        Reader context included in failures.

    Returns
    -------
    ArtifactDirectory
        Canonical absolute path to the validated directory. Its contents are
        not scanned.

    Raises
    ------
    FileNotFoundError
        If the path or a symlink target is missing.
    NotADirectoryError
        If the path resolves to a regular file.
    ReaderFormatError
        If the path resolves to another unsupported filesystem kind.
    OSError
        If another filesystem operation fails.
    """
    return ArtifactDirectory(_require_kind(path, context=context, kind="directory"))


def _missing_error(
    *,
    context: ReaderErrorContext,
    path: Path,
    found: str,
    expected: str,
) -> FileNotFoundError:
    """Build a ``FileNotFoundError`` with ``ENOENT``, ``filename`` and the contextual message."""
    message = context.describe_failure(found=found, expected=expected, path=path)
    return FileNotFoundError(errno.ENOENT, message, str(path))


def _resolve_existing(path: Path, *, context: ReaderErrorContext, expected: str) -> Path:
    """Resolve ``path`` strictly, reporting a missing component as a contextual error."""
    try:
        return path.resolve(strict=True)
    except FileNotFoundError as error:
        raise _missing_error(
            context=context,
            path=path,
            found="a missing path component or dangling symlink",
            expected=expected,
        ) from error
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
        raise _missing_error(
            context=context,
            path=lexical,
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
    raise ReaderFormatError(
        context=context,
        found="a non-regular, non-directory filesystem entry",
        expected=expected,
        path=lexical,
    )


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
