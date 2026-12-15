"""Report reader failures and warnings with the context available at the source.

Use ``ReaderFormatError`` for a known format violation. When a more specific
exception already describes the problem, attach the reader and path as a note
and re-raise it. Attribute warnings to the first caller outside the package.
"""

from __future__ import annotations

import errno
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

# Directory prefix of every module of this package (``.../spatialdata_io/``).
# Warnings skip frames under it, whatever the call depth inside the package.
_PACKAGE_PREFIX = f"{Path(__file__).parents[2]}{os.sep}"


@dataclass(frozen=True, slots=True)
class ReaderErrorContext:
    """Identify a reader, the artifact's role and any detected format version.

    The reader chooses the version from the source metadata. Shared error
    handling treats it as an opaque label.
    """

    reader: str
    artifact: str
    detected_version: str | None = None

    def describe(self, *, path: Path | None = None) -> str:
        """Format the reader, artifact, known version and optional path for a diagnostic."""
        description = f"reader {self.reader!r}, artifact {self.artifact!r}"
        if self.detected_version is not None:
            description += f", detected version {self.detected_version!r}"
        if path is not None:
            description += f", path {str(path)!r}"
        return description

    def error(self, path: Path | None = None, /, *, found: str, expected: str) -> ReaderFormatError:
        """Build a structured error for a malformed artifact."""
        return ReaderFormatError(context=self, path=path, found=found, expected=expected)

    def missing(self, path: Path, /, *, found: str, expected: str) -> FileNotFoundError:
        """Build a missing-path error with the original filename and reader context."""
        message = self.describe_failure(path=path, found=found, expected=expected)
        return FileNotFoundError(errno.ENOENT, message, str(path))

    def describe_failure(self, *, found: str, expected: str, path: Path | None = None) -> str:
        """Describe the expected and observed input with the same context as filesystem errors."""
        return f"{self.describe(path=path)}: expected {expected}; found {found}."


class ReaderFormatError(ValueError):
    """An input violates the reader's layout, schema or content requirements.

    Keep the reader context, observed value, expected input and optional
    path accessible as structured fields, including across worker processes.
    """

    context: ReaderErrorContext
    found: str
    expected: str
    path: Path | None

    def __init__(
        self,
        *,
        context: ReaderErrorContext,
        found: str,
        expected: str,
        path: Path | None = None,
    ) -> None:
        """Store the structured fields and render the stable contextual message."""
        self.context = context
        self.found = found
        self.expected = expected
        self.path = path
        super().__init__(context.describe_failure(found=found, expected=expected, path=path))

    def __reduce__(self) -> tuple[object, tuple[ReaderErrorContext, str, str, Path | None], dict[str, object]]:
        """Return structured state for exception transport across processes."""
        return (
            _restore_reader_format_error,
            (self.context, self.found, self.expected, self.path),
            dict(self.__dict__),
        )


class RasterFormatError(ValueError):
    """An image has malformed or unsupported metadata or encoded content.

    The reader can add artifact and path details with :func:`add_reader_context`.
    """


def add_reader_context(
    error: Exception,
    /,
    *,
    context: ReaderErrorContext,
    path: Path | None = None,
) -> None:
    """Attach a reader and path note once, preserving the original exception.

    Use a bare ``raise`` in the handler to preserve its traceback. When converting
    a parser error to ``ReaderFormatError``, chain the original exception.
    """
    note = f"While handling {context.describe(path=path)}."
    if note not in getattr(error, "__notes__", ()):
        error.add_note(note)


def warn_user(message: str, /) -> None:
    """Attribute a ``UserWarning`` to the first frame outside ``spatialdata_io``.

    This keeps warning filters tied to the caller even when the depth of the
    reader's internal calls changes.
    """
    warnings.warn(message, UserWarning, skip_file_prefixes=(_PACKAGE_PREFIX,))


def _restore_reader_format_error(
    context: ReaderErrorContext,
    found: str,
    expected: str,
    path: Path | None,
) -> ReaderFormatError:
    """Rebuild a ``ReaderFormatError`` from its pickled structured fields."""
    return ReaderFormatError(context=context, found=found, expected=expected, path=path)
