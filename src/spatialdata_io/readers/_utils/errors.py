"""Classify malformed inputs and attribute reader warnings to the caller.

Raise a format error with a self-contained message. Chain a known parser
failure with ``raise ... from error``. At the source, use ``error.add_note()``
and a bare ``raise`` to supply missing details without changing the exception.
"""

from __future__ import annotations

import os
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Generator

# Directory prefix of every module of this package (``.../spatialdata_io/``).
# Warnings skip frames under it, whatever the call depth inside the package.
_PACKAGE_PREFIX = f"{Path(__file__).parents[2]}{os.sep}"


class ReaderFormatError(ValueError):
    """An input violates a reader's layout, schema or content requirements."""


class RasterFormatError(ValueError):
    """An image has malformed or unsupported metadata or encoded content."""


@dataclass(frozen=True, slots=True)
class SourceIdentity:
    """Identify a selected product, including when a worker reads it later.

    The path and selection belong to the file or task that performs the read.
    A single path can supply multiple products with different identities.
    """

    reader: str
    artifact: str
    version: str | None = None


def add_source_note(error: Exception, identity: SourceIdentity, path: Path | None = None) -> None:
    """Identify the source without repeating a filename supplied by the OS."""
    note = f"Reading {identity.reader} {identity.artifact}"
    if identity.version is not None:
        note += f" (version {identity.version})"
    if path is not None and not (isinstance(error, OSError) and str(path) in (error.filename, error.filename2)):
        note += f" from {path}"
    error.add_note(note)


@contextmanager
def reading(identity: SourceIdentity, path: Path | None = None) -> Generator[None]:
    """Annotate a failure at the operation that knows which input is being read."""
    try:
        yield
    except Exception as error:
        add_source_note(error, identity, path)
        raise


def warn_user(message: str, /) -> None:
    """Attribute a ``UserWarning`` to the first frame outside ``spatialdata_io``.

    This keeps warning filters tied to the caller even when the depth of the
    reader's internal calls changes.
    """
    warnings.warn(message, UserWarning, skip_file_prefixes=(_PACKAGE_PREFIX,))
