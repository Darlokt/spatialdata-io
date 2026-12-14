"""Publish single-file exports only after the writer closes successfully."""

from __future__ import annotations

from contextlib import contextmanager
from errno import EEXIST
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Generator


@contextmanager
def new_output(path: Path) -> Generator[Path]:
    """Stage next to the destination and atomically create it without replacing a concurrent writer."""
    if path.exists() or path.is_symlink():
        raise FileExistsError(EEXIST, "Choose a new output file", str(path))
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / "output"
        yield staged
        path.hardlink_to(staged)
