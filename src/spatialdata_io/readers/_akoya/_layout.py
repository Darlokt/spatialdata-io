"""Validate Akoya selectors and group processed QPTIFF names by parent and stem.

Use the staged names, so pairing does not depend on symlink targets.
After filtering out raw acquisitions with ``is_qptiff``, group files such as
``A.er.qptiff`` and ``A.qptiff`` in the same directory as encodings of one
scan. Prefer the extended range and reject duplicates of the selected
encoding. The shared panel suffixes identify possible annotations for the
scan reader and exclude them from implicit CODEX tables. Compare selected
artifacts by physical file identity.

References
----------
- `Akoya, Phenochart 2.2.0, Appendix B, QPTIFF specification
  <https://www.quanterix.com/wp-content/uploads/2026/01/Phenochart-User-Guide-for-version-2.2.0.pdf#page=52>`_
- `HuBMAP, PhenoCycler-Fusion file organization
  <https://docs.hubmapconsortium.org/doi-pages/phenocycler>`_
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from spatialdata_io.readers._akoya._metadata import portable_text
from spatialdata_io.readers._utils.errors import ReaderFormatError

if TYPE_CHECKING:
    from collections.abc import Iterable

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


PANEL_SUFFIXES = (".channels.csv", "_channels.csv", "-channels.csv")
_EXTENSION = re.compile(r"(?:\.er)?\.qptiff\Z|(?:\.ome)?\.(?:tiff?|btf)\Z", re.IGNORECASE)


def selected_names(values: Sequence[str] | None, option: str) -> tuple[str, ...] | None:
    """Keep portable identifiers in caller order and reject empty or repeated entries."""
    if values is None:
        return None
    if (
        isinstance(values, str | bytes)
        or not isinstance(values, Sequence)
        or any(not isinstance(value, str) for value in values)
    ):
        message = f"{option} must be a sequence of strings."
        raise TypeError(message)
    names = tuple(values)
    if not names or len(set(names)) != len(names) or any(portable_text(name) is None for name in names):
        message = f"{option} must contain unique, nonempty portable names."
        raise ValueError(message)
    return names


def validate_path(value: str | Path, option: str) -> None:
    """Reject blank paths before they can select the working directory."""
    if not isinstance(value, str | Path):
        msg = f"{option} paths must be strings or Path objects."
        raise TypeError(msg)
    if not str(value).strip():
        msg = f"{option} paths must be nonblank."
        raise ValueError(msg)


def file_id(path: ArtifactFile) -> tuple[int, int]:
    """Identify a physical file across staged symlinks and hard links."""
    stat = path.stat()
    return stat.st_dev, stat.st_ino


def scan_stem(path: Path) -> str:
    """Remove a single compound extension, retaining any suffix within the stem."""
    return _EXTENSION.sub("", path.name)


def is_qptiff(path: Path) -> bool:
    """Recognize processed QPTIFF names and exclude the ``.raw.qptiff`` suffix."""
    name = path.name.lower()
    return name.endswith(".qptiff") and not name.endswith(".raw.qptiff")


@dataclass(frozen=True, slots=True)
class ScanGroup:
    """Candidate encodings of one scan, grouped by directory and stem.

    Keep duplicate candidates until the reader chooses an encoding. An
    ambiguous ordinary scan cannot invalidate a unique extended scan
    unless the reader also needs its ordinary companion.
    """

    parent: Path
    stem: str
    extended: tuple[Path, ...]
    ordinary: tuple[Path, ...]

    def preferred(self) -> Path:
        """Choose the extended scan when available."""
        return self._unique(self.extended or self.ordinary)

    def companion(self) -> Path:
        """Require one ordinary encoding beside the extended reference."""
        if not self.extended or not self.ordinary:
            message = (
                f"Expected an extended .er.qptiff reference and ordinary .qptiff companion. "
                f"Found incomplete pair for {self.stem!r}."
            )
            raise ReaderFormatError(message)
        return self._unique(self.ordinary)

    def _unique(self, paths: tuple[Path, ...]) -> Path:
        """Require one file at the chosen bit depth and report all ties together."""
        if len(paths) != 1:
            message = (
                f"Expected one file for the selected encoding. "
                f"Found multiple files at the same bit-depth rank: {paths}."
            )
            raise ReaderFormatError(message)
        return paths[0]


def group_scans(files: Iterable[Path]) -> tuple[ScanGroup, ...]:
    """Sort groups by directory and stem, preserving input order within each encoding."""
    groups: dict[tuple[Path, str], list[Path]] = defaultdict(list)
    for path in files:
        groups[path.parent, scan_stem(path)].append(path)
    result = []
    for parent, stem in sorted(groups, key=lambda pair: (pair[0] / pair[1]).as_posix()):
        extended: list[Path] = []
        ordinary: list[Path] = []
        for path in groups[parent, stem]:
            if path.name.lower().endswith(".er.qptiff"):
                extended.append(path)
            else:
                ordinary.append(path)
        result.append(ScanGroup(parent, stem, tuple(extended), tuple(ordinary)))
    return tuple(result)
