"""Group processed QPTIFF names by parent and stem before resolving selected files.

Use the staged names, so pairing does not depend on symlink targets.
After filtering out raw acquisitions with ``is_qptiff``, group files such as
``A.er.qptiff`` and ``A.qptiff`` in the same directory as encodings of one
scan. Prefer the extended range and reject duplicates of the selected
encoding. None of these operations opens the files.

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
from dataclasses import dataclass
from typing import TYPE_CHECKING

from spatialdata_io.readers._utils.errors import ReaderFormatError

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from spatialdata_io.readers._utils.errors import ReaderErrorContext

_EXTENSION = re.compile(r"(?:\.er\.qptiff|\.qptiff|\.ome\.tiff?|\.tiff?)$", re.IGNORECASE)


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

    def preferred(self, context: ReaderErrorContext) -> Path:
        """Choose the extended scan when available."""
        return self._unique(self.extended or self.ordinary, context)

    def companion(self, context: ReaderErrorContext) -> Path:
        """Require one ordinary encoding beside the extended reference."""
        if not self.extended or not self.ordinary:
            raise ReaderFormatError(
                context=context,
                path=self.parent,
                found=f"incomplete pair for {self.stem!r}",
                expected="an extended .er.qptiff reference and ordinary .qptiff companion",
            )
        return self._unique(self.ordinary, context)

    def _unique(self, paths: tuple[Path, ...], context: ReaderErrorContext) -> Path:
        """Require one file at the chosen bit depth and report all ties together."""
        if len(paths) != 1:
            raise ReaderFormatError(
                context=context,
                path=self.parent,
                found=f"multiple files at the same bit-depth rank: {paths}",
                expected="one file for the selected encoding",
            )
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
