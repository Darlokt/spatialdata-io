"""Inventory staged CODEX exports before selecting and opening regional products.

Walk the supported Processor and Uploader directories by name. Parse region
numbers, sample prefixes, signals and encodings from the staged entries,
including links. This lets a CIM image-only read check for a compatible
Processor owner without opening a cell file. Numbered references must
agree with their regional parent. A scan under stitched/regNNN retains
that constraint even when supplied directly or as an absolute override.

.. code-block:: text

    processed_.../
        stitched/regNNN/
        segm/segm-.../fcs/compensated/
    bestFocus/stitched/

A caller can start at a supported subtree or supply an export directly.
Only directory inputs have sibling candidates. Inventory ranks unnumbered
scans before filtering. The layout owns final selection, path validation
and TIFF inspection. It shares decoded montage names through this
invocation's inventory.

References
----------
- `Akoya, Processor outputs
  <https://help.codex.bio/codex/processor/technical-notes/expected-output>`_
- `Akoya, regional CSV and FCS measurements
  <https://help.codex.bio/codex/processor/technical-notes/fcs-format>`_
- `Nolan montage sample
  <https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD859>`_
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._akoya._layout import PANEL_SUFFIXES, ScanGroup, group_scans, is_qptiff
from spatialdata_io.readers._akoya._metadata import portable_text
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.paths.discovery import list_directory, optional_unique_path
from spatialdata_io.readers.codex._schemas import CELL_TABLE

if TYPE_CHECKING:
    from collections.abc import Iterator

    from spatialdata_io.readers._utils.paths.artifacts import DatasetRoot

_CELL_FORMATS: dict[str, Literal["csv", "fcs"]] = {".csv": "csv", ".fcs": "fcs"}
_TABLE_SIDECARS = frozenset({"channels.csv", "channelnames_report.csv", "tilemap.csv", "regionmap.csv"})
_IMAGE_SUFFIXES = frozenset({".tif", ".tiff", ".btf"})
_EXPORT_SUFFIXES = _IMAGE_SUFFIXES.union(_CELL_FORMATS, {".qptiff", ".xpd", ".json", ".txt"})
_REGION = re.compile(r"reg([0-9]+)", re.IGNORECASE)
_MARKER = re.compile(r"(reg[0-9]+)_cyc([0-9]+)_cha?([0-9]+)_(.*)\.tiff?", re.IGNORECASE | re.DOTALL)
_MONTAGE = re.compile(r"(reg[0-9]+)_montage\.tiff?", re.IGNORECASE)
_SCAN_REGION = re.compile(r"(?:^|[^a-z0-9])(reg[0-9]+)(?![a-z0-9])", re.IGNORECASE)
_TABLE = re.compile(r"(?:^|_)(reg[0-9]+)_(?:un)?compensated\.(?:csv|fcs)$", re.IGNORECASE)
_MASK = re.compile(r"(?:^|[_-])(?:mask|labels)(?:\.ome|\.er)?\.(?:tiff?|btf|qptiff)$", re.IGNORECASE)
_PROCESSING_RUN = re.compile(r"processed_.+", re.IGNORECASE)
_SEGMENTATION_RUN = re.compile(r"segm-.+", re.IGNORECASE)
LAYOUT_CONTEXT = SourceIdentity("codex", "dataset layout")
IMAGE_CONTEXT = SourceIdentity("codex", "stitched image")


def _regional_name(raw: str, path: Path) -> str:
    """Normalize a positive region number to a reg prefix and at least three decimal digits."""
    digits = raw[3:].lstrip("0")
    if not digits:
        message = f"Expected a positive region number. Found {raw}."
        failure = ReaderFormatError(message)
        add_source_note(failure, LAYOUT_CONTEXT, path)
        raise failure
    return "reg" + digits.zfill(3)


def _compensation(path: Path) -> Literal["compensated", "uncompensated"] | None:
    """Identify the Processor signal product from the declared filename suffix."""
    match path.stem.casefold().rsplit("_", maxsplit=1)[-1]:
        case "compensated" | "uncompensated" as product:
            return product
        case _:
            return None


@dataclass(frozen=True, slots=True)
class TableCandidate:
    """A logical cell export, before selecting a signal or resolving a link."""

    path: Path
    kind: Literal["csv", "fcs"]
    region: str
    sample: str | None
    signal: Literal["compensated", "uncompensated"] | None
    run: Path | None


@dataclass(frozen=True, slots=True)
class ScanName:
    """Staged scan identity and any independent regional layout constraint."""

    stem: str
    number: str | None
    sample: str | None
    parent_region: str | None

    @property
    def selector(self) -> str:
        """Keep the stem selector for an unnumbered scan even inside a numbered folder."""
        return self.number or self.stem

    @property
    def region(self) -> str | None:
        """A numeric constraint can come from the filename or its Processor parent."""
        return self.number or self.parent_region


@dataclass(slots=True)
class ImageCandidates:
    """Competing logical products for a single reference selector."""

    files: list[Path] = field(default_factory=list)
    montages: list[Path] = field(default_factory=list)
    markers: list[tuple[Path, re.Match[str]]] = field(default_factory=list)
    scans: list[tuple[ScanName, ScanGroup]] = field(default_factory=list)
    acquisition_id: str = "flat"
    prefix: str = ""


def _portable_name(name: str) -> bool:
    """Accept portable scan stems containing at least one character other than a space or dot."""
    return bool(name.strip(" .") and re.fullmatch(r"[\w.+ ()-]+", name))


def is_region_selector(name: str) -> bool:
    """Accept portable scan stems, the flat selector and canonical positive region names."""
    if _REGION.fullmatch(name):
        digits = name[3:].lstrip("0")
        return bool(digits) and name == "reg" + digits.zfill(3)
    return _portable_name(name) and (name == "flat" or name.lower() != "flat")


def _parent_region(path: Path, number: str | None) -> str | None:
    """Check independent region claims on the staged path without inspecting siblings."""
    folder = path.parent
    if not _REGION.fullmatch(folder.name):
        return None

    parent = _regional_name(folder.name, folder)
    if number is not None and number != parent:
        with reading(IMAGE_CONTEXT, path):
            message = f"Expected a reference belonging to the parent region {parent!r}. Found {number}."
            raise ReaderFormatError(message)
    return parent


def _scan(group: ScanGroup) -> ScanName:
    """Preserve the complete stem and reconcile independent numbered claims."""
    stem = group.stem
    folder = group.parent
    tokens = list(_SCAN_REGION.finditer(stem))
    if len(tokens) > 1 or stem.lower() == "flat" or not _portable_name(stem):
        with reading(IMAGE_CONTEXT, folder / stem):
            message = f"Expected a portable unambiguous QPTIFF stem. Found {stem}."
            raise ReaderFormatError(message)

    path = folder / stem
    number = _regional_name(tokens[0][1], path) if tokens else None
    sample = stem[: tokens[0].start()] if tokens else None
    parent = _parent_region(path, number) if folder.parent.name.lower() == "stitched" else None
    return ScanName(stem, number, sample or None, parent)


def marker_id(match: re.Match[str]) -> tuple[int, int, str] | None:
    """Require one-based Processor indices and a portable literal marker name."""
    cycle, channel, marker = int(match[2]), int(match[3]), match[4]
    return (cycle, channel, marker) if cycle and channel and portable_text(marker) else None


def _tiff_region(path: Path, match: re.Match[str]) -> str:
    """Reconcile a marker or montage filename with its numbered folder."""
    region = _regional_name(match[1], path)
    _parent_region(path, region)
    return region


def _directory_candidates(entries: tuple[Path, ...], pattern: re.Pattern[str]) -> Iterator[Path]:
    """Exclude staged exports before matching run names, without following file links."""
    for path in entries:
        if pattern.fullmatch(path.name) and path.suffix.lower() not in _EXPORT_SUFFIXES:
            yield path


@dataclass(slots=True)
class Inventory:
    """Staged products and nearby names reused for ownership and montage labels."""

    root: DatasetRoot
    table_file: Path | None
    image_file: Path | None
    regions: dict[str, ImageCandidates] = field(default_factory=lambda: defaultdict(ImageCandidates))
    tables: dict[str, list[TableCandidate]] = field(default_factory=lambda: defaultdict(list))
    marker_regions: set[str] = field(default_factory=set)
    sidecars: dict[Path, list[Path]] = field(default_factory=dict)
    sidecar_ids: dict[Path, tuple[int, int]] = field(default_factory=dict)
    montage_names: dict[tuple[int, int], tuple[str, ...]] = field(default_factory=dict)

    @property
    def explicit(self) -> bool:
        """A direct file or override selects exactly one region."""
        return self.table_file is not None or self.image_file is not None

    def scans(self) -> Iterator[ScanName]:
        """Yield scan identities before applying region filters."""
        for choices in self.regions.values():
            for scan, _ in choices.scans:
                yield scan

    def _list_image_directory(self, folder: Path) -> tuple[Path, ...]:
        """Retain positive and negative sidecar lookups for the nearest-ancestor search."""
        entries = list_directory(folder)
        self.sidecars[folder] = [p for p in entries if p.name.lower() == "channelnames.txt"]
        return entries

    def montage_sidecar(self, path: Path) -> Path | None:
        """Find the nearest staged channelNames.txt without relisting a directory."""
        for folder in path.parents:
            if not folder.is_relative_to(self.root.path):
                break
            if folder not in self.sidecars:
                self._list_image_directory(folder)
            if found := optional_unique_path(self.sidecars[folder], search_path=folder):
                return found
        return None

    def root_entries(self) -> tuple[Path, ...]:
        """List the root and its unique processing run once for both product families."""
        with reading(LAYOUT_CONTEXT):
            entries = self._list_image_directory(self.root.path)
            runs = _directory_candidates(entries, _PROCESSING_RUN)
            if run := optional_unique_path(runs, search_path=self.root.path):
                self.root.directory(run)
                entries += self._list_image_directory(run)
        return entries

    def _descend(
        self, entries: tuple[Path, ...], source: Literal["tables", "images"], signal: str | None = None
    ) -> tuple[Path, ...]:
        """Visit each supported level once, allowing the root to start at any level."""
        if source == "images":
            levels = ("bestfocus", "stitched")
            list_folder = self._list_image_directory
        else:
            levels = ("segm", _SEGMENTATION_RUN.pattern, "fcs", "(?:un)?compensated")
            list_folder = list_directory

        with reading(LAYOUT_CONTEXT):
            for level in levels:
                pattern = re.compile(level, re.IGNORECASE)
                children = []
                for path in _directory_candidates(entries, pattern):
                    try:
                        self.root.directory(path)
                    except FileNotFoundError:
                        # A missing alternate signal directory need not be staged.
                        if signal and path.name.lower() in {"compensated", "uncompensated"} - {signal}:
                            continue
                        raise
                    children.extend(list_folder(path))
                entries += tuple(children)
        return entries

    def collect_tables(self, entries: tuple[Path, ...], signal: str | None) -> None:
        """Record staged exports by region without resolving or opening a cell file."""
        root = self.root.path
        entries = self._descend(entries, "tables", signal) if self.table_file is None else (root / self.table_file,)

        for path in entries:
            name = path.name.casefold()
            kind = _CELL_FORMATS.get(path.suffix.casefold())
            if self.table_file is None and (not kind or name in _TABLE_SIDECARS or name.endswith(PANEL_SUFFIXES)):
                continue
            if kind is None:
                with reading(CELL_TABLE, path):
                    message = f"Expected a .csv or .fcs cell table. Found {path.suffix}."
                    raise ReaderFormatError(message)

            sample = None
            if match := _TABLE.search(path.name):
                region = _regional_name(match[1], path)
                sample = path.name[: match.start()] or None
            elif self.table_file is not None or path.parent == root:
                region = "flat"
            else:
                continue

            runs = (p for p in path.parents if _SEGMENTATION_RUN.fullmatch(p.name) and p.parent.is_relative_to(root))
            candidate = TableCandidate(path, kind, region, sample, _compensation(path), next(runs, None))
            self.tables[region].append(candidate)

    def _image_entries(self, entries: tuple[Path, ...], selected: tuple[str, ...] | None) -> Iterator[Path]:
        """Reserve possible owners in skipped folders. Stem selection needs every scan for ranking."""
        entries = self._descend(entries, "images")
        yield from entries
        by_number = selected is not None and all(name == "flat" or _REGION.fullmatch(name) for name in selected)
        for path in entries:
            if path.parent.name.lower() != "stitched" or not _REGION.fullmatch(path.name):
                continue
            name = _regional_name(path.name, path)
            if by_number and selected is not None and name not in selected:
                if self.image_file is None:
                    self.regions.setdefault(name, ImageCandidates())
                continue
            with reading(LAYOUT_CONTEXT):
                self.root.directory(path)
                children = self._list_image_directory(path)
            yield from children

    def _add_tiff(self, path: Path, *, allow_flat: bool) -> None:
        """Group each staged TIFF with its marker set, montage or flat export."""
        if marker := _MARKER.fullmatch(path.name):
            self.regions[_tiff_region(path, marker)].markers.append((path, marker))
        elif montage := _MONTAGE.fullmatch(path.name):
            self.regions[_tiff_region(path, montage)].montages.append(path)
        elif allow_flat:
            self.regions["flat"].files.append(path)

    def add_explicit_image(self) -> Path | None:
        """Add an explicit TIFF immediately or return a QPTIFF for grouping and ranking."""
        if self.image_file is None:
            return None
        path = self.root.path / self.image_file
        if not _MASK.search(path.name):
            if is_qptiff(path):
                return path
            if path.suffix.lower() in _IMAGE_SUFFIXES:
                self._add_tiff(path, allow_flat=True)
                return None
        with reading(IMAGE_CONTEXT, path):
            message = f"Expected a stitched TIFF or processed QPTIFF. Found {path.name}."
            raise ReaderFormatError(message)

    def collect_images(
        self, entries: tuple[Path, ...], selected: tuple[str, ...] | None, masks: set[Path], scan: Path | None
    ) -> None:
        """Collect eligible references and any independent regional marker evidence."""
        scans: list[Path] = []
        for path in self._image_entries(entries, selected):
            if _MASK.search(path.name):
                continue
            if is_qptiff(path):
                scans.append(path)
            elif scan is not None:
                # A malformed neighboring plane cannot establish Processor ownership.
                if (marker := _MARKER.fullmatch(path.name)) and marker_id(marker) is not None:
                    self.marker_regions.add(_tiff_region(path, marker))
            elif path.suffix.lower() in _IMAGE_SUFFIXES:
                self._add_tiff(path, allow_flat=path.parent == self.root.path and path not in masks)

        if scan is not None and scan not in scans:
            scans = [scan]
        self._rank_images(scans, scan)

    def _rank_images(self, scans: list[Path], explicit: Path | None) -> None:
        """Use all staged scan stems to rank even a single selected encoding."""
        anonymous = []
        for group in group_scans(scans):
            scan = _scan(group)
            if scan.number is None:
                anonymous.append(scan.stem)
            if explicit is None or explicit in group.extended or explicit in group.ordinary:
                self.regions[scan.selector].scans.append((scan, group))

        ranks = {stem: index for index, stem in enumerate(sorted(anonymous), 1)}
        for name, choices in self.regions.items():
            if _REGION.fullmatch(name):
                choices.acquisition_id = name
                choices.prefix = f"{name}_"
            elif name in ranks:
                choices.acquisition_id = f"scan_{ranks[name]:03d}"
                if len(anonymous) > 1:
                    choices.prefix = f"{choices.acquisition_id}_"


def collect_inventory(  # noqa: PLR0913 - Distinct roles determine which directories to visit.
    root: DatasetRoot,
    supplied: Path | None,
    *,
    cell_table_file: str | Path | None,
    fullres_image_file: str | Path | None,
    compensation: str | None,
    cells: bool,
    references: tuple[str, ...] | None,
    masks: set[Path],
) -> Inventory:
    """Collect names for selected products and their association dependencies.

    With ``references=None``, consider every reference. For masks alone,
    use the mask selectors. An empty tuple skips all rasters.
    """
    images = references is None or bool(references)
    table = Path(cell_table_file).expanduser() if cell_table_file is not None else None
    image = Path(fullres_image_file).expanduser() if fullres_image_file is not None else None
    if supplied is not None:
        if supplied.suffix.lower() in _CELL_FORMATS:
            if not cells or table is not None or compensation:
                msg = "A direct cell table requires a cell product and no cell_table_file or compensation."
                raise ValueError(msg)
            table = supplied
        else:
            if image is not None or not images:
                msg = "A direct image requires a raster product and no fullres_image_file."
                raise ValueError(msg)
            image = supplied

    inventory = Inventory(root, table, image)
    scan = inventory.add_explicit_image()

    # A local scan needs neighbors for ranking an unnumbered stem or finding
    # Processor evidence when no table is bound. Direct files stand alone.
    search_images = images and image is None
    if scan is not None and scan.is_relative_to(root.path):
        search_images = table is None or not _SCAN_REGION.search(scan.name)
    search_tables = cells and table is None
    entries = inventory.root_entries() if supplied is None and (search_images or search_tables) else ()

    if images:
        inventory.collect_images(entries if search_images else (), references, masks, scan)

    # Only scans with a numbered constraint can match a Processor table by name.
    if cells or any(scan.region and (references is None or scan.selector in references) for scan in inventory.scans()):
        inventory.collect_tables(entries, compensation)
    return inventory
