"""Resolve flat CODEX regions and named Processor, Uploader, and CIM artifacts.

Flat directories may hold a cell table and an image. Native Processor
layouts group marker planes in ``stitched/regNNN`` and
regional tables in the segmentation output tree. Uploader montages can
appear in ``bestFocus`` or ``stitched``. CIM scans use the shared QPI
filenames and bit-depth variant rules. Discovery visits supported directory
names and binds each regional artifact to one normalized region.

For example, these two Processor artifacts belong to the same region.

.. code-block:: text

    stitched/reg001/reg001_cyc001_ch001_DAPI.tif
    segm/segm-1/fcs/compensated/reg001_compensated.csv

Processor/Uploader names are case-insensitive. Their numeric region index
uses at least three decimal digits in the output name. Named results follow
lexical order or the caller's explicit sequence. Compensated and uncompensated
tables are distinct signal products. The selected directory entry declares
both encoding and compensation, including when it links to a differently
named file. An equivalent CSV/FCS pair in the same folder is read from CSV.
QPI scan names follow the QPI layout rules.

Unnumbered CIM scans use their complete stems. Their ranks come from the
full inventory so a subset keeps the same keys. Only selected references
need TIFF inspection. A mask alone requires its reference grid. An emitted
montage needs a sidecar only when embedded labels are incomplete.

References
----------
- `Akoya, CODEX Processor outputs
  <https://help.codex.bio/codex/processor/technical-notes/expected-output>`_
- `Akoya, Phenochart 2.2.0, Appendix B, QPTIFF specification
  <https://www.quanterix.com/wp-content/uploads/2026/01/Phenochart-User-Guide-for-version-2.2.0.pdf#page=52>`_
"""

from __future__ import annotations

import errno
import re
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._akoya._images import inspect_scan
from spatialdata_io.readers._akoya._labels import MaskSource
from spatialdata_io.readers._akoya._layout import PANEL_SUFFIXES, ScanGroup, group_scans, is_qptiff
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.paths.artifacts import DatasetRoot
from spatialdata_io.readers._utils.paths.discovery import list_directory, optional_unique_path, require_unique_path
from spatialdata_io.readers.codex._images import Montage, TiffImage, inspect_image
from spatialdata_io.readers.codex._schemas import CELL_TABLE

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from spatialdata.transformations import Affine

    from spatialdata_io.readers._akoya._images import QpiScan
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, PathPolicy

Element = Literal["table", "cell_circles", "cell_labels", "fullres_image"]
_CELL_FORMATS: dict[str, Literal["csv", "fcs"]] = {".csv": "csv", ".fcs": "fcs"}
_TABLE_SIDECARS = frozenset({"channels.csv", "channelnames_report.csv", "tilemap.csv", "regionmap.csv"})
_IMAGE_SUFFIXES = frozenset({".tif", ".tiff", ".btf"})
_REGION = re.compile(r"reg([0-9]+)", re.IGNORECASE)
_MARKER = re.compile(r"(reg[0-9]+)_cyc([0-9]+)_cha?([0-9]+)_(.+)\.tiff?", re.IGNORECASE)
_MONTAGE = re.compile(r"(reg[0-9]+)_montage\.tiff?", re.IGNORECASE)
_TABLE = re.compile(r"(?:^|_)(reg[0-9]+)_(?:un)?compensated\.(?:csv|fcs)$", re.IGNORECASE)
_MASK = re.compile(r"(?:^|[_-])(?:mask|labels)(?:\.ome|\.er)?\.(?:tiff?|btf|qptiff)$", re.IGNORECASE)
_PROCESSING_RUN = re.compile(r"processed_.+", re.IGNORECASE)
_SEGMENTATION_RUN = re.compile(r"segm-.+", re.IGNORECASE)
_LAYOUT_CONTEXT = SourceIdentity("codex", "dataset layout")
_IMAGE_CONTEXT = SourceIdentity("codex", "stitched image")
_EXPERIMENT_CONTEXT = SourceIdentity("codex", "experiment calibration")
_CHANNEL_CONTEXT = SourceIdentity("codex", "montage channel names")


@dataclass(frozen=True, slots=True)
class CellTableSource:
    """A selected export with its logical encoding, signal and identity."""

    path: ArtifactFile
    kind: Literal["csv", "fcs"]
    compensation: Literal["compensated", "uncompensated"] | None = None
    region: str = "flat"
    native: bool = False

    @property
    def table_key(self) -> str:
        """Derive the table key from the export's own region, independent of image selection."""
        return "table" if self.region == "flat" else f"{self.region}_table"

    @property
    def circle_key(self) -> str:
        """Use the table's region prefix for its centroid circles."""
        return "cell_circles" if self.region == "flat" else f"{self.region}_cell_circles"


@dataclass(frozen=True, slots=True)
class RasterSource:
    """A measured reference, its stable product prefix and an optional segmentation."""

    region: str
    image_key: str | None
    label_key: str
    image: TiffImage | QpiScan
    mask: MaskSource | None
    sidecar: ArtifactFile | None
    stem: str | None


@dataclass(frozen=True, slots=True)
class CellRegion:
    """A required population with its independently established region constraint."""

    name: str
    cell_table: CellTableSource
    expected_region: str | None
    target: Literal["cell_circles", "cell_labels"] | None
    circles: bool
    raster: RasterSource | None


@dataclass(frozen=True, slots=True)
class ImageRegion:
    """An acquisition without a selected cell population."""

    name: str
    raster: RasterSource


@dataclass(frozen=True, slots=True)
class CodexLayout:
    """Selected sources in caller order or lexical order."""

    root: DatasetRoot
    regions: tuple[CellRegion | ImageRegion, ...]
    experiment: ArtifactFile | None


def _regional_name(raw: str, path: Path) -> str:
    """Normalize a positive region number to a reg prefix and at least three decimal digits."""
    digits = raw[3:].lstrip("0")
    if not digits:
        message = f"Expected a positive region number. Found {raw}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _LAYOUT_CONTEXT, path)
        raise failure
    return "reg" + digits.zfill(3)


def _marker_id(match: re.Match[str]) -> tuple[int, int, str]:
    """Extract positive cycle and channel numbers and the literal marker name from a filename."""
    cycle, channel = int(match[2]), int(match[3])
    marker = match[4]
    if cycle == 0 or channel == 0 or not marker.strip():
        message = (
            f"Expected positive cycle and channel numbers and a nonblank marker name. "
            f"Found cycle {cycle}, channel {channel}, marker {marker!r} in {match.string!r}."
        )
        raise ReaderFormatError(message)
    return cycle, channel, marker


def _compensation(path: Path) -> Literal["compensated", "uncompensated"] | None:
    """Identify the Processor signal product from the declared filename suffix."""
    match path.stem.casefold().rsplit("_", maxsplit=1)[-1]:
        case "compensated" | "uncompensated" as product:
            return product
        case _:
            return None


def _is_cell_candidate(path: Path) -> bool:
    """Recognize possible cell tables by extension while excluding known sidecars."""
    name = path.name.casefold()
    return path.suffix.casefold() in _CELL_FORMATS and name not in _TABLE_SIDECARS and not name.endswith(PANEL_SUFFIXES)


@dataclass(slots=True)
class _Images:
    """Competing logical products for a single reference selector."""

    files: list[Path] = field(default_factory=list)
    markers: list[tuple[Path, re.Match[str]]] = field(default_factory=list)
    scans: list[ScanGroup] = field(default_factory=list)
    prefix: str = ""
    sidecars: tuple[Path, ...] | None = None


def _table_entries(root: DatasetRoot, entries: tuple[Path, ...], signal: str | None) -> Iterator[Path]:
    """Visit each legal segmentation level once, also accepting a subtree as root."""
    yield from entries
    for pattern in (
        re.compile("segm", re.IGNORECASE),
        _SEGMENTATION_RUN,
        re.compile("fcs", re.IGNORECASE),
        re.compile("(?:un)?compensated", re.IGNORECASE),
    ):
        children = []
        for path in entries:
            if not pattern.fullmatch(path.name):
                continue
            try:
                with reading(_LAYOUT_CONTEXT):
                    root.directory(path)
            except FileNotFoundError:
                if signal and path.name.lower() in {"compensated", "uncompensated"} and path.name.lower() != signal:
                    continue
                raise
            with reading(_LAYOUT_CONTEXT):
                children.extend(list_directory(path))
        yield from children
        entries += tuple(children)


def _tables(
    root: DatasetRoot, entries: tuple[Path, ...], override: str | Path | None, compensation: str | None
) -> dict[str, list[Path]]:
    """Inventory names in both signal folders without opening unselected leaves."""
    tables: dict[str, list[Path]] = defaultdict(list)
    if override is not None:
        path = root.path / Path(override).expanduser()
        match = _TABLE.search(path.name)
        tables[_regional_name(match[1], path) if match else "flat"].append(path)
        return tables

    for path in _table_entries(root, entries, compensation):
        if not _is_cell_candidate(path):
            continue
        if match := _TABLE.search(path.name):
            tables[_regional_name(match[1], path)].append(path)
        elif path.parent == root.path:
            tables["flat"].append(path)
    return tables


def _table(
    root: DatasetRoot, region: str, paths: list[Path], override: str | Path | None, signal: str | None
) -> tuple[CellTableSource, Path]:
    """Prefer one equivalent CSV after requiring the selected signal for this region."""
    matches = [p for p in paths if signal is None or _compensation(p) == signal]
    if not matches:
        message = (
            f"Expected a table with the {signal!r} suffix for {region} in the selected export or {signal}/. "
            f"Found table candidates {paths}."
        )
        failure = ReaderFormatError(message)
        add_source_note(failure, CELL_TABLE, paths[0].parent)
        raise failure

    if len(matches) == 2:  # noqa: PLR2004 - Exactly one CSV/FCS pair.
        first, second = matches
        if (
            first.parent == second.parent
            and first.stem.casefold() == second.stem.casefold()
            and {p.suffix.lower() for p in matches} == {".csv", ".fcs"}
        ):
            matches = [p for p in matches if p.suffix.lower() == ".csv"]

    with reading(CELL_TABLE):
        logical = require_unique_path(matches, search_path=root.path)
        file = root.file(logical) if override is None else root.caller_file(override)
    kind = _CELL_FORMATS.get(logical.suffix.lower())
    if kind is None:
        message = f"Expected a .csv or .fcs cell table. Found {logical.suffix}."
        failure = ReaderFormatError(message)
        add_source_note(failure, CELL_TABLE, logical)
        raise failure
    native = region != "flat" or logical.parent.name.lower() in {"compensated", "uncompensated"}
    return CellTableSource(file, kind, _compensation(logical), region, native), logical


def _selected_tables(
    root: DatasetRoot,
    tables: dict[str, list[Path]],
    table_ids: dict[str, str],
    override: str | Path | None,
    signal: str | None,
) -> dict[str, tuple[CellTableSource, Path]]:
    """Resolve the signal and acquisition for every selected population before image work."""
    if signal and not table_ids:
        msg = "compensation requires a CODEX cell table in at least one selected region."
        raise ValueError(msg)
    runs: set[Path] = set()
    result = {}
    for name, selector in table_ids.items():
        table, logical = _table(root, selector, tables[selector], override, signal)
        runs.update(
            p
            for p in logical.parents
            if p.is_relative_to(root.path) and p != root.path and _SEGMENTATION_RUN.fullmatch(p.name)
        )
        result[name] = table, logical
    if len(runs) > 1:
        message = f"Expected one segmentation run. Found {sorted(runs)!s}."
        failure = ReaderFormatError(message)
        add_source_note(failure, CELL_TABLE, root.path)
        raise failure
    return result


def _portable_name(name: str) -> bool:
    """Accept portable scan stems containing at least one character other than a space or dot."""
    return bool(name.strip(" .") and re.fullmatch(r"[\w.+ ()-]+", name))


def is_region_selector(name: str) -> bool:
    """Accept portable scan stems, the flat selector and canonical positive region names."""
    if _REGION.fullmatch(name):
        digits = name[3:].lstrip("0")
        return bool(digits) and name == "reg" + digits.zfill(3)
    return _portable_name(name) and (name == "flat" or name.lower() != "flat")


def _scan_region(group: ScanGroup) -> str:
    """Use a single region token when present, otherwise the complete portable CIM stem."""
    stem = group.stem
    tokens = re.findall(r"(?<![a-z0-9])reg[0-9]+(?![a-z0-9])", stem, re.IGNORECASE)
    if len(tokens) > 1 or stem.lower() == "flat" or not _portable_name(stem):
        message = f"Expected a portable unambiguous CIM stem. Found {stem}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _IMAGE_CONTEXT, group.parent)
        raise failure
    return _regional_name(tokens[0], group.parent / stem) if tokens else stem


def _explicit_image_entries(explicit: Path, entries: tuple[Path, ...]) -> tuple[Path, ...]:
    """Retain the directory inventory only for the selected CIM scan's rank."""
    if is_qptiff(explicit) and not _MASK.search(explicit.name):
        entries = tuple(p for p in entries if p.parent == explicit.parent and is_qptiff(p) and not _MASK.search(p.name))
        if explicit not in entries:
            entries = (explicit,)
    elif explicit.suffix.lower() in _IMAGE_SUFFIXES and not _MASK.search(explicit.name):
        entries = (explicit,)
    else:
        message = f"Expected a stitched TIFF or CIM QPTIFF. Found {explicit.name}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _IMAGE_CONTEXT, explicit)
        raise failure

    return entries


def _image_entries(
    root: DatasetRoot, entries: tuple[Path, ...], selected: tuple[str, ...] | None, images: dict[str, _Images]
) -> Iterator[Path]:
    """List regional names before the subset, entering only selected stacks."""
    yield from entries
    for folder in ("bestfocus", "stitched"):
        children = []
        for path in entries:
            if path.name.lower() == folder:
                with reading(_LAYOUT_CONTEXT):
                    root.directory(path)
                    children.extend(list_directory(path))
        yield from children
        entries += tuple(children)
    for path in entries:
        if path.parent.name.lower() != "stitched" or not _REGION.fullmatch(path.name):
            continue
        name = _regional_name(path.name, path)
        if selected is not None and name not in selected:
            images.setdefault(name, _Images())
            continue
        with reading(_LAYOUT_CONTEXT):
            root.directory(path)
            yield from list_directory(path)


def _marker_region(path: Path, match: re.Match[str]) -> str:
    """Require the marker filename and any numbered parent directory to identify the same region."""
    region = _regional_name(match[1], path)
    if _REGION.fullmatch(path.parent.name) and _regional_name(path.parent.name, path) != region:
        message = f"Expected a marker belonging to the parent region {path.parent.name!r}. Found {region}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _IMAGE_CONTEXT, path)
        raise failure
    return region


def _images(
    root: DatasetRoot,
    entries: tuple[Path, ...],
    override: str | Path | None,
    selected: tuple[str, ...] | None,
    masks: set[Path],
) -> dict[str, _Images]:
    """Collect named products before binding generic references or resolving paths."""
    images: dict[str, _Images] = defaultdict(_Images)
    scans: list[Path] = []
    sidecars: list[Path] = []
    explicit = None if override is None else root.path / Path(override).expanduser()
    if explicit is not None:
        entries = _explicit_image_entries(explicit, entries)

    for path in _image_entries(root, entries, selected, images):
        if _MASK.search(path.name):
            continue
        if path.name.lower() == "channelnames.txt":
            sidecars.append(path)
        elif is_qptiff(path):
            scans.append(path)
        elif match := _MARKER.fullmatch(path.name):
            region = _marker_region(path, match)
            images[region].markers.append((path, match))
        elif montage := _MONTAGE.fullmatch(path.name):
            images[_regional_name(montage[1], path)].files.append(path)
        elif path.suffix.lower() in _IMAGE_SUFFIXES and (
            path == explicit or (path.parent == root.path and path not in masks)
        ):
            images["flat"].files.append(path)

    _rank_images(images, scans, explicit)
    names = tuple(sidecars) if explicit is None else None
    for choices in images.values():
        choices.sidecars = names
    return images


def _rank_images(images: dict[str, _Images], scans: list[Path], explicit: Path | None) -> None:
    """Assign image and mask prefixes using the complete CIM inventory."""
    groups = [(_scan_region(group), group) for group in group_scans(scans)]
    anonymous = sorted(group.stem for name, group in groups if not _REGION.fullmatch(name))
    ranks = {stem: index for index, stem in enumerate(anonymous, 1)}
    for name, group in groups:
        if explicit is not None and explicit not in group.extended + group.ordinary:
            continue
        images[name].scans.append(group)
    for name, choices in images.items():
        if _REGION.fullmatch(name):
            choices.prefix = f"{name}_"
        elif name in ranks and len(anonymous) > 1:
            choices.prefix = f"scan_{ranks[name]:03d}_"


def _sidecar(root: DatasetRoot, path: Path, names: tuple[Path, ...] | None) -> ArtifactFile | None:
    """Look for the nearest channelNames.txt without crossing the dataset root."""
    with reading(_CHANNEL_CONTEXT):
        for folder in path.parents:
            if not folder.is_relative_to(root.path):
                break
            entries = list_directory(folder) if names is None else names
            found = optional_unique_path(
                (p for p in entries if p.parent == folder and p.name.lower() == "channelnames.txt"),
                search_path=folder,
            )
            if found:
                return root.file(found)
    return None


def _claim(path: ArtifactFile, used: set[tuple[int, int]]) -> None:
    """Reject multiple uses of one physical file, including symlink and hard-link aliases."""
    with reading(_LAYOUT_CONTEXT, path):
        stat = path.stat()
    key = (stat.st_dev, stat.st_ino)
    if key in used:
        message = "Expected independent selected artifacts. Found the same file in multiple roles or regions."
        failure = ReaderFormatError(message)
        add_source_note(failure, _LAYOUT_CONTEXT, path)
        raise failure
    used.add(key)


def _marker_planes(choices: _Images) -> tuple[list[Path], tuple[tuple[int, int, str], ...]]:
    """Order one region by numeric cycle and channel, rejecting duplicate acquisitions."""
    ordered = sorted((_marker_id(m), p) for p, m in choices.markers)
    paths = [p for _, p in ordered]
    if len({p.parent for p in paths}) != 1:
        message = f"Expected one directory of marker planes per region. Found {paths!s}."
        raise ReaderFormatError(message)
    for (prev, first), (cur, second) in pairwise(ordered):
        if prev[:2] == cur[:2]:
            message = (
                f"Expected unique marker planes. Found duplicate cycle {cur[0]}, channel {cur[1]} "
                f"in {first} and {second}."
            )
            raise ReaderFormatError(message)
    markers = tuple(key for key, _ in ordered)
    return paths, markers


def _raster(  # noqa: PLR0913 - Bind independent reference, mask and TIFF selections.
    root: DatasetRoot,
    region: str,
    choices: _Images,
    *,
    override: str | Path | None,
    mask: MaskSource | None,
    used: set[tuple[int, int]],
    emit: bool,
    data_axes: str | None,
    tiff_series: int | None,
) -> RasterSource:
    """Resolve one region to a scan, ordered marker planes or a single image.

    Claim the physical files before inspection to catch reuse across
    regions. A mask-only read still needs the reference grid. Look for an
    optional channel-name file only when returning a montage without labels.
    """
    with reading(_IMAGE_CONTEXT, root.path):
        if bool(choices.markers) + bool(choices.files) + len(choices.scans) > 1:
            message = f"Expected one marker set, montage or scan. Found multiple image layouts for {region}."
            raise ReaderFormatError(message)

        stem = None
        markers: tuple[tuple[int, int, str], ...] = ()
        sidecar = None

        if choices.scans:
            if data_axes is not None or tiff_series is not None:
                msg = "data_axes and tiff_series cannot be used with a CIM QPTIFF."
                raise ValueError(msg)
            scan = choices.scans[0]
            stem = scan.stem
            paths = [scan.preferred()] if override is None else []
        elif choices.markers:
            paths, markers = _marker_planes(choices)
        else:
            paths = [require_unique_path(choices.files, search_path=root.path)]

        files = (root.caller_file(override),) if override is not None else tuple(root.file(p) for p in paths)
    for file in files:
        _claim(file, used)

    if stem is not None:
        image = inspect_scan(files[0], context=_IMAGE_CONTEXT, grid_only=not emit)
        if image.family != "cim":
            message = f"Expected a CODEX Instrument Manager scan. Found {image.generation}."
            failure = ReaderFormatError(message)
            add_source_note(failure, SourceIdentity("codex", "QPI scan", image.description_version), files[0])
            raise failure
    else:
        image = inspect_image(
            files,
            markers=markers,
            montage=bool(_MONTAGE.fullmatch(paths[0].name)),
            data_axes=data_axes,
            tiff_series=tiff_series,
            masked=mask is not None,
            emit=emit,
        )
        if emit and isinstance(image.source, Montage) and image.source.labels is None:
            sidecar = _sidecar(root, paths[0], choices.sidecars)

    prefix = choices.prefix
    return RasterSource(
        region, prefix + "fullres_image" if emit else None, prefix + "cell_labels", image, mask, sidecar, stem
    )


def _bind(
    root: DatasetRoot, own: set[str], other: set[str], requested: tuple[str, ...] | None, *, explicit: bool
) -> dict[str, str]:
    """Associate a flat artifact with its sole possible owner.

    Map output regions to original selectors so a named counterpart can
    establish identity without changing the flat artifact's product key.
    Ambiguous owners require an explicit choice.
    """
    result = {name: name for name in own}
    if "flat" not in own:
        return result

    owners = other - {"flat"}
    if explicit and requested:
        owners = set(requested) - {"flat"}
    if not owners:
        return result
    if len(owners) > 1 or owners & own or ("flat" in other and not explicit):
        message = (
            f"Expected one selected region for unnamed exports, use a file override and one region. "
            f"Found possible owners {sorted(owners)}."
        )
        failure = ReaderFormatError(message)
        add_source_note(failure, _LAYOUT_CONTEXT, root.path)
        raise failure
    del result["flat"]
    result[next(iter(owners))] = "flat"
    return result


def _inputs(  # noqa: PLR0913 - Keep the two direct roles and their conflicts explicit.
    root: DatasetRoot,
    supplied: Path | None,
    cell_table_file: str | Path | None,
    fullres_image_file: str | Path | None,
    *,
    cells: bool,
    images: bool,
    compensation: str | None,
) -> tuple[tuple[Path, ...], str | Path | None, str | Path | None]:
    """Assign the direct input role or list one processing run within a directory."""
    if supplied is not None:
        if supplied.suffix.lower() in _CELL_FORMATS:
            if not cells or cell_table_file is not None or compensation:
                msg = "A direct cell table requires a cell product and no cell_table_file or compensation."
                raise ValueError(msg)
            cell_table_file = supplied
        else:
            if fullres_image_file is not None or not images:
                msg = "A direct image requires a raster product and no fullres_image_file."
                raise ValueError(msg)
            fullres_image_file = supplied
        return (), cell_table_file, fullres_image_file
    with reading(_LAYOUT_CONTEXT):
        entries = list_directory(root.path)
        if (cells and cell_table_file is None) or (images and fullres_image_file is None):
            run = optional_unique_path((p for p in entries if _PROCESSING_RUN.fullmatch(p.name)), search_path=root.path)
            if run:
                root.directory(run)
                entries += list_directory(run)
    return entries, cell_table_file, fullres_image_file


def _order(
    root: DatasetRoot,
    regions: tuple[str, ...] | None,
    available: set[str],
    *,
    scalar: bool,
) -> tuple[str, ...]:
    """Require the requested population in caller order or use all declared regions."""
    order = regions or tuple(sorted(available))
    with reading(_LAYOUT_CONTEXT, root.path):
        if not order:
            message = "Expected a cell table or stitched image. Found no matching regions."
            failure = FileNotFoundError(errno.ENOENT, message, str(root.path))
            raise failure
        if set(order) - available:
            message = f"Expected available regions {sorted(available)}. Found requested regions {order}."
            raise ReaderFormatError(message)
    if scalar and len(order) != 1:
        msg = "File overrides require exactly one selected CODEX region."
        raise ValueError(msg)
    return order


def _require_family(order: tuple[str, ...], bindings: dict[str, str], role: str) -> None:
    """Require a source of the requested kind for every output region."""
    for name in order:
        if name not in bindings:
            message = f"Expected {role} for selected region {name!r}. Found {sorted(bindings)!s}."
            raise ReaderFormatError(message)


def _association(
    name: str,
    logical: Path,
    raster: RasterSource | None,
    *,
    automatic: bool,
    explicit: bool,
) -> str | None:
    """Determine which region identifier the cell records must carry.

    An unnumbered scan explicitly paired with a table imposes no region
    constraint. Automatic pairings must also agree on any sample prefixes
    preceding their region numbers.
    """
    if raster and raster.stem:
        if explicit and not _REGION.fullmatch(name):
            return None
        if automatic:
            prefix = re.split(r"[_ .-]reg[0-9]+", logical.name, flags=re.IGNORECASE)
            scan_prefix = re.split(r"[_ .-]reg[0-9]+", raster.stem, flags=re.IGNORECASE)
            if len(prefix) > 1 and len(scan_prefix) > 1 and prefix[0] != scan_prefix[0]:
                message = (
                    f"Expected matching sample prefixes or an explicit source. Found {logical.name} and {raster.stem}."
                )
                failure = ReaderFormatError(message)
                add_source_note(failure, _LAYOUT_CONTEXT, logical)
                raise failure
    return None if name == "flat" else name


def _masks(
    root: DatasetRoot,
    label_files: Mapping[str, str | Path] | None,
    labels_to_image: Mapping[str, Affine] | None,
    used: set[tuple[int, int]],
) -> tuple[dict[str, MaskSource], set[Path]]:
    """Exclude anonymous mask entries by spelling and reserve every mask by file identity."""
    masks: dict[str, MaskSource] = {}
    excluded: set[Path] = set()
    for name, value in (label_files or {}).items():
        with reading(SourceIdentity("codex", "segmentation mask")):
            file = root.caller_file(value)
        _claim(file, used)
        masks[name] = MaskSource.from_affine(file, (labels_to_image or {}).get(name))
        excluded.add(root.path / Path(value).expanduser())
    return masks, excluded


def _check_references(
    root: DatasetRoot,
    order: tuple[str, ...],
    image_ids: dict[str, str],
    images: dict[str, _Images],
    masks: dict[str, MaskSource],
) -> None:
    """Check selected masks and product keys before any TIFF inspection."""
    selected = [image_ids[name] for name in order if name in image_ids]
    if masks.keys() - set(selected):
        msg = "label_files must identify selected reference images with matching regions."
        raise ValueError(msg)
    if len({images[name].prefix.casefold() for name in selected}) != len(selected):
        message = (
            f"Expected distinct output keys, select one reference with regions or fullres_image_file. "
            f"Found competing image selectors {selected}."
        )
        failure = ReaderFormatError(message)
        add_source_note(failure, _IMAGE_CONTEXT, root.path)
        raise failure


def discover_layout(  # noqa: PLR0913 - Explicit source, product and interpretation choices.
    path: str | Path,
    *,
    elements: frozenset[Element] | None = None,
    table_target: Literal["cell_circles", "cell_labels"] = "cell_circles",
    regions: tuple[str, ...] | None = None,
    cell_table_file: str | Path | None = None,
    fullres_image_file: str | Path | None = None,
    experiment_file: str | Path | None = None,
    label_files: Mapping[str, str | Path] | None = None,
    labels_to_image: Mapping[str, Affine] | None = None,
    compensation: Literal["compensated", "uncompensated"] | None = None,
    data_axes: str | None = None,
    tiff_series: int | None = None,
    path_policy: PathPolicy = "strict",
) -> CodexLayout:
    """Resolve the table, reference grid and optional mask for each requested region.

    Reserve masks before considering anonymous TIFFs as intensities. Bind flat
    products to their regional counterparts before checking explicit coverage.
    The returned regions follow the requested order and own no open files.
    """
    cells = elements is None or bool(elements & {"cell_circles", "table"})
    emit = elements is None or "fullres_image" in elements
    with reading(_LAYOUT_CONTEXT):
        root, supplied = DatasetRoot.open_input(path, path_policy=path_policy)
    entries, cell_table_file, fullres_image_file = _inputs(
        root,
        supplied,
        cell_table_file,
        fullres_image_file,
        cells=cells,
        images=emit or bool(label_files),
        compensation=compensation,
    )

    used: set[tuple[int, int]] = set()
    masks, excluded = _masks(root, label_files, labels_to_image, used)
    tables = _tables(root, entries, cell_table_file, compensation) if cells else {}
    refs = regions if emit else tuple(masks)
    images = _images(root, entries, fullres_image_file, refs, excluded) if emit or masks else {}

    table_ids = _bind(root, set(tables), set(images), regions, explicit=cell_table_file is not None)
    if not emit:
        images = {key: v for key, v in images.items() if key in masks}
    image_ids = _bind(root, set(images), set(tables), regions, explicit=fullres_image_file is not None)
    order = _order(
        root,
        regions,
        set(table_ids) | set(image_ids) if emit or not cells else set(table_ids),
        scalar=bool(cell_table_file or fullres_image_file),
    )

    _check_references(root, order, image_ids, images, masks)
    if cell_table_file is not None or (elements is not None and cells):
        with reading(CELL_TABLE):
            _require_family(order, table_ids, "a cell table")
    if fullres_image_file is not None or (elements is not None and emit):
        with reading(_IMAGE_CONTEXT):
            _require_family(order, image_ids, "an image")

    target = table_target if elements is None or "table" in elements else None
    circles = elements is None or "cell_circles" in elements
    sources: list[CellRegion | ImageRegion] = []
    selected_tables = _selected_tables(
        root,
        tables,
        {name: table_ids[name] for name in order if name in table_ids},
        cell_table_file,
        compensation,
    )
    for table, _ in selected_tables.values():
        _claim(table.path, used)

    for name in order:
        image_id = image_ids.get(name)
        raster = None
        if image_id is not None:
            raster = _raster(
                root,
                image_id,
                images[image_id],
                override=fullres_image_file,
                mask=masks.get(image_id),
                used=used,
                emit=emit,
                data_axes=data_axes,
                tiff_series=tiff_series,
            )

        if name not in selected_tables:
            if raster is None:
                message = f"Expected a table or image. Found {name}."
                failure = ReaderFormatError(message)
                add_source_note(failure, _LAYOUT_CONTEXT, root.path)
                raise failure
            sources.append(ImageRegion(name, raster))
            continue

        table, logical = selected_tables[name]
        expected = _association(
            name,
            logical,
            raster,
            automatic=not (cell_table_file or fullres_image_file),
            explicit=bool(cell_table_file and (regions or supplied is not None)),
        )
        sources.append(CellRegion(name, table, expected, target, circles, raster))

    with reading(_EXPERIMENT_CONTEXT):
        experiment = None if experiment_file is None else root.caller_file(experiment_file)
    return CodexLayout(root, tuple(sources), experiment)
