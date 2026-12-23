"""Discover selected regional QPI measurements and their native grids.

A directory contributes one region per scan stem. A direct file fixes the
reference for one region. When both encodings are requested, the ordinary
uint8 image must match the extended-range scan's grid, slide and ordered
measurements. Mask selection leaves the reference and its rank unchanged.

For example, one deposit can contain two encodings and a panel::

    raw / images / A.er.qptiff
    raw / images / A.qptiff
    lab_processed / images / A.qptiff.channels.csv

Check the scan directory first and then ``lab_processed/images`` under
the same deposit. An unqualified panel
requires exactly one scan in that deposit. A direct input never searches
ancestors. These precedence rules are reader policy. QPI roles and channel
identities come from the selected physical IFDs. Inspection closes the files
before returning, leaving selection metadata for lazy pixel reads.

References
----------
- `HuBMAP, PhenoCycler-Fusion file organization
  <https://docs.hubmapconsortium.org/doi-pages/phenocycler>`_
- `Akoya, Phenochart 2.2.0, Appendix B, QPTIFF specification
  <https://www.quanterix.com/wp-content/uploads/2026/01/Phenochart-User-Guide-for-version-2.2.0.pdf#page=54>`_
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._akoya._images import QpiChannel, QpiScan, inspect_scan
from spatialdata_io.readers._akoya._labels import MaskSource
from spatialdata_io.readers._akoya._layout import PANEL_SUFFIXES, ScanGroup, group_scans, is_qptiff, scan_stem
from spatialdata_io.readers._akoya._metadata import portable_text
from spatialdata_io.readers._akoya._transforms import matching_pixel_sizes, matching_stage_positions
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.paths.artifacts import DatasetRoot
from spatialdata_io.readers._utils.paths.discovery import list_directory

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from pathlib import Path

    from spatialdata.transformations import Affine

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, PathPolicy

Element = Literal["fullres_image", "companion_image", "instance_labels"]
_LAYOUT = SourceIdentity("akoya_qptiff", "QPI scan layout")
_IMAGE = SourceIdentity("akoya_qptiff", "QPI scan")
_COMPANION = SourceIdentity("akoya_qptiff", "ordinary companion")
_MASK = SourceIdentity("akoya_qptiff", "segmentation mask")
_XPD = SourceIdentity("akoya_qptiff", "XPD protocol")
_CHANNELS = SourceIdentity("akoya_qptiff", "channels.csv")
_ACQUISITION_DIR = ("raw", "images", "phenocycler")
_GENERIC_CHANNELS = "qptiff.channels.csv"
_SIDECAR_SUFFIXES = (".xpd", *PANEL_SUFFIXES)


@dataclass(frozen=True, slots=True)
class ImageProduct:
    """An emitted image with its own measured pages."""

    key: str
    scan: QpiScan


@dataclass(frozen=True, slots=True)
class MaskProduct:
    """An emitted mask registered to the acquisition's reference grid."""

    key: str
    source: MaskSource


@dataclass(frozen=True, slots=True)
class Region:
    """One inventory position, its grid owner and the products emitted on that grid."""

    acquisition_id: str
    stem: str
    reference: QpiScan
    reference_encoding: Literal["extended", "ordinary", "component"]
    images: tuple[ImageProduct, ...]
    mask: MaskProduct | None
    xpd: ArtifactFile | None
    channels_csv: ArtifactFile | None


@dataclass(frozen=True, slots=True)
class QpiLayout:
    """Selected regions in stable lexical order."""

    root: DatasetRoot
    regions: tuple[Region, ...]


def _visible_entries(root: DatasetRoot) -> tuple[list[Path], list[Path]]:
    """Collect scan and sidecar entries outside raw acquisition and hidden trees."""
    scans: list[Path] = []
    sidecars: list[Path] = []
    directories: list[tuple[Path, frozenset[Path]]] = [(root.path, frozenset((root.path,)))]
    while directories:
        directory, ancestry = directories.pop()
        with reading(_LAYOUT, directory):
            entries_in_directory = list_directory(directory)
        for path in entries_in_directory:
            name = path.name.lower()
            if name.startswith(".") or name == "__macosx" or name.endswith(".zarr"):
                continue
            parts = tuple(part.lower() for part in path.relative_to(root.path).parts)
            if parts[-len(_ACQUISITION_DIR) :] == _ACQUISITION_DIR:
                continue
            if is_qptiff(path):
                scans.append(path)
            elif name.endswith(_SIDECAR_SUFFIXES):
                sidecars.append(path)
            elif path.is_dir():
                with reading(_LAYOUT, path):
                    target = root.directory(path).resolve(strict=True)
                if target in ancestry:
                    message = "Expected a directory tree without ancestry cycles. Found a recursive directory symlink."
                    failure = ReaderFormatError(message)
                    add_source_note(failure, _LAYOUT, path)
                    raise failure
                directories.append((path, ancestry | {target}))
    return scans, sidecars


def _processed_dir(group: ScanGroup, root: DatasetRoot) -> Path | None:
    """Find the sibling HuBMAP panel directory only when the deposit lies within the input root."""
    raw = group.parent.parent
    if group.parent.name == "images" and raw.name == "raw" and raw.parent.is_relative_to(root.path):
        return raw.parent / "lab_processed" / "images"
    return None


def _matching_sidecars(
    group: ScanGroup, processed: Path | None, index: Mapping[tuple[Path, str], list[Path]]
) -> Iterator[tuple[str, list[Path]]]:
    """Match only complete stems and actual filenames, nearest directory first."""
    stems = {group.stem.casefold(), *(path.name.casefold() for path in (*group.extended, *group.ordinary))}
    for folder in (group.parent, processed):
        if folder is None:
            continue
        for kind, suffixes in (("xpd", (".xpd",)), ("csv", PANEL_SUFFIXES)):
            matches = [
                file for stem in sorted(stems) for suffix in suffixes for file in index.get((folder, stem + suffix), ())
            ]
            if matches:
                yield kind, matches


def _sidecars(
    root: DatasetRoot, entries: list[Path], groups: tuple[ScanGroup, ...], selected: Mapping[ScanGroup, str]
) -> dict[tuple[ScanGroup, str], ArtifactFile]:
    """Choose one sidecar of each kind per selected scan.

    A nearer match takes precedence, but all inventoried scans count when
    deciding whether a panel has a unique owner. Filtering the requested
    regions must never make an ambiguous annotation appear unambiguous.
    """
    index: dict[tuple[Path, str], list[Path]] = defaultdict(list)
    for entry in entries:
        index[entry.parent, entry.name.casefold()].append(entry)

    processed_dirs = {group: _processed_dir(group, root) for group in groups}
    counts = Counter(processed_dirs.values())
    owners: Counter[Path] = Counter()
    candidates: dict[tuple[ScanGroup, str], list[Path]] = {}
    for group, folder in processed_dirs.items():
        for kind, paths in _matching_sidecars(group, folder, index):
            candidates.setdefault((group, kind), paths)
            owners.update(paths)

    result: dict[tuple[ScanGroup, str], ArtifactFile] = {}
    for group in selected:
        for kind, context in (("xpd", _XPD), ("csv", _CHANNELS)):
            matches = candidates.get((group, kind), [])
            processed = processed_dirs[group]
            if not matches and kind == "csv" and processed is not None:
                matches = index.get((processed, _GENERIC_CHANNELS), [])
                if matches and counts[processed] != 1:
                    message = (
                        f"Expected one scan per generic panel or a scan-specific channels CSV. "
                        f"Found generic channels CSV for {counts[processed]} scans."
                    )
                    failure = ReaderFormatError(message)
                    add_source_note(failure, context, processed)
                    raise failure
            if not matches:
                continue

            if len(matches) > 1 or owners[matches[0]] > 1:
                message = (
                    f"Expected one unambiguous owner and sidecar. "
                    f"Found multiple sidecars or competing scan owners for {group.stem!r}: {matches}."
                )
                failure = ReaderFormatError(message)
                add_source_note(failure, context, matches[0])
                raise failure
            with reading(context):
                result[group, kind] = root.file(matches[0])
    return result


def _channel_conflict(high: QpiChannel, low: QpiChannel) -> str | None:
    """Compare measured identities before rendering display labels or attributes."""
    if high.sample != low.sample:
        return "sample role"
    if high.biomarker != low.biomarker:
        return "biomarker"
    if high.band != low.band:
        return "band"
    if high.cycle is not None and low.cycle is not None and high.cycle != low.cycle:
        return "cycle"

    a, b = high.profile, low.profile
    if a is not None and b is not None:
        for field, x, y in (
            ("cycle", a.cycle, b.cycle),
            ("channel", a.channel, b.channel),
            ("clone", a.clone, b.clone),
            ("reporter", a.reporter, b.reporter),
            ("reagent_barcode", a.reagent_barcode, b.reagent_barcode),
            ("dye", a.dye, b.dye),
            ("marker_class", a.marker_class, b.marker_class),
        ):
            if x is not None and y is not None and x != y:
                return f"profile_{field}"
    return None


def _pair_conflict(high: QpiScan, low: QpiScan) -> str | None:
    """Identify the first mismatch that prevents treating two encodings as one acquisition."""
    if high.dtype.kind != "u" or high.dtype.itemsize <= 1 or low.dtype.name != "uint8":
        return "dtype (require an unsigned extended-range image and unsigned 8-bit companion)"
    for label, equal in (
        ("YX shape", high.shape == low.shape),
        ("generation", high.generation == low.generation),
        ("slide ID", high.slide_id == low.slide_id),
    ):
        if not equal:
            return label

    for field, a, b, compare in (
        ("pixel size", high.pixel_size_um, low.pixel_size_um, matching_pixel_sizes),
        ("stage position", high.stage_position_um, low.stage_position_um, matching_stage_positions),
    ):
        if (a is None) != (b is None) or (a is not None and b is not None and not compare(a, b)):
            return field

    if len(high.channels) != len(low.channels):
        return "channel count"
    for high_ch, low_ch in zip(high.channels, low.channels, strict=True):
        if field_name := _channel_conflict(high_ch, low_ch):
            return f"{field_name} at channel {high_ch.channel_id!r} (IFDs {high_ch.page_index}, {low_ch.page_index})"
    return None


def _inspect_companion(primary: QpiScan, ordinary: ArtifactFile) -> QpiScan:
    """Validate measurements before treating the ordinary file as an alternate encoding."""
    companion = inspect_scan(ordinary, context=_COMPANION)
    if issue := _pair_conflict(primary, companion):
        version = f" (XML description version {primary.description_version})" if primary.description_version else ""
        message = (
            "Expected the same acquisition, ordered measurements and spatial grid. "
            f"Found incompatible {issue} relative to {primary.tiff.path}{version}."
        )
        failure = ReaderFormatError(message)
        add_source_note(
            failure, SourceIdentity("akoya_qptiff", "ordinary companion", companion.description_version), ordinary
        )
        raise failure
    return companion


def _select(groups: tuple[ScanGroup, ...], regions: tuple[str, ...] | None, root: DatasetRoot) -> dict[ScanGroup, str]:
    """Assign IDs by full inventory rank and reject ambiguous selected stems."""
    if not groups:
        message = "Expected at least one .qptiff scan. Found no processed QPTIFF scans."
        failure = ReaderFormatError(message)
        add_source_note(failure, _LAYOUT, root.path)
        raise failure
    available = [group.stem for group in groups]
    requested = set(regions) if regions is not None else None
    if requested is not None and (unknown := requested.difference(available)):
        message = f"Unknown regions {sorted(unknown)}. Available regions: {available}."
        raise ValueError(message)

    counts = Counter(name.casefold() for name in available)
    selected = {}
    for rank, group in enumerate(groups, 1):
        if requested is not None and group.stem not in requested:
            continue
        selected[group] = f"region_{rank:03d}"
        if portable_text(group.stem) is None:
            message = "Expected a portable acquisition identifier. Found empty or unsafe scan stem."
            failure = ReaderFormatError(message)
            add_source_note(failure, _LAYOUT, group.parent)
            raise failure
        if counts[group.stem.casefold()] > 1:
            paths = [str(g.parent / g.stem) for g in groups if g.stem.casefold() == group.stem.casefold()]
            message = (
                f"Expected one exact scan stem, or an explicit file. Found ambiguous region {group.stem!r}: {paths}."
            )
            failure = ReaderFormatError(message)
            add_source_note(failure, _LAYOUT, group.parent)
            raise failure
    return selected


def _inventory(
    source: Path | None, root: DatasetRoot, *, elements: frozenset[Element] | Literal["all"]
) -> tuple[tuple[ScanGroup, ...], list[Path]]:
    """Group directory scans or restrict a direct input to its explicitly requested pair."""
    if source is None:
        scans, sidecars = _visible_entries(root)
        return group_scans(scans), sidecars

    if not is_qptiff(source) and source.suffix.lower() not in {".tif", ".tiff"}:
        message = f"Expected a .qptiff or QPI .tif/.tiff. Found filename {source.name!r}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _IMAGE, source)
        raise failure
    extended = source.name.lower().endswith(".er.qptiff")
    if elements != "all" and "companion_image" in elements and not extended:
        message = "companion_image requires a directory or an explicit .er.qptiff reference."
        raise ValueError(message)

    paths: list[Path] = [root.path / source.name]
    if elements == {"instance_labels"}:
        return group_scans(paths), []

    with reading(_LAYOUT, root.path):
        entries = list_directory(root.path)
    if extended and (elements == "all" or "companion_image" in elements):
        stem = scan_stem(source)
        paths.extend(path for path in entries if is_qptiff(path) and path.stem == stem and scan_stem(path) == stem)
    return group_scans(paths), [path for path in entries if path.name.casefold().endswith(_SIDECAR_SUFFIXES)]


def _reference_encoding(group: ScanGroup) -> Literal["extended", "ordinary", "component"]:
    """Identify the preferred encoding from its staged name, including direct components."""
    if group.extended:
        return "extended"
    return "ordinary" if is_qptiff(group.ordinary[0]) else "component"


def _file_id(path: ArtifactFile) -> tuple[int, int]:
    """Compare selected roles across aliases and hard links with one stat per entry."""
    with reading(_LAYOUT, path):
        stat = path.stat()
    return stat.st_dev, stat.st_ino


def discover_layout(  # noqa: PLR0913 - Separate source, selection and registration inputs.
    path: str | Path,
    *,
    elements: frozenset[Element] | Literal["all"],
    regions: tuple[str, ...] | None,
    label_files: Mapping[str, str | Path],
    labels_to_image: Mapping[str, Affine],
    path_policy: PathPolicy,
) -> QpiLayout:
    """Resolve reference files and masks in lexical scan order.

    Each reference establishes a grid, including for companion-only and
    labels-only requests. Reject aliases between mask and intensity files.
    Labels alone require neither protocol summaries nor channel sidecars.
    """
    with reading(_LAYOUT):
        root, source = DatasetRoot.open_input(path, path_policy=path_policy)
    with reading(_IMAGE):
        explicit = root.caller_file(source) if source is not None else None
    groups, sidecars = _inventory(source, root, elements=elements)
    selected = _select(groups, regions, root)
    if regions is None and label_files and (missing := label_files.keys() - {g.stem for g in selected}):
        message = f"label_files must name selected regions. Unknown regions: {sorted(missing)}."
        raise ValueError(message)

    require_pair = elements != "all" and "companion_image" in elements
    files = {}
    for group in selected:
        with reading(_IMAGE, group.parent):
            reference = explicit or root.file(group.preferred())
        ordinary = None
        if require_pair or (elements == "all" and group.extended and group.ordinary):
            with reading(_COMPANION, group.parent):
                ordinary = root.file(group.companion())
        files[group] = reference, ordinary

    with reading(_MASK):
        masks = {
            key: MaskSource.from_affine(root.caller_file(file), labels_to_image.get(key))
            for key, file in label_files.items()
        }
    if masks:
        image_ids = {_file_id(image) for variants in files.values() for image in variants if image is not None}
        for mask in masks.values():
            if _file_id(mask.path) in image_ids:
                message = f"The same file cannot supply an image and labels: {mask.path}."
                raise ValueError(message)

    grid_only = elements == {"instance_labels"}
    annotations = _sidecars(root, sidecars, groups, selected) if sidecars and not grid_only else {}
    result = []
    for group, acquisition_id in selected.items():
        prefix = f"{acquisition_id}_" if len(groups) > 1 else ""
        reference, ordinary = files[group]
        primary = inspect_scan(reference, context=_IMAGE, grid_only=grid_only)
        images = []
        if elements == "all" or "fullres_image" in elements:
            images.append(ImageProduct(prefix + "fullres_image", primary))
        if ordinary is not None:
            images.append(ImageProduct(prefix + "companion_image", _inspect_companion(primary, ordinary)))

        mask = masks.get(group.stem)
        result.append(
            Region(
                acquisition_id=acquisition_id,
                stem=group.stem,
                reference=primary,
                reference_encoding=_reference_encoding(group),
                images=tuple(images),
                mask=MaskProduct(prefix + "instance_labels", mask) if mask else None,
                xpd=annotations.get((group, "xpd")),
                channels_csv=annotations.get((group, "csv")),
            )
        )
    return QpiLayout(root, tuple(result))
