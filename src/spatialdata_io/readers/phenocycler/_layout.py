"""Resolve processed QPI scans, bit-depth pairs and sidecars to regional paths.

A local scan may have three siblings, for example::

    Tonsil_Scan1.qptiff
    Tonsil_Scan1.er.qptiff
    Tonsil_Scan1.xpd

Directory discovery pairs ordinary and extended-range files by directory and
basename and prefers the extended-range image. An explicit file selects that
variant unless both bit depths are requested. A scan suffix is removed only
when the shortened region name is unique.

In a HuBMAP deposit, a scan under ``raw/images/`` can have channel annotations
under ``lab_processed/images/``. A scan-specific sidecar takes precedence. A
generic ``qptiff.channels.csv`` requires a single associated scan in the deposit,
even when the caller selects one region. Discovery skips the acquisition tree
``raw/images/phenocycler/`` and returns validated paths before TIFF inspection.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.names import colliding_element_names, sanitize_element_name
from spatialdata_io.readers._utils.paths import (
    list_directory,
    normalize_dataset_root,
    require_caller_file,
    require_metadata_directory,
    require_metadata_file,
)
from spatialdata_io.readers.phenocycler._labels import MaskSource, bind_masks, exclude_mask_files, resolve_mask_files

if TYPE_CHECKING:
    from collections.abc import Iterable

    from spatialdata.transformations import Affine

    from spatialdata_io.readers._utils.paths import ArtifactFile, DatasetRoot, PathPolicy

_LAYOUT = ReaderErrorContext("phenocycler", "QPI scan layout")
_IMAGE = ReaderErrorContext("phenocycler", "QPI scan")
_XPD = ReaderErrorContext("phenocycler", "XPD protocol")
_CHANNELS = ReaderErrorContext("phenocycler", "channels.csv")
_EXTENSION = re.compile(r"(?:\.er\.qptiff|\.qptiff|\.ome\.tiff?|\.tiff?)$", re.IGNORECASE)
_SCAN_SUFFIX = re.compile(r"_Scan[0-9]+$", re.IGNORECASE)
_REGION = re.compile(r"(?<![a-z])reg([0-9]+)", re.IGNORECASE)
_ACQUISITION_DIR = ("raw", "images", "phenocycler")
_GENERIC_CHANNELS = "qptiff.channels.csv"
_SIDECAR_SUFFIX = re.compile(r"\.xpd$|[._-]channels\.csv$")


@dataclass(frozen=True, slots=True)
class ScanFiles:
    """One scan with the selected bit-depth variant and an optional ordinary counterpart."""

    region: str
    image: ArtifactFile
    lower_bit_depth: ArtifactFile | None


@dataclass(frozen=True, slots=True)
class ScanCandidate:
    """Logical filenames grouped before artifact validation."""

    region: str
    primary: tuple[Path, ...]
    lower_bit_depth: tuple[Path, ...] = ()

    def resolve(
        self,
        root: DatasetRoot,
        *,
        context: ReaderErrorContext,
        read_all_bit_depths: bool = False,
        explicit: tuple[Path, ArtifactFile] | None = None,
    ) -> ScanFiles:
        """Validate only the primary raster and any requested companion."""
        primary = _resolve_variant(root, self.primary, context=context, explicit=explicit)
        lower = (
            _resolve_variant(root, self.lower_bit_depth, context=context, explicit=explicit)
            if read_all_bit_depths and self.lower_bit_depth
            else None
        )
        return ScanFiles(self.region, primary, lower)


@dataclass(frozen=True, slots=True)
class RegionFiles:
    """One scan and its optional metadata artifacts."""

    scan: ScanFiles
    xpd: ArtifactFile | None
    channels_csv: ArtifactFile | None
    mask: MaskSource | None = None


@dataclass(frozen=True, slots=True)
class QpiLayout:
    """Validated input paths in the requested region order."""

    root: DatasetRoot
    regions: tuple[RegionFiles, ...]


def _base(path: Path) -> str:
    """Strip the complete raster extension so ordinary and extended-range paths pair."""
    return _EXTENSION.sub("", path.name)


def _extended(path: Path) -> bool:
    """Identify the extended-range QPTIFF variant by its compound suffix."""
    return path.name.lower().endswith(".er.qptiff")


def is_qptiff(path: Path) -> bool:
    """Check the filename of a processed QPTIFF, without accessing it."""
    return path.name.lower().endswith(".qptiff") and not path.name.lower().endswith(".raw.qptiff")


def _region_name(base: str) -> str | None:
    """Normalize an embedded CODEX region token to its padded numeric name."""
    match = _REGION.search(base)
    if match is None:
        return None
    return "reg" + (match.group(1).lstrip("0") or "0").zfill(3)


def _resolve_variant(
    root: DatasetRoot,
    paths: tuple[Path, ...],
    *,
    context: ReaderErrorContext,
    explicit: tuple[Path, ArtifactFile] | None,
) -> ArtifactFile:
    """Resolve one unambiguous bit-depth variant, reusing an explicitly validated path."""
    path = paths[0]
    if len(paths) > 1:
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"two files at the same bit-depth rank ({path.name!r} and {paths[1].name!r})",
            expected="one ordinary QPI and at most one extended-range companion per scan",
        )
    if explicit is not None and path == explicit[0]:
        return explicit[1]
    return require_metadata_file(root, path, context=context)


def discover_scans(files: Iterable[Path]) -> tuple[ScanCandidate, ...]:
    """Pair QPI variants and assign scan names using only directory entries."""
    groups: dict[tuple[Path, str], dict[bool, list[Path]]] = defaultdict(lambda: {True: [], False: []})
    for path in sorted(files):
        groups[path.parent, _base(path).lower()][_extended(path)].append(path)

    primary = tuple(
        (variants[True], variants[False]) if variants[True] else (variants[False], []) for variants in groups.values()
    )
    raw_bases = (_base(paths[0]) for paths, _ in primary)
    bases = tuple(
        _region_name(base) or sanitize_element_name(base, source="QPI filename", parameter=None) for base in raw_bases
    )
    shortened = tuple(_SCAN_SUFFIX.sub("", base) or base for base in bases)
    counts = Counter(name.lower() for name in shortened)
    regions = tuple(base if counts[short.lower()] > 1 else short for base, short in zip(bases, shortened, strict=True))
    return tuple(
        ScanCandidate(region, tuple(paths), tuple(other))
        for region, (paths, other) in zip(regions, primary, strict=True)
    )


def validate_scan_names(scans: Sequence[ScanCandidate], *, context: ReaderErrorContext) -> None:
    """Reject name collisions among the requested scans."""
    if clashes := colliding_element_names(scan.region for scan in scans):
        raise ReaderFormatError(
            context=context,
            path=next(scan.primary[0] for scan in scans if scan.region in clashes),
            found=f"multiple scans mapping to region names {clashes}",
            expected="distinct region names after removing the QPI extension and scan suffix",
        )


def _visible_entries(root: DatasetRoot) -> tuple[Path, ...]:
    """Collect scan and sidecar entries outside raw acquisition and hidden trees."""
    entries: list[Path] = []
    directories: list[tuple[Path, frozenset[Path]]] = [(root.path, frozenset((root.path,)))]
    while directories:
        directory, ancestry = directories.pop()
        for path in list_directory(directory, context=_LAYOUT):
            name = path.name.lower()
            if name.startswith(".") or name == "__macosx" or name.endswith(".zarr"):
                continue
            parts = tuple(part.lower() for part in path.relative_to(root.path).parts)
            if parts[-len(_ACQUISITION_DIR) :] == _ACQUISITION_DIR:
                continue
            if is_qptiff(path) or name.endswith((".xpd", "channels.csv")):
                entries.append(path)
            elif path.is_dir():
                artifact = require_metadata_directory(root, path, context=_LAYOUT)
                target = artifact.resolve(strict=True)
                if target in ancestry:
                    raise ReaderFormatError(
                        context=_LAYOUT,
                        path=path,
                        found="a recursive directory symlink",
                        expected="a directory tree without ancestry cycles",
                    )
                directories.append((path, ancestry | {target}))
    return tuple(sorted(entries))


def _processed_dir(scan: Path, root: DatasetRoot) -> Path | None:
    """Find the HuBMAP processed image directory associated with a raw scan."""
    for ancestor in scan.parents:
        if ancestor.name == "raw":
            candidate = ancestor.parent / "lab_processed" / "images"
            return candidate if candidate.is_relative_to(root.path) else None
        if ancestor == root.path:
            break
    return None


def _index_sidecars(entries: Sequence[Path]) -> dict[tuple[Path, str, str], list[Path]]:
    """Group sidecars by directory, scan stem and type for nearest-file lookup."""
    sidecars: dict[tuple[Path, str, str], list[Path]] = defaultdict(list)
    for path in entries:
        name = path.name.lower()
        if name == _GENERIC_CHANNELS:
            sidecars[path.parent, "", "channels.csv"].append(path)
        elif match := _SIDECAR_SUFFIX.search(name):
            scan = _EXTENSION.sub("", name[: match.start()])
            sidecars[path.parent, scan, name[match.start() + 1 :]].append(path)
    return sidecars


def _match_sidecar(
    root: DatasetRoot,
    image: Path,
    candidates: Mapping[tuple[Path, str, str], Sequence[Path]],
    context: ReaderErrorContext,
    suffix: str,
) -> ArtifactFile | None:
    """Resolve the nearest uniquely named scan sidecar in the local or processed directory."""
    name = _base(image).lower()
    processed = _processed_dir(image, root)
    for directory in (image.parent, processed):
        if directory is None:
            continue
        matches = candidates.get((directory, name, suffix), ())
        if len(matches) > 1:
            raise ReaderFormatError(
                context=context,
                path=directory,
                found=f"multiple sidecars matching {image.name!r}: {[path.name for path in matches]}",
                expected="at most one matching sidecar in the nearest directory",
            )
        if matches:
            return require_metadata_file(root, matches[0], context=context)
    return None


def _generic_channels(
    root: DatasetRoot,
    image: Path,
    candidates: Mapping[tuple[Path, str, str], Sequence[Path]],
    scan_counts: Counter[Path],
) -> ArtifactFile | None:
    """Use a generic HuBMAP panel only when it can identify a single scan."""
    processed = _processed_dir(image, root)
    if processed is None:
        return None
    matches = candidates.get((processed, "", "channels.csv"), ())
    if not matches:
        return None
    if len(matches) != 1 or scan_counts[processed] != 1:
        raise ReaderFormatError(
            context=_CHANNELS,
            path=processed,
            found=f"{len(matches)} generic channels CSV files for {scan_counts[processed]} scans",
            expected="one qptiff.channels.csv corresponding to one scan, or a scan-specific channels CSV",
        )
    return require_metadata_file(root, matches[0], context=_CHANNELS)


def _select_regions(scans: tuple[ScanCandidate, ...], regions: tuple[str, ...] | None) -> tuple[ScanCandidate, ...]:
    """Select scans in caller order and reject missing or ambiguous region names."""
    if regions is None:
        selected = scans
    else:
        sources: dict[str, list[ScanCandidate]] = defaultdict(list)
        for scan in scans:
            sources[scan.region.lower()].append(scan)
        if unknown := [region for region in regions if region.lower() not in sources]:
            message = f"Unknown regions {unknown}. Available regions: {[scan.region for scan in scans]}."
            raise ValueError(message)
        selected = tuple(scan for region in regions for scan in sources[region.lower()])
    validate_scan_names(selected, context=_LAYOUT)
    return selected


def normalize_regions(regions: Sequence[str] | None) -> tuple[str, ...] | None:
    """Validate requested coordinate regions before inspecting any artifacts."""
    if regions is None:
        return None
    if isinstance(regions, str | bytes) or not isinstance(regions, Sequence):
        message = "regions must be a sequence of region names."
        raise TypeError(message)
    if not regions:
        message = "regions must contain at least one name."
        raise ValueError(message)
    if any(not isinstance(name, str) for name in regions):
        message = "regions must contain strings."
        raise TypeError(message)
    if any(not name.strip() for name in regions):
        message = "regions must contain nonempty names."
        raise ValueError(message)
    names = tuple(
        _region_name(name) or sanitize_element_name(name, source="QPI region", parameter=None) for name in regions
    )
    if clashes := colliding_element_names(names):
        message = f"Repeated region selections: {clashes}."
        raise ValueError(message)
    return names


def _single_source(
    source: Path, *, read_all_bit_depths: bool, path_policy: PathPolicy
) -> tuple[DatasetRoot, tuple[Path, ...], tuple[Path, ...], tuple[Path, ArtifactFile]]:
    """Bind an explicit TIFF and discover its requested bit-depth counterpart beside it."""
    root = normalize_dataset_root(source.parent, context=_LAYOUT, path_policy=path_policy)
    lexical: Path = root.path / source.name
    selected = require_caller_file(root, source if source.is_absolute() else source.name, context=_IMAGE)
    if _EXTENSION.search(source.name) is None or source.name.lower().endswith(".raw.qptiff"):
        raise ReaderFormatError(
            context=_IMAGE, path=source, found=f"filename {source.name!r}", expected="a .qptiff or QPI .tif/.tiff"
        )
    neighbors = list_directory(lexical.parent, context=_LAYOUT)
    scans = [lexical]
    if read_all_bit_depths and is_qptiff(lexical):
        base = _base(lexical).lower()
        scans.extend(
            entry for entry in neighbors if entry != lexical and is_qptiff(entry) and _base(entry).lower() == base
        )
    return root, neighbors, tuple(scans), (lexical, selected)


def discover_layout(  # noqa: PLR0913 - Scan selection and explicit label registrations.
    path: str | Path,
    *,
    regions: tuple[str, ...] | None,
    read_all_bit_depths: bool,
    path_policy: PathPolicy,
    labels: str | Path | Mapping[str, str | Path] | None = None,
    labels_to_image: Affine | Mapping[str, Affine] | None = None,
) -> QpiLayout:
    """Find the selected QPI scans and their bounded sidecar inputs."""
    source = Path(path).expanduser()
    explicit = None
    if source.is_dir():
        root = normalize_dataset_root(source, context=_LAYOUT, path_policy=path_policy)
        entries = _visible_entries(root)
        candidates = tuple(entry for entry in entries if is_qptiff(entry))
    else:
        root, entries, candidates, explicit = _single_source(
            source, read_all_bit_depths=read_all_bit_depths, path_policy=path_policy
        )

    mask_files = resolve_mask_files(root, labels, context=ReaderErrorContext("phenocycler", "segmentation mask"))
    if mask_files:
        excluded = {file.resolve() for file in mask_files.values()}
        if explicit is not None and explicit[1].resolve() in excluded:
            message = "The same file cannot supply the image and labels."
            raise ValueError(message)
        candidates = tuple(exclude_mask_files(candidates, excluded))
    if not candidates:
        raise ReaderFormatError(
            context=_LAYOUT, path=root.path, found="no processed QPTIFF scans", expected="at least one .qptiff scan"
        )

    sidecars = _index_sidecars(entries)
    scans = discover_scans(candidates)
    # A generic panel must identify one scan in the deposit, even for a regional subset.
    processed_counts = Counter(
        directory for scan in scans if (directory := _processed_dir(scan.primary[0], root)) is not None
    )
    selected_scans = _select_regions(scans, regions)
    if read_all_bit_depths and (
        clashes := colliding_element_names(
            [scan.region for scan in selected_scans]
            + [f"{scan.region}_8bit" for scan in selected_scans if scan.lower_bit_depth]
        )
    ):
        raise ReaderFormatError(
            context=_LAYOUT,
            path=root.path,
            found=f"derived bit-depth names colliding with region names {clashes}",
            expected="distinct region names including the _8bit companion name",
        )

    masks = bind_masks(
        mask_files,
        labels_to_image,
        image_regions=[scan.region for scan in selected_scans],
        region_count=len(selected_scans),
    )
    result = []
    for candidate in selected_scans:
        entry = candidate.primary[0]
        scan = candidate.resolve(root, context=_IMAGE, read_all_bit_depths=read_all_bit_depths, explicit=explicit)
        xpd = _match_sidecar(root, entry, sidecars, _XPD, "xpd")
        channels = _match_sidecar(root, entry, sidecars, _CHANNELS, "channels.csv") or _generic_channels(
            root, entry, sidecars, processed_counts
        )
        result.append(RegionFiles(scan, xpd, channels, masks.get(scan.region)))
    return QpiLayout(root, tuple(result))
