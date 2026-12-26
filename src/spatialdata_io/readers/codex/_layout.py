"""Bind staged CODEX exports to regional cell populations and reference grids.

The inventory supplies staged names and constraints. Resolve ownership
before filtering, then validate the selected files and inspect their TIFF
headers. A mask alone needs its reference grid. An emitted montage uses
the nearest channel-name file only when embedded labels are incomplete.

Processor tokens are case-insensitive. Sample prefixes are literal.
Select the signal before choosing between CSV and FCS encodings of the
same export. Numbered keys use at least three decimal digits. Unnumbered
scans keep their inventory ranks even when selected alone.

A CIM reference requires a population or independent regional Processor
evidence. Fusion requires an explicit image override alongside cells.
These reader policies establish association. Only a separate affine
registers a scan to the table pixel grid.

References
----------
- `Akoya, CODEX Processor outputs
  <https://help.codex.bio/codex/processor/technical-notes/expected-output>`_
- `Akoya, Phenochart 2.2.0, Appendix B, QPTIFF specification
  <https://www.quanterix.com/wp-content/uploads/2026/01/Phenochart-User-Guide-for-version-2.2.0.pdf#page=52>`_
"""

from __future__ import annotations

import errno
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._akoya._images import inspect_scan
from spatialdata_io.readers._akoya._labels import MaskSource
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.paths.artifacts import DatasetRoot
from spatialdata_io.readers._utils.paths.discovery import require_unique_path
from spatialdata_io.readers.codex._images import Montage, TiffImage, inspect_image, read_montage_names
from spatialdata_io.readers.codex._inventory import IMAGE_CONTEXT, LAYOUT_CONTEXT, collect_inventory, marker_id
from spatialdata_io.readers.codex._schemas import CELL_TABLE

if TYPE_CHECKING:
    from collections.abc import Mapping

    from spatialdata.transformations import Affine

    from spatialdata_io.readers._akoya._images import QpiScan
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, PathPolicy
    from spatialdata_io.readers.codex._inventory import ImageCandidates, Inventory, ScanName, TableCandidate

Element = Literal["table", "cell_circles", "cell_labels", "fullres_image"]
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
    sample: str | None = None

    @property
    def table_key(self) -> str:
        """Derive the table key from the export's own region, independent of image selection."""
        return "table" if self.region == "flat" else f"{self.region}_table"

    @property
    def circle_key(self) -> str:
        """Use the table's region prefix for its centroid circles."""
        return "cell_circles" if self.region == "flat" else f"{self.region}_cell_circles"


@dataclass(frozen=True, slots=True)
class ScanReference:
    """An inspected scan with the identity and encoding of its staged filename."""

    image: QpiScan
    name: ScanName
    encoding: Literal["ordinary", "extended"]


@dataclass(frozen=True, slots=True)
class RegionMask:
    """A selected segmentation bound to its output name."""

    key: str
    source: MaskSource


@dataclass(frozen=True, slots=True)
class RasterSource:
    """A reference grid with its selected image and segmentation products."""

    acquisition_id: str
    reference: TiffImage | ScanReference
    image_key: str | None
    mask: RegionMask | None

    @property
    def image(self) -> TiffImage | QpiScan:
        """Return the inspected image used for placement and lazy construction."""
        return self.reference.image if isinstance(self.reference, ScanReference) else self.reference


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


def _select_table(candidates: list[TableCandidate], signal: str | None) -> TableCandidate:
    """Choose one export by signal, then prefer CSV among equivalent encodings."""
    selected = candidates if signal is None else [item for item in candidates if item.signal == signal]
    if not selected:
        message = (
            f"Expected a table with the {signal!r} suffix for {candidates[0].region}. "
            f"Found table candidates {[item.path for item in candidates]}."
        )
        raise ReaderFormatError(message)

    exports = {(item.path.parent, item.path.stem.casefold()) for item in selected}
    if len(exports) > 1:
        message = f"Expected one regional table. Found {len(exports)} candidates in {[item.path for item in selected]}."
        raise ReaderFormatError(message)

    encodings = {item.kind: item for item in selected}
    if len(encodings) != len(selected):
        message = f"Expected one file per encoding. Found duplicate candidates {[item.path for item in selected]}."
        raise ReaderFormatError(message)
    return encodings.get("csv") or encodings["fcs"]


def _selected_tables(
    inventory: Inventory,
    table_ids: dict[str, str],
    signal: str | None,
    used: set[tuple[int, int]],
) -> dict[str, CellTableSource]:
    """Resolve the signal and acquisition for every selected population before image work."""
    if signal and not table_ids:
        msg = "compensation requires a CODEX cell table in at least one selected region."
        raise ValueError(msg)

    root = inventory.root
    override = inventory.table_file
    runs: set[Path] = set()
    result = {}
    with reading(CELL_TABLE, root.path):
        for name, selector in table_ids.items():
            selected = _select_table(inventory.tables[selector], signal)
            if selected.run is not None:
                runs.add(selected.run)

            path = root.file(selected.path) if override is None else root.caller_file(override)
            _claim(path, used)
            native = selector != "flat" or selected.path.parent.name.casefold() in {"compensated", "uncompensated"}
            result[name] = CellTableSource(path, selected.kind, selected.signal, selector, native, selected.sample)

        if len(runs) > 1:
            message = f"Expected one segmentation run. Found {sorted(runs)!s}."
            raise ReaderFormatError(message)
    return result


def _file_id(path: ArtifactFile) -> tuple[int, int]:
    """Identify a physical file across staged symlinks and hard links."""
    stat = path.stat()
    return stat.st_dev, stat.st_ino


def _montage_labels(path: Path, inventory: Inventory, count: int) -> tuple[str, ...] | None:
    """Share the nearest channelNames.txt across montages, checking each grid independently."""
    with reading(_CHANNEL_CONTEXT):
        found = inventory.montage_sidecar(path)
    if found is None:
        return None

    with reading(_CHANNEL_CONTEXT, found):
        # Containment is specific to the staged path. Labels belong to the physical file.
        key = inventory.sidecar_ids.get(found)
        if key is None:
            sidecar = inventory.root.file(found)
            key = _file_id(sidecar)
            inventory.sidecar_ids[found] = key
            if key not in inventory.montage_names:
                inventory.montage_names[key] = read_montage_names(sidecar)

        names = inventory.montage_names[key]
        if len(names) != count:
            message = f"Expected {count} channel names for {path.name}. Found {len(names)}."
            raise ReaderFormatError(message)
        return names


def _claim(path: ArtifactFile, used: set[tuple[int, int]]) -> None:
    """Reject multiple uses of one physical file, including symlink and hard-link aliases."""
    with reading(LAYOUT_CONTEXT, path):
        key = _file_id(path)
        if key in used:
            message = "Expected independent selected artifacts. Found the same file in multiple roles or regions."
            raise ReaderFormatError(message)
        used.add(key)


def _marker_planes(choices: ImageCandidates) -> tuple[list[Path], tuple[tuple[int, int, str], ...]]:
    """Order one region by numeric cycle and channel, rejecting duplicate acquisitions."""
    ordered = []
    for path, match in choices.markers:
        marker = marker_id(match)
        if marker is None:
            message = (
                f"Expected positive cycle and channel numbers and a nonblank marker name safe for portable metadata. "
                f"Found {path.name!r}."
            )
            raise ReaderFormatError(message)
        ordered.append((marker, path))

    ordered.sort()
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
    inventory: Inventory,
    region: str,
    *,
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
    root = inventory.root
    choices = inventory.regions[region]
    override = inventory.image_file
    with reading(IMAGE_CONTEXT, root.path):
        kinds = sum(map(bool, (choices.markers, choices.files, choices.montages))) + len(choices.scans)
        if kinds > 1:
            message = f"Expected one marker set, montage or scan. Found multiple image layouts for {region}."
            raise ReaderFormatError(message)

        markers: tuple[tuple[int, int, str], ...] = ()
        selected_scan = choices.scans[0] if choices.scans else None
        if selected_scan:
            if data_axes is not None or tiff_series is not None:
                msg = "data_axes and tiff_series cannot be used with a QPTIFF."
                raise ValueError(msg)
            _, group = selected_scan
            paths = [group.preferred() if override is None else root.path / override]
        elif choices.markers:
            paths, markers = _marker_planes(choices)
        else:
            paths = [require_unique_path(choices.montages or choices.files, search_path=root.path)]

        files = (root.caller_file(override),) if override is not None else tuple(root.file(p) for p in paths)

    for file in files:
        _claim(file, used)

    reference: ScanReference | TiffImage
    if selected_scan:
        name, group = selected_scan
        scan = inspect_scan(files[0], context=IMAGE_CONTEXT, grid_only=not emit)
        reference = ScanReference(scan, name, "extended" if paths[0] in group.extended else "ordinary")
    else:
        reference = inspect_image(
            files,
            markers=markers,
            montage=bool(choices.montages),
            data_axes=data_axes,
            tiff_series=tiff_series,
            masked=mask is not None,
            emit=emit,
        )
        if emit and isinstance(reference.source, Montage) and reference.source.labels is None:
            montage = reference.source
            names = _montage_labels(paths[0], inventory, montage.cycles * montage.channels)
            if names is not None:
                reference = replace(reference, source=replace(montage, labels=names))

    prefix = choices.prefix
    labels = RegionMask(prefix + "cell_labels", mask) if mask is not None else None
    return RasterSource(choices.acquisition_id, reference, prefix + "fullres_image" if emit else None, labels)


def _bind(own: set[str], other: set[str], requested: tuple[str, ...] | None, *, explicit: bool) -> dict[str, str]:
    """Associate a flat artifact with its sole possible owner.

    Map output regions to original selectors so a named counterpart can
    establish identity without changing the flat artifact's product key.
    Ambiguous owners require an explicit choice.
    """
    result = {name: name for name in own}
    if "flat" not in own:
        return result

    owners = (set(requested) if explicit and requested else other) - {"flat"}
    if not owners:
        return result
    if len(owners) > 1 or owners & own or ("flat" in other and not explicit):
        message = (
            f"Expected one selected region for unnamed exports, use a file override and one region. "
            f"Found possible owners {sorted(owners)}."
        )
        raise ReaderFormatError(message)
    del result["flat"]
    result[owners.pop()] = "flat"
    return result


def _order(inventory: Inventory, regions: tuple[str, ...] | None, available: set[str]) -> tuple[str, ...]:
    """Require the requested population in caller order or use all declared regions."""
    order = regions or tuple(sorted(available))
    if not order:
        message = "Expected a cell table or stitched image. Found no matching regions."
        raise FileNotFoundError(errno.ENOENT, message, str(inventory.root.path))
    if set(order) - available:
        message = f"Expected available regions {sorted(available)}. Found requested regions {order}."
        raise ReaderFormatError(message)
    if inventory.explicit and len(order) != 1:
        msg = "File overrides require exactly one selected CODEX region."
        raise ValueError(msg)
    return order


def _require_family(order: tuple[str, ...], bindings: dict[str, str], role: str) -> None:
    """Require a source of the requested kind for every output region."""
    for name in order:
        if name not in bindings:
            message = f"Expected {role} for selected region {name!r}. Found {sorted(bindings)!s}."
            raise ReaderFormatError(message)


def _table_bindings(inventory: Inventory, populations: set[str], requested: tuple[str, ...] | None) -> dict[str, str]:
    """Associate tables by their regional declarations or by a caller-selected pair.

    Unnumbered scans retain their own selector and mask keys. A regional
    parent can bind them to a numbered population before any subset.
    """
    images = inventory.regions
    explicit = inventory.table_file is not None
    bindings = _bind(populations, set(images), requested, explicit=explicit)
    numbered = populations - {"flat"}
    paired = next(iter(numbered), None) if explicit and inventory.image_file is not None else None
    for scan in inventory.scans():
        if paired and scan.region and paired != scan.region:
            message = f"Expected a table for scan region {scan.region}. Found {paired}."
            raise ReaderFormatError(message)

        region = paired or scan.parent_region
        if scan.number or region is None or region not in numbered:
            continue
        if region in images or region not in bindings or scan.selector in bindings:
            message = f"Expected one reference for {region}. Found ambiguous regional associations."
            raise ReaderFormatError(message)
        bindings[scan.selector] = bindings.pop(region)
    return bindings


def _require_processor_owner(scan: ScanName, inventory: Inventory) -> None:
    """Identify a single compatible regional owner without selecting table encodings."""
    candidates = inventory.tables.get(scan.region, ()) if scan.region else ()
    matches = [item for item in candidates if not scan.sample or not item.sample or item.sample == scan.sample]
    samples = {item.sample for item in matches if item.sample}
    runs = {item.run for item in matches if item.run}
    if len(samples) > 1 or len(runs) > 1:
        message = f"Found ambiguous Processor samples or segmentation runs for {scan.stem}. Select one run."
        raise ReaderFormatError(message)

    if not matches and scan.parent_region is None and scan.region not in inventory.marker_regions:
        message = (
            f"Expected a matching Processor region for {scan.stem}. "
            "Use akoya_qptiff() for a standalone scan or select the associated cells."
        )
        raise ReaderFormatError(message)


def _scan_association(
    reference: ScanReference,
    table: CellTableSource | None,
    inventory: Inventory,
    *,
    image_override: bool,
    regions: tuple[str, ...] | None,
) -> str | None:
    """Check family eligibility and return the region constraint on any selected rows."""
    scan = reference.name
    image = reference.image
    with reading(SourceIdentity("codex", "QPI scan", image.description_version), image.tiff.path):
        if image.family == "fusion":
            if not image_override or table is None:
                message = (
                    "Fusion requires fullres_image_file and a selected cell population. "
                    "Use akoya_qptiff() for a standalone scan."
                )
                raise ReaderFormatError(message)
        elif image.family != "cim":
            message = (
                f"Expected a CIM or Fusion reference. Found {image.generation}. Use akoya_qptiff() for other scans."
            )
            raise ReaderFormatError(message)

        if table is None:
            if inventory.image_file is not None and not image_override:
                message = "A direct CIM scan requires cell_table_file. Use akoya_qptiff() for a standalone scan."
                raise ReaderFormatError(message)
            _require_processor_owner(scan, inventory)
            return None
        if not inventory.explicit and scan.sample and table.sample and scan.sample != table.sample:
            message = (
                f"Expected matching sample prefixes or an explicit source. Found {table.path.name} and {scan.stem}."
            )
            raise ReaderFormatError(message)

        if table.region != "flat":
            return table.region
        if scan.region:
            return scan.region

        # An implicit flat export must declare the scan stem as its literal region.
        if inventory.table_file is not None and (inventory.image_file is not None or regions):
            return None
        return scan.stem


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
    inventory: Inventory, order: tuple[str, ...], image_ids: dict[str, str], masks: dict[str, MaskSource]
) -> None:
    """Check selected masks and product keys before any TIFF inspection."""
    selected = [image_ids[name] for name in order if name in image_ids]
    if masks.keys() - set(selected):
        msg = "label_files must identify selected reference images with matching regions."
        raise ValueError(msg)
    if len({inventory.regions[name].prefix for name in selected}) != len(selected):
        message = (
            f"Expected distinct output keys, select one reference with regions or fullres_image_file. "
            f"Found competing image selectors {selected}."
        )
        failure = ReaderFormatError(message)
        add_source_note(failure, IMAGE_CONTEXT, inventory.root.path)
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

    with reading(LAYOUT_CONTEXT):
        root, supplied = DatasetRoot.open_input(path, path_policy=path_policy)

    used: set[tuple[int, int]] = set()
    masks, excluded = _masks(root, label_files, labels_to_image, used)
    inventory = collect_inventory(
        root,
        supplied,
        cell_table_file=cell_table_file,
        fullres_image_file=fullres_image_file,
        compensation=compensation,
        cells=cells,
        references=regions if emit else tuple(masks),
        masks=excluded,
    )

    images = inventory.regions
    populations = set(inventory.tables) if cells else set()
    references = set(images) if emit else images.keys() & masks.keys()
    with reading(LAYOUT_CONTEXT, root.path):
        table_ids = _table_bindings(inventory, populations, regions)
        image_ids = _bind(references, populations, regions, explicit=inventory.image_file is not None)
        available = table_ids.keys() | image_ids.keys() if emit or not cells else set(table_ids)
        order = _order(inventory, regions, available)

    _check_references(inventory, order, image_ids, masks)
    if inventory.table_file is not None or (elements is not None and cells):
        with reading(CELL_TABLE):
            _require_family(order, table_ids, "a cell table")
    if inventory.image_file is not None or (elements is not None and emit):
        with reading(IMAGE_CONTEXT):
            _require_family(order, image_ids, "an image")

    target = table_target if elements is None or "table" in elements else None
    circles = elements is None or "cell_circles" in elements
    sources: list[CellRegion | ImageRegion] = []
    selected = {name: table_ids[name] for name in order if name in table_ids}
    selected_tables = _selected_tables(inventory, selected, compensation, used)

    for name in order:
        image_id = image_ids.get(name)
        table = selected_tables.get(name)
        raster = None
        if image_id is not None:
            raster = _raster(
                inventory,
                image_id,
                mask=masks.get(image_id),
                used=used,
                emit=emit,
                data_axes=data_axes,
                tiff_series=tiff_series,
            )

        if raster and isinstance(raster.reference, ScanReference):
            expected = _scan_association(
                raster.reference, table, inventory, image_override=fullres_image_file is not None, regions=regions
            )
        elif table and table.region != "flat":
            expected = table.region
        else:
            expected = None if name == "flat" else name

        if table is not None:
            sources.append(CellRegion(name, table, expected, target, circles, raster))
        elif raster is not None:
            sources.append(ImageRegion(name, raster))
        else:
            message = f"Expected a table or image. Found {name}."
            failure = ReaderFormatError(message)
            add_source_note(failure, LAYOUT_CONTEXT, root.path)
            raise failure

    with reading(_EXPERIMENT_CONTEXT):
        experiment = None if experiment_file is None else root.caller_file(experiment_file)
    return CodexLayout(root, tuple(sources), experiment)
