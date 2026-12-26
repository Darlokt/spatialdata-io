"""Discover one Stereo-seq dataset: layout family, sample and the selected products.

SAW (Stereo-seq Analysis Workflow) writes one of three directory families. The
family is recognized from the immediate directory names; it is not a SAW
release. A common version across all selected count GEFs supplies the
format version ``gef-<n>`` from their root attributes. Only selected
products are resolved; ``<sample>`` is the chip serial (``SN``) and ``<stain>`` the
microscopy stain (for example ``ssDNA``).

Compact numbered workflow (pinned ``stereoPipeline.sh``)::

    run/
    ├── 02.count/           <sample>.raw.gef
    ├── 03.register/        <sample>_regist.tif, <sample>_mask.tif
    ├── 04.tissuecut/       <sample>.tissue.gef or <sample>.gef
    ├── 041.cellcut/        <sample>.cellbin.gef
    ├── 05.spatialcluster/  <sample>.spatial.cluster.h5ad
    └── 051.cellcluster/    <sample>.cell.cluster.h5ad

SAW 7.0 and 7.1 numbered layout (user manuals A8 and A9)::

    run/
    ├── 03.count/           <sample>.raw.gef
    ├── 04.register/        <stain>_<sample>_regist.tif, _mask.tif, _tissue_cut.tif
    ├── 05.tissuecut/       <sample>.tissue.gef, <sample>.gef
    ├── 051.cellcut/        <sample>[.adjusted].cellbin.gef,
    │                       <stain>_<sample>_mask_edm_dis_<distance>.tif
    ├── 06.spatialcluster/  <sample>.bin<N>_<r>.spatial.cluster.h5ad
    └── 061.cellcluster/    <sample>[.adjusted].cell.cluster.h5ad

SAW 8.0 to 8.2 ``outs`` layout; the task root or ``outs`` itself may be passed::

    task/outs/
    ├── feature_expression/ <sample>{.gef,.raw.gef,.tissue.gef,.cellbin.gef,.adjusted.cellbin.gef}
    ├── analysis/           <sample>.bin<N>_<r>.h5ad, <sample>.cellbin_<r>[.adjusted].h5ad
    └── image/              <sample>_<stain>_{regist,tissue_cut,mask,mask_edm_dis_<distance>}.tif,
                            bin1_img.tif, bin1_img_tissue_cut.tif

A flat directory of exported files is the fourth family; its count files need
explicit ``*_counts_file`` paths. ``<r>`` is the clustering resolution; older
numbered exports may omit bin and resolution from analysis names.

Parse logical entries before resolving symlinks. A chip selector filters
these identities and cannot change how the reader splits a stain name.
Only count populations and images needing discovery cause directory scans.
An unnamed expression image needs independent local chip evidence before it
can share a calibrated frame.

References
----------
- `SAW 8.2 count outputs
  <https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/analysis/outputs/count-outputs>`_
- `STOmics gene expression format
  <https://stereotoolss-organization.gitbook.io/saw-user-manual-v8.2/advanced/expression-matrix-format>`_
- `Compact SAW workflow
  <https://github.com/STOmics/SAW/blob/41e70aa12bb16da8c9ddae344863cef2ca12f735/script/stereoPipeline.sh#L99-L109>`_
- `SAW 7.1 user manual, output tables
  <https://github.com/STOmics/SAW/blob/cebf5171105c7896539535a60ac8f293e2f62c4f/Documents/UserManual/Stereo-seq_Analysis_Workflow_User_Manual_A9.pdf>`_
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, get_args

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.names import sanitize_element_name
from spatialdata_io.readers._utils.paths.artifacts import DatasetRoot
from spatialdata_io.readers._utils.paths.discovery import list_directory
from spatialdata_io.readers.stereoseq._metadata import image_pitch, inspect_cells, inspect_square, reconcile_counts

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, PathPolicy
    from spatialdata_io.readers.stereoseq._metadata import CellSource, SquareSource

CellRole = Literal["cells", "adjusted_cells"]
CountRole = Literal["bins", CellRole]
RasterRole = Literal[
    "registered_images",
    "cell_masks",
    "tissue_masks",
    "distance_masks",
    "expression_image",
    "expression_tissue_mask",
]
Element = Literal[CountRole, "analyses", RasterRole]
type Family = Literal["compact_numbered", "numbered", "outs", "flat"]
type Population = int | CellRole

_LAYOUT = SourceIdentity("stereoseq", "dataset layout")
_COUNT_ROLES: tuple[CountRole, ...] = get_args(CountRole)
_RASTERS: frozenset[RasterRole] = frozenset(get_args(RasterRole))
_CELL_ROLES: tuple[CellRole, ...] = get_args(CellRole)
_UNNAMED: dict[str, RasterRole] = {
    "bin1_img.tif": "expression_image",
    "bin1_img_tissue_cut.tif": "expression_tissue_mask",
}

# The same rules select directories to list and products to accept in each.
_DIRECTORIES: dict[Family, dict[str, frozenset[Element]]] = {
    "compact_numbered": {
        "02.count": frozenset({"bins"}),
        "03.register": _RASTERS,
        "04.tissuecut": frozenset[Element]({"bins", *_RASTERS}),
        "041.cellcut": frozenset(_CELL_ROLES),
    },
    "numbered": {
        "03.count": frozenset({"bins"}),
        "04.register": _RASTERS,
        "05.tissuecut": frozenset[Element]({"bins", *_RASTERS}),
        "051.cellcut": frozenset[Element]({*_CELL_ROLES, "distance_masks"}),
    },
    "outs": {"feature_expression": frozenset(_COUNT_ROLES), "image": _RASTERS},
}
_SUFFIXES: tuple[tuple[str, CountRole], ...] = (
    (".adjusted.cellbin.gef", "adjusted_cells"),
    (".cellbin.gef", "cells"),
    (".tissue.gef", "bins"),
    (".raw.gef", "bins"),
    (".gef", "bins"),
)
_IMAGE_SUFFIXES: tuple[tuple[str, RasterRole, str], ...] = (
    ("_regist.tif", "registered_images", "registered_image"),
    ("_tissue_cut.tif", "tissue_masks", "tissue_mask"),
    ("_mask.tif", "cell_masks", "cell_mask"),
)
_HISTORICAL_ANALYSES: tuple[tuple[str, CellRole | None], ...] = (
    (".adjusted.cell.cluster.h5ad", "adjusted_cells"),
    (".cell.cluster.h5ad", "cells"),
    (".spatial.cluster.h5ad", None),
)
_DECIMAL = r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
_BIN_ANALYSIS = re.compile(
    rf"(?P<sample>.+)\.bin(?P<bin>[1-9][0-9]*)_(?P<resolution>{_DECIMAL})(?:\.spatial\.cluster)?\.h5ad"
)
_CELL_ANALYSIS = re.compile(rf"(?P<sample>.+)\.cellbin_(?P<resolution>{_DECIMAL})(?P<adjusted>\.adjusted)?\.h5ad")
_DISTANCE_MASK = re.compile(r"(?P<stem>.+)_mask_edm_dis_(?P<distance>[1-9][0-9]*)\.tif")


@dataclass(frozen=True, slots=True)
class CountName:
    """One logical GEF identity before validation or resolution."""

    path: Path
    serial: str
    role: CountRole
    qualified: bool = False


@dataclass(frozen=True, slots=True)
class RasterName:
    """A raster belongs to a named chip or to the whole expression run."""

    path: Path
    serial: str | None
    role: RasterRole
    key: str
    stain: str | None = None


@dataclass(frozen=True, slots=True)
class AnalysisSource:
    """Hold filename evidence; historical names may omit bin or clustering resolution.

    ``clustering_resolution`` is the filename's clustering resolution as an element-name
    fragment: ``.`` becomes ``_``, ``+`` is dropped and ``E`` is lowercased
    (``0.50`` gives ``0_50``, ``1E+3`` gives ``1e3``).
    """

    file: ArtifactFile
    population: Population | None
    clustering_resolution: str | None
    sample_id: str


@dataclass(frozen=True, slots=True)
class ImageSource:
    """Hold one validated raster's output name and model kind."""

    file: ArtifactFile
    name: str
    kind: Literal["image", "labels"]


@dataclass(frozen=True, slots=True)
class StereoseqLayout:
    """Selected inputs and the declarations shared by all decoded products."""

    root: DatasetRoot
    dataset_id: str | None
    square: SquareSource | None
    cells: tuple[CellSource, ...]
    analyses: tuple[AnalysisSource, ...]
    images: tuple[ImageSource, ...]
    pitch: int | None
    version: str | None
    calibration_gefs: tuple[CountRole, ...]


def population_stem(population: Population) -> str:
    """Spell a population consistently for raw and derived products."""
    if isinstance(population, int):
        return f"bin_{population}"
    return "cell" if population == "cells" else "adjusted_cell"


def _analysis_source(root: DatasetRoot, logical: Path) -> AnalysisSource:
    """Parse exact documented filename forms, retaining unknown historical facts."""
    name = logical.name
    population: Population | None
    resolution = None
    with reading(_LAYOUT, logical):
        if match := _BIN_ANALYSIS.fullmatch(name):
            sample = match["sample"]
            population = int(match["bin"])
        elif match := _CELL_ANALYSIS.fullmatch(name):
            sample = match["sample"]
            population = "adjusted_cells" if match["adjusted"] else "cells"
        else:
            for suffix, role in _HISTORICAL_ANALYSES:
                if name.endswith(suffix) and name != suffix:
                    population = role
                    sample = name.removesuffix(suffix)
                    break
            else:
                message = f"Expected a documented square/cell clustering H5AD filename. Found {name!r}."
                raise ReaderFormatError(message)

        if sample.endswith(".protein"):
            message = "Expected a transcriptomic H5AD. Found protein analysis."
            raise ReaderFormatError(message)
        if match:
            resolution = match["resolution"].replace(".", "_").replace("+", "").lower()

    with reading(SourceIdentity("stereoseq", "analysis")):
        return AnalysisSource(root.caller_file(logical), population, resolution, sample)


def _count_name(path: Path, *, dataset_id: str | None = None) -> CountName | None:
    """Keep dotted serials intact unless a qualified export is explicitly requested."""
    for suffix, role in _SUFFIXES:
        if not path.name.endswith(suffix):
            continue
        serial = path.name.removesuffix(suffix)
        if not serial or serial.endswith(".protein"):
            return None
        if suffix == ".gef" and dataset_id and serial.startswith(dataset_id + "."):
            qualifier = serial[len(dataset_id) + 1 :]
            if not re.fullmatch(r"[^.]+(?:\.raw)?\.label|[^.]+", qualifier):
                message = f"Expected a stain or region[.raw].label qualifier. Found {qualifier}."
                raise ReaderFormatError(message)
            return CountName(path, dataset_id, role, qualified=True)
        return CountName(path, serial, role)
    return None


def _raster_name(path: Path, family: Family) -> RasterName | None:
    """Split the one stain token at the documented end of a named TIFF."""
    if unnamed := _UNNAMED.get(path.name):
        return RasterName(path, None, unnamed, unnamed)
    if match := _DISTANCE_MASK.fullmatch(path.name):
        stem, role, key = match["stem"], "distance_masks", f"distance_mask_{match['distance']}"
    else:
        for suffix, candidate_role, candidate_key in _IMAGE_SUFFIXES:
            if path.name.endswith(suffix):
                role, key = candidate_role, candidate_key
                stem = path.name.removesuffix(suffix)
                break
        else:
            return None
    if family == "compact_numbered" or "_" not in stem:
        return RasterName(path, stem, role, key)
    if family == "numbered":
        stain, serial = stem.split("_", 1)
    else:
        serial, stain = stem.rsplit("_", 1)
    return RasterName(path, serial, role, key, stain)


def _producer_files(root: DatasetRoot, needed: set[Element]) -> Iterator[tuple[Path, Family, frozenset[Element]]]:
    """List each participating producer once, preserving logical names through aliases."""
    if not needed:
        return

    entries = {p.name: p for p in list_directory(root.path)}
    directories = {
        family: {name for name, products in rules.items() if not needed.isdisjoint(products)}
        for family, rules in _DIRECTORIES.items()
    }
    relevant = [family for family, names in directories.items() if names & entries.keys()]
    if "outs" in entries:
        relevant.append("outs")
    if len(relevant) > 1:
        message = f"Expected one SAW layout family. Found conflicting families {relevant}."
        raise ReaderFormatError(message)
    family: Family = relevant[0] if relevant else "flat"
    if "outs" in entries:
        entries = {p.name: p for p in list_directory(root.directory("outs"))}

    if family == "flat":
        allowed = frozenset[Element](get_args(Element))
        for path in entries.values():
            yield path, family, allowed
        return

    for name in sorted(directories[family] & entries.keys()):
        entry = entries[name]
        for path in list_directory(root.directory(entry)):
            yield entry / path.name, family, _DIRECTORIES[family][name]


def _chip_sources(
    root: DatasetRoot, explicit: set[str], missing: set[CountRole], images: set[RasterRole], *, calibrate: bool
) -> tuple[str | None, dict[CountRole, list[Path]], list[RasterName]]:
    """Identify the chip before resolving the selected names or inspecting any payload."""
    needed = set[Element](missing)
    needed.update(images)
    if calibrate or not images.isdisjoint(_UNNAMED.values()):
        needed.update(_COUNT_ROLES)

    local: set[str] = set()
    candidates: list[CountName] = []
    rasters: list[RasterName] = []
    for path, family, allowed in _producer_files(root, needed):
        if (count := _count_name(path)) and count.role in allowed:
            local.add(count.serial)
            # Raw and flat GEFs identify local chips but require explicit paths for counts.
            if family != "flat" and not path.name.endswith(".raw.gef"):
                candidates.append(count)
        elif (image := _raster_name(path, family)) and image.role in allowed:
            if image.serial is not None:
                local.add(image.serial)
            if image.role in images:
                rasters.append(image)

    inferred = {c.serial for c in candidates if c.role in missing}
    serial = _owner(explicit, inferred, rasters, local)
    paths: dict[CountRole, list[Path]] = {}
    for count in candidates:
        if count.serial == serial:
            paths.setdefault(count.role, []).append(count.path)
    return serial, paths, [r for r in rasters if r.serial in (None, serial)]


def _images(root: DatasetRoot, names: list[RasterName], required: set[RasterRole]) -> tuple[ImageSource, ...]:
    """Choose one deterministic key per stain, role and expansion distance."""
    selected: dict[str, ImageSource] = {}
    for name in names:
        with reading(_LAYOUT, name.path):
            if name.serial == "" or name.stain == "" or (name.role == "distance_masks" and name.stain is None):
                message = "Expected a chip serial and a nonempty stain for stained images and distance masks."
                raise ReaderFormatError(message)
            raw = f"{name.stain}_{name.key}" if name.stain else name.key
            key = sanitize_element_name(raw, source="stereoseq: the image name from its file name", parameter=None)
            if key.lower() in selected:
                previous = selected[key.lower()].file
                message = f"Found duplicate image {key!r}, already supplied by {previous}."
                raise ReaderFormatError(message)
        with reading(SourceIdentity("stereoseq", name.role)):
            file = root.file(name.path)
        selected[key.lower()] = ImageSource(
            file, key, "image" if name.role in ("registered_images", "expression_image") else "labels"
        )
    with reading(_LAYOUT, root.path):
        if missing := required.difference(r.role for r in names):
            message = f"Expected every selected raster product. Found missing image products {sorted(missing)}."
            raise ReaderFormatError(message)
    return tuple(sorted(selected.values(), key=lambda item: item.name))


def _distinct(files: tuple[ArtifactFile, ...]) -> None:
    """Reject identical inodes even through hard links or staged aliases."""
    seen: dict[tuple[int, int], ArtifactFile] = {}
    for path in files:
        info = path.stat()
        key = (info.st_dev, info.st_ino)
        if key in seen:
            message = f"Expected distinct physical artifacts. Found duplicate source {seen[key]}."
            failure = ReaderFormatError(message)
            add_source_note(failure, _LAYOUT, path)
            raise failure
        seen[key] = path


def _overrides(files: dict[CountRole, Path], dataset_id: str | None) -> dict[CountRole, CountName]:
    """Require each explicit GEF filename to identify the requested population."""
    result = {}
    for role, path in files.items():
        with reading(_LAYOUT, path):
            name = _count_name(path, dataset_id=dataset_id)
            if name is None or name.role != role:
                message = f"Expected a transcriptomic {role} GEF with matching population suffix. Found {path.name}."
                raise ReaderFormatError(message)
        result[role] = name
    return result


def _companion_pitch(files: dict[CountRole, ArtifactFile], serial: str) -> int | None:
    """Reconcile the pitch of all selected calibration GEFs without loading counts."""
    pitch = None
    for role, file in files.items():
        value = image_pitch(file, dataset_id=serial, cell=role != "bins")
        if pitch is not None and value != pitch:
            message = f"Expected common grid pitch {pitch} nm. Found conflicting pitch {value} nm."
            failure = ReaderFormatError(message)
            add_source_note(failure, _LAYOUT, file)
            raise failure
        pitch = value
    return pitch


def _owner(explicit: set[str], inferred: set[str], rasters: list[RasterName], local: set[str]) -> str | None:
    """Prefer explicit chip evidence, then selected counts, then named rasters.

    An unnamed raster needs independent local evidence to share a chip frame.
    It may remain anonymous in a raster-only export.
    """
    if len(explicit) > 1:
        message = f"Expected one chip for all selected inputs. Found serial disagreement {sorted(explicit)}."
        raise ReaderFormatError(message)
    ids = explicit or inferred or {r.serial for r in rasters if r.serial is not None}
    if any(r.serial is None for r in rasters):
        if len(local) > 1 or (ids and local != ids):
            message = (
                f"Expected one independently established local chip. "
                f"Found unnamed expression raster with local chips {sorted(local)}."
            )
            raise ReaderFormatError(message)
        ids = local
    if len(ids) > 1:
        message = f"Expected dataset_id when more than one sample is present. Found samples {sorted(ids)}."
        raise ReaderFormatError(message)
    return next(iter(ids), None)


def discover_layout(  # noqa: PLR0913 - Validated product dependencies.
    path: str | Path,
    *,
    elements: frozenset[Element] | Literal["all"],
    dataset_id: str | None,
    bins: tuple[int, ...] | Literal["all"],
    overrides: dict[CountRole, Path],
    analysis_files: tuple[Path, ...],
    borders: bool,
    path_policy: PathPolicy,
) -> StereoseqLayout:
    """Resolve filenames, prove ownership and inspect declarations before decoding.

    Explicit count and analysis paths constrain the chip identity. A
    raster-only read may inspect matching GEF headers to recover pitch.
    An unnamed raster also needs local filenames that independently
    establish ownership before it can share another product's frame.
    """
    with reading(SourceIdentity("stereoseq", "dataset root")):
        root = DatasetRoot.open(path, path_policy=path_policy)
    analyses = tuple(_analysis_source(root, p) for p in analysis_files)
    supplied = _overrides(overrides, dataset_id)
    explicit = {a.sample_id for a in analyses} | {c.serial for c in supplied.values()}
    if dataset_id is not None:
        explicit.add(dataset_id)

    roles = {role for role in _COUNT_ROLES if elements == "all" or role in elements}
    images = {role for role in _RASTERS if elements == "all" or role in elements}
    missing = roles.difference(supplied)
    with reading(_LAYOUT, root.path):
        serial, paths, rasters = _chip_sources(
            root, explicit, missing, images, calibrate=bool(images) and not roles and not analyses
        )

    targets: dict[CountRole, ArtifactFile] = {}
    for role in _COUNT_ROLES:
        with reading(SourceIdentity("stereoseq", role)):
            if role in supplied:
                targets[role] = root.caller_file(supplied[role].path)
            elif role in missing and (elements != "all" or role in paths):
                targets[role] = root.unique_file(paths.get(role, []))

    selected = _images(root, rasters, set() if elements == "all" else images)
    if not (targets or selected or analyses):
        with reading(_LAYOUT, root.path):
            message = "Expected a supported chip product or an explicit source. Found no available elements."
            raise ReaderFormatError(message)

    image_files = tuple(image.file for image in selected)
    if not targets and not analyses and serial is not None:
        with reading(SourceIdentity("stereoseq", "image calibration")):
            companions = {role: root.unique_file(paths[role]) for role in _COUNT_ROLES if role in paths}
        _distinct((*companions.values(), *image_files))
        pitch = _companion_pitch(companions, serial)
        return StereoseqLayout(root, serial, None, (), (), selected, pitch, None, tuple(companions))

    _distinct((*targets.values(), *(a.file for a in analyses), *image_files))
    square = None
    if "bins" in targets:
        square = inspect_square(
            targets["bins"], bins, dataset_id=serial, qualified="bins" in supplied and supplied["bins"].qualified
        )
    cells = tuple(
        inspect_cells(targets[role], role, dataset_id=serial, borders=borders)
        for role in _CELL_ROLES
        if role in targets
    )

    pitch, version = reconcile_counts(cells if square is None else (square, *cells))
    return StereoseqLayout(root, serial, square, cells, analyses, selected, pitch, version, ())
