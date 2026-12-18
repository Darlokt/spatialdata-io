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
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.names import sanitize_element_name
from spatialdata_io.readers._utils.paths.artifacts import DatasetRoot
from spatialdata_io.readers._utils.paths.discovery import list_directory
from spatialdata_io.readers.stereoseq._metadata import image_pitch, inspect_cells, inspect_square, reconcile_counts

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, PathPolicy
    from spatialdata_io.readers.stereoseq._metadata import CellSource, SquareSource

Element = Literal[
    "bins",
    "cells",
    "adjusted_cells",
    "analyses",
    "registered_images",
    "cell_masks",
    "tissue_masks",
    "distance_masks",
    "expression_image",
    "expression_tissue_mask",
]
type Family = Literal["compact_numbered", "numbered", "outs", "flat"]
type CountRole = Literal["bins", "cells", "adjusted_cells"]
type Population = int | Literal["cells", "adjusted_cells"]

_LAYOUT = SourceIdentity("stereoseq", "dataset layout")
_COUNT_ROLES: tuple[CountRole, ...] = ("bins", "cells", "adjusted_cells")
_UNNAMED = {"expression_image", "expression_tissue_mask"}
_SQUARE_DIRS: dict[Family, tuple[str, ...]] = {
    "compact_numbered": ("02.count", "04.tissuecut"),
    "numbered": ("03.count", "05.tissuecut"),
    "outs": ("feature_expression",),
    "flat": (),
}
_CELL_DIRS: dict[Family, tuple[str, ...]] = {
    "compact_numbered": ("041.cellcut",),
    "numbered": ("051.cellcut",),
    "outs": ("feature_expression",),
    "flat": (),
}
_IMAGE_DIRS: dict[Family, tuple[str, ...]] = {
    "compact_numbered": ("03.register", "04.tissuecut"),
    "numbered": ("04.register", "05.tissuecut"),
    "outs": ("image",),
    "flat": (),
}
_SUFFIXES: tuple[tuple[str, CountRole], ...] = (
    (".adjusted.cellbin.gef", "adjusted_cells"),
    (".cellbin.gef", "cells"),
    (".tissue.gef", "bins"),
    (".raw.gef", "bins"),
    (".gef", "bins"),
)
_IMAGE_SUFFIXES: tuple[tuple[str, Element, str], ...] = (
    ("_regist.tif", "registered_images", "registered_image"),
    ("_tissue_cut.tif", "tissue_masks", "tissue_mask"),
    ("_mask.tif", "cell_masks", "cell_mask"),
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
    role: Element
    key: str


@dataclass(frozen=True, slots=True)
class AnalysisSource:
    """Hold filename evidence; historical names may omit bin or clustering resolution.

    ``resolution`` is the filename's clustering resolution as an element-name
    fragment: ``.`` becomes ``_``, ``+`` is dropped and ``E`` is lowercased
    (``0.50`` gives ``0_50``, ``1E+3`` gives ``1e3``).
    """

    file: ArtifactFile
    population: Population | None
    resolution: str | None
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


def _analysis_source(root: DatasetRoot, logical: Path) -> AnalysisSource:
    """Parse exact documented filename forms, retaining unknown historical facts."""
    name = logical.name
    if re.search(r"\.protein\.(?:bin\d+_|cellbin_|(?:adjusted\.)?(?:cell|spatial)\.cluster\.)", name):
        message = "Expected a transcriptomic H5AD. Found protein analysis."
        failure = ReaderFormatError(message)
        add_source_note(failure, _LAYOUT, logical)
        raise failure
    with reading(SourceIdentity("stereoseq", "analysis")):
        file = root.caller_file(logical)

    match = _BIN_ANALYSIS.fullmatch(name)
    if match:
        return AnalysisSource(file, int(match["bin"]), _resolution_name(match["resolution"]), match["sample"])

    match = _CELL_ANALYSIS.fullmatch(name)
    if match:
        population: Literal["cells", "adjusted_cells"] = "adjusted_cells" if match["adjusted"] else "cells"
        return AnalysisSource(file, population, _resolution_name(match["resolution"]), match["sample"])

    historical: tuple[tuple[str, Literal["cells", "adjusted_cells"] | None], ...] = (
        (".adjusted.cell.cluster.h5ad", "adjusted_cells"),
        (".cell.cluster.h5ad", "cells"),
        (".spatial.cluster.h5ad", None),
    )
    for suffix, historical_population in historical:
        if name.endswith(suffix) and name != suffix:
            return AnalysisSource(file, historical_population, None, name.removesuffix(suffix))

    message = f"Expected a documented square/cell clustering H5AD filename. Found analysis filename {name!r}."
    failure = ReaderFormatError(message)
    add_source_note(failure, _LAYOUT, file)
    raise failure


def _resolution_name(value: str) -> str:
    """Turn the regex-validated filename resolution into an element-name fragment."""
    return value.replace(".", "_").replace("+", "").lower()


def _count_name(path: Path, *, dataset_id: str | None = None, explicit: bool = False) -> CountName | None:
    """Keep dotted serials intact unless a qualified export is explicitly requested."""
    for suffix, role in _SUFFIXES:
        if not path.name.endswith(suffix):
            continue
        serial = path.name.removesuffix(suffix)
        if not serial or serial.endswith(".protein"):
            return None
        if explicit and suffix == ".gef" and dataset_id and serial.startswith(dataset_id + "."):
            qualifier = serial[len(dataset_id) + 1 :]
            if not re.fullmatch(r"[^.]+(?:\.raw)?\.label|[^.]+", qualifier):
                message = f"Expected a stain or region[.raw].label qualifier. Found {qualifier}."
                failure = ReaderFormatError(message)
                add_source_note(failure, _LAYOUT, path)
                raise failure
            return CountName(path, dataset_id, role, qualified=True)
        return CountName(path, serial, role)
    return None


def _raster_name(path: Path, family: Family) -> RasterName | None:
    """Split the one stain token at the documented end of a named TIFF."""
    if path.name == "bin1_img.tif":
        return RasterName(path, None, "expression_image", "expression_image")
    if path.name == "bin1_img_tissue_cut.tif":
        return RasterName(path, None, "expression_tissue_mask", "expression_tissue_mask")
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
    return RasterName(path, serial, role, f"{stain}_{key}")


def _directories(family: Family, counts: set[CountRole], images: set[Element]) -> set[str]:
    """Restrict structural discovery to locations serving this selection."""
    names = set(_SQUARE_DIRS[family] if "bins" in counts else ())
    if counts.intersection({"cells", "adjusted_cells"}) or (family == "numbered" and "distance_masks" in images):
        names.update(_CELL_DIRS[family])
    if images:
        names.update(_IMAGE_DIRS[family])
    return names


def _inventory(
    root: DatasetRoot, counts: set[CountRole], images: set[Element]
) -> tuple[list[CountName], list[RasterName]]:
    """List each participating directory once. Do not follow unselected entries.

    Consider the directories required by the selection when identifying
    the layout family. Reject competing layouts before collecting any
    product names. Explicit paths alone can bypass directory discovery.
    """
    if not counts and not images:
        return [], []

    entries = {p.name: p for p in list_directory(root.path)}

    families: tuple[Family, ...] = ("compact_numbered", "numbered", "outs")
    relevant = [f for f in families if entries.keys() & _directories(f, counts, images)]
    if "outs" in entries:
        relevant.append("outs")
    with reading(_LAYOUT, root.path):
        if len(relevant) > 1:
            message = f"Expected one SAW layout family. Found conflicting families {relevant}."
            raise ReaderFormatError(message)
        family: Family = relevant[0] if relevant else "flat"
        if "outs" in entries:
            base = root.directory("outs")
            entries = {p.name: p for p in list_directory(base)}

        files: list[Path] = []
        if family == "flat":
            files.extend(entries.values())
        for name in sorted(entries.keys() & _directories(family, counts, images)):
            directory = root.directory(entries[name])
            # The producer directory name identifies the population even through an alias.
            files.extend(entries[name] / p.name for p in list_directory(directory))
    return _candidates(files, family)


def _candidates(files: list[Path], family: Family) -> tuple[list[CountName], list[RasterName]]:
    """Match count and raster names only in directories used by their layout family."""
    counts = []
    images = []
    for path in files:
        if name := _count_name(path):
            allowed = _SQUARE_DIRS if name.role == "bins" else _CELL_DIRS
            if family == "flat" or path.parent.name in allowed[family]:
                counts.append(name)
        elif (image := _raster_name(path, family)) and (
            family == "flat"
            or path.parent.name in _IMAGE_DIRS[family]
            or (family == "numbered" and path.parent.name == "051.cellcut" and image.role == "distance_masks")
        ):
            images.append(image)
    return counts, images


def _images(
    root: DatasetRoot, names: list[RasterName], roles: set[Element], serial: str | None
) -> tuple[ImageSource, ...]:
    """Choose one deterministic key per stain, role and expansion distance."""
    selected: dict[str, ImageSource] = {}
    found: set[Element] = set()
    for name in names:
        if name.role not in roles or (name.serial is not None and name.serial != serial):
            continue
        if name.role == "distance_masks" and name.key.startswith("distance_mask_"):
            message = "Expected a stain and positive distance. Found distance mask without stain."
            failure = ReaderFormatError(message)
            add_source_note(failure, _LAYOUT, name.path)
            raise failure
        key = sanitize_element_name(name.key, source="stereoseq: the image name from its file name", parameter=None)
        if key.lower() in selected:
            message = f"Expected one image per stain/role/distance. Found duplicate image {key!r}."
            failure = ReaderFormatError(message)
            add_source_note(failure, _LAYOUT, name.path)
            raise failure
        with reading(SourceIdentity("stereoseq", name.role)):
            file = root.file(name.path)
        selected[key.lower()] = ImageSource(
            file, key, "image" if name.role in ("registered_images", "expression_image") else "labels"
        )
        found.add(name.role)
    if missing := roles - found:
        message = f"Expected every selected raster product. Found missing image products {sorted(missing)}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _LAYOUT, root.path)
        raise failure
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
        name = _count_name(path, dataset_id=dataset_id, explicit=True)
        if name is None or name.role != role:
            message = f"Expected a transcriptomic {role} GEF with matching population suffix. Found {path.name}."
            failure = ReaderFormatError(message)
            add_source_note(failure, _LAYOUT, path)
            raise failure
        result[role] = name
    return result


def _companion_pitch(root: DatasetRoot, names: list[CountName], serial: str) -> int | None:
    """Check the pitch of matching non-raw GEFs in producer directories using metadata alone."""
    pitch = None
    context = SourceIdentity("stereoseq", "image calibration")
    for role in _COUNT_ROLES:
        paths = [
            n.path for n in names if n.role == role and n.serial == serial and not n.path.name.endswith(".raw.gef")
        ]
        if not paths:
            continue
        with reading(context):
            file = root.unique_file(paths)
        value = image_pitch(file, dataset_id=serial, cell=role != "bins")
        if pitch is not None and value != pitch:
            message = f"Expected common grid pitch {pitch} nm. Found conflicting pitch {value} nm."
            failure = ReaderFormatError(message)
            add_source_note(failure, _LAYOUT, file)
            raise failure
        pitch = value
    return pitch


def discover_layout(  # noqa: PLR0913 - Validated product dependencies.
    path: str | Path,
    *,
    elements: frozenset[Element],
    discover_all: bool = False,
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
    roles = {r for r in _COUNT_ROLES if r in elements}
    images = set(elements).difference((*_COUNT_ROLES, "analyses"))
    analyses = tuple(_analysis_source(root, p) for p in analysis_files)
    supplied = _overrides(overrides, dataset_id)
    missing = roles.difference(supplied)

    calibrate = bool(images) and not roles and not analyses
    unnamed = bool(images & _UNNAMED)
    counts, rasters = _inventory(root, set(_COUNT_ROLES) if calibrate or unnamed else missing, images)

    # Flat and raw GEFs may identify the chip but need an override to supply counts.
    candidates = [c for c in counts if c.path.parent != root.path and not c.path.name.endswith(".raw.gef")]
    if discover_all:
        images.intersection_update(r.role for r in rasters)
        missing.intersection_update(c.role for c in candidates)

    explicit = {a.sample_id for a in analyses} | {c.serial for c in supplied.values()}
    if dataset_id is not None:
        explicit.add(dataset_id)
    serial = _owner(root, explicit, counts=counts, missing=missing, rasters=rasters, images=images)

    if discover_all:
        roles = set(supplied) | {c.role for c in candidates if c.serial == serial}
        images.intersection_update(r.role for r in rasters if r.serial is None or r.serial == serial)
        if not (roles or images or analyses):
            message = "Expected a supported chip product or an explicit source. Found no available elements."
            failure = ReaderFormatError(message)
            add_source_note(failure, _LAYOUT, root.path)
            raise failure
        calibrate = bool(images) and not roles and not analyses

    targets = _count_files(root, roles, supplied, counts, serial)
    selected = _images(root, rasters, images, serial)
    _distinct((*targets.values(), *(a.file for a in analyses), *(r.file for r in selected)))

    square = None
    if "bins" in targets:
        square = inspect_square(
            targets["bins"], bins, dataset_id=serial, qualified="bins" in supplied and supplied["bins"].qualified
        )
    cells = tuple(
        inspect_cells(targets[role], role, dataset_id=serial, borders=borders)
        for role in _COUNT_ROLES
        if role != "bins" and role in targets
    )

    pitch, version = reconcile_counts(cells if square is None else (square, *cells))
    if calibrate and serial is not None:
        pitch = _companion_pitch(root, [c for c in counts if c.path.parent != root.path], serial)

    return StereoseqLayout(root, serial, square, cells, analyses, selected, pitch, version)


def _owner(  # noqa: PLR0913 - Explicit and discovered chip evidence.
    root: DatasetRoot,
    ids: set[str],
    *,
    counts: list[CountName],
    missing: set[CountRole],
    rasters: list[RasterName],
    images: set[Element],
) -> str | None:
    """Require independent local chip evidence before assigning an unnamed raster to a chip.

    Prefer an explicit serial or one inferred from the requested GEFs.
    Named rasters can supply a missing serial. An unnamed raster cannot
    resolve a choice between multiple local chips, even with an explicit
    serial. It may remain anonymous in a raster-only export.
    """
    with reading(_LAYOUT, root.path):
        if len(ids) > 1:
            message = f"Expected one chip for all selected inputs. Found serial disagreement {sorted(ids)}."
            raise ReaderFormatError(message)
        if not ids:
            ids = {c.serial for c in counts if c.role in missing and not c.path.name.endswith(".raw.gef")}
        if not ids:
            ids = {r.serial for r in rasters if r.role in images and r.serial is not None}

        if images & _UNNAMED:
            local = {c.serial for c in counts} | {r.serial for r in rasters if r.serial is not None}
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


def _count_files(
    root: DatasetRoot,
    roles: set[CountRole],
    supplied: dict[CountRole, CountName],
    counts: list[CountName],
    serial: str | None,
) -> dict[CountRole, ArtifactFile]:
    """Resolve explicit sources first and exclude flat and raw GEFs from automatic selection."""
    targets = {}
    for role in _COUNT_ROLES:
        if role not in roles:
            continue
        context = SourceIdentity("stereoseq", role)
        if role in supplied:
            with reading(context):
                targets[role] = root.caller_file(supplied[role].path)
        else:
            paths = [
                c.path
                for c in counts
                if c.role == role
                and c.serial == serial
                and c.path.parent != root.path
                and not c.path.name.endswith(".raw.gef")
            ]
            with reading(context):
                targets[role] = root.unique_file(paths)
    return targets
