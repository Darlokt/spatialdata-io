"""Discover one Stereo-seq dataset: layout family, sample and the selected products.

SAW (Stereo-seq Analysis Workflow) writes one of three directory families. The
family is recognized from the immediate directory names; it is not a SAW
release, and discovery detects no version. The recorded format version is the
GEF schema version ``gef-<n>`` that the square and cell readers take from the
GEF root attributes (see ``_schemas``). Only the selected products are
resolved; ``<sample>`` is the chip serial (``SN``) and ``<stain>`` the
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

Discovery lists the directories needed for selected products or image
calibration once, selects the sample (inferred when unique), resolves the
default square source (the unique tissue or full GEF) and the cell GEFs,
and maps image file names to element names
(``<stain>_<role>``); stains that are not valid element names are sanitized
with a warning. Caller overrides and analysis paths may lie anywhere; discovered
artifacts must stay inside the dataset under ``path_policy``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.names import sanitize_element_name
from spatialdata_io.readers._utils.paths import (
    list_directory,
    normalize_dataset_root,
    require_caller_file,
    require_metadata_directory,
    require_metadata_file,
    require_unique_path,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from spatialdata_io.readers._utils.paths import (
        ArtifactDirectory,
        ArtifactFile,
        DatasetRoot,
        PathPolicy,
    )

type Family = Literal["compact_numbered", "numbered", "outs", "flat"]
type ImageRole = Literal["registered", "mask", "tissue_cut", "distance_mask", "expression"]
type CountPopulation = Literal["square", "unadjusted", "adjusted"]

_DIRECTORIES: dict[Family, tuple[str, ...]] = {
    "compact_numbered": (
        "02.count",
        "03.register",
        "04.tissuecut",
        "041.cellcut",
        "05.spatialcluster",
        "051.cellcluster",
    ),
    "numbered": ("03.count", "04.register", "05.tissuecut", "051.cellcut", "06.spatialcluster", "061.cellcluster"),
    "outs": ("feature_expression", "analysis", "image"),
    "flat": (),
}
_SQUARE_DIRECTORIES: dict[Family, tuple[str, ...]] = {
    "compact_numbered": ("02.count", "04.tissuecut"),
    "numbered": ("03.count", "05.tissuecut"),
    "outs": ("feature_expression",),
    "flat": (),
}
_CELL_DIRECTORIES: dict[Family, tuple[str, ...]] = {
    "compact_numbered": ("041.cellcut",),
    "numbered": ("051.cellcut",),
    "outs": ("feature_expression",),
    "flat": (),
}
_COUNT_ARTIFACTS: dict[CountPopulation, str] = {
    "square": "square_counts_file",
    "unadjusted": "cell_counts_file",
    "adjusted": "adjusted_cell_counts_file",
}
# Specific suffixes must precede the plain .gef form. Raw GEFs require an override.
_COUNT_SUFFIXES: dict[str, CountPopulation | None] = {
    ".adjusted.cellbin.gef": "adjusted",
    ".cellbin.gef": "unadjusted",
    ".tissue.gef": "square",
    ".raw.gef": None,
    ".gef": "square",
}
_DECIMAL = r"[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
_BIN_ANALYSIS = re.compile(
    rf"(?P<sample>.+)\.bin(?P<bin>[1-9][0-9]*)_(?P<resolution>{_DECIMAL})(?:\.spatial\.cluster)?\.h5ad"
)
_CELL_ANALYSIS = re.compile(rf"(?P<sample>.+)\.cellbin_(?P<resolution>{_DECIMAL})(?P<adjusted>\.adjusted)?\.h5ad")
_IMAGE_SUFFIXES: tuple[tuple[str, ImageRole], ...] = (
    ("_regist.tif", "registered"),
    ("_tissue_cut.tif", "tissue_cut"),
    ("_mask.tif", "mask"),
)
_DISTANCE_MASK = re.compile(r"(?P<stem>.+)_mask_edm_dis_(?P<distance>[1-9][0-9]*)\.tif")


@dataclass(frozen=True, slots=True)
class SquareSource:
    """Select stored bins from one validated square GEF."""

    file: ArtifactFile
    bins: tuple[int, ...] | Literal["all"]


@dataclass(frozen=True, slots=True)
class CellSource:
    """Select one independently owned native cell population."""

    file: ArtifactFile
    kind: Literal["unadjusted", "adjusted"]


@dataclass(frozen=True, slots=True)
class AnalysisSource:
    """Hold filename evidence; historical names may omit bin or clustering resolution.

    ``resolution`` is the filename's clustering resolution as an element-name
    fragment: ``.`` becomes ``_``, ``+`` is dropped and ``E`` is lowercased
    (``0.50`` gives ``0_50``, ``1E+3`` gives ``1e3``).
    """

    file: ArtifactFile
    population: Literal["cells", "adjusted_cells"] | int | None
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
    """Carry the selected validated artifacts and independent product choices."""

    root: DatasetRoot
    sample_id: str | None
    square: SquareSource | None
    cells: tuple[CellSource, ...]
    analyses: tuple[AnalysisSource, ...]
    images: tuple[ImageSource, ...]
    calibration: tuple[SquareSource | CellSource, ...]


def _error(path: Path, found: str, expected: str) -> ReaderFormatError:
    """Describe a layout violation at the responsible path."""
    return ReaderFormatError(
        context=ReaderErrorContext("stereoseq", "dataset layout"), path=path, found=found, expected=expected
    )


def _inventory(
    root: DatasetRoot, *, square: bool, cells: bool, image_roles: tuple[ImageRole, ...]
) -> tuple[Family, tuple[Path, ...], tuple[Path, ...]]:
    """Detect the family by name, then list only the required count and raster directories."""
    context = ReaderErrorContext("stereoseq", "dataset layout")
    entries: dict[str, Path] = {entry.name: entry for entry in list_directory(root.path, context=context)}
    families = [family for family, names in _DIRECTORIES.items() if entries.keys() & set(names)]

    if "outs" in entries:
        families.append("outs")
    if len(families) > 1:
        raise _error(root.path, f"conflicting families {families}", "one SAW layout family")

    family: Family = families[0] if families else "flat"
    if family == "flat":
        return family, (), tuple(sorted(entries.values())) if image_roles else ()

    count_dirs = set(_SQUARE_DIRECTORIES[family] if square else ())
    if cells:
        count_dirs.update(_CELL_DIRECTORIES[family])
    image_dirs = {name for role in image_roles for name in _image_directories(family, role)}
    directories = count_dirs | image_dirs
    if not directories:
        return family, (), ()

    base: ArtifactDirectory = root.path
    if "outs" in entries:
        base = require_metadata_directory(root, "outs", context=ReaderErrorContext("stereoseq", "outs"))
        entries = {entry.name: entry for entry in list_directory(base, context=context)}

    count_files: list[Path] = []
    image_files: list[Path] = []
    for name in sorted(entries.keys() & directories):
        directory_context = ReaderErrorContext("stereoseq", name)
        directory = require_metadata_directory(root, base / name, context=directory_context)
        # Keep the vendor directory name when an in-root symlink resolves elsewhere.
        files = [base / name / file.name for file in list_directory(directory, context=directory_context)]
        if name in count_dirs:
            count_files.extend(files)
        if name in image_dirs:
            image_files.extend(files)

    return family, tuple(count_files), tuple(image_files)


def _analysis_source(file: ArtifactFile) -> AnalysisSource:
    """Parse exact documented filename forms, retaining unknown historical facts."""
    name = file.name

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

    raise _error(file, f"analysis filename {name!r}", "a documented square/cell clustering H5AD filename")


def _analysis_sources(root: DatasetRoot, files: tuple[str | Path, ...]) -> tuple[AnalysisSource, ...]:
    """Resolve explicit analysis files and reject repeated products or paths."""
    context = ReaderErrorContext("stereoseq", "dataset layout")
    sources = tuple(_analysis_source(require_caller_file(root, file, context=context)) for file in files)

    # Historical square-cluster names defer the population identity to H5AD metadata.
    identities: set[tuple[str, str | int, str | None]] = set()
    for source in sources:
        if source.population is not None:
            key = (source.sample_id, source.population, source.resolution)
            if key in identities:
                raise _error(
                    source.file, "duplicate analysis identity", "distinct population/clustering-resolution products"
                )
            identities.add(key)

    if len({source.file for source in sources}) != len(sources):
        raise _error(root.path, "duplicate analysis artifact", "distinct selected analysis files")
    return sources


def _resolution_name(value: str) -> str:
    """Turn the regex-validated filename resolution into an element-name fragment."""
    return value.replace(".", "_").replace("+", "").lower()


def _count_identity(path: Path, *, sample_id: str | None = None) -> tuple[str, CountPopulation | None] | None:
    """Decode the sample and count population from a GEF filename."""
    for suffix, population in _COUNT_SUFFIXES.items():
        if not path.name.endswith(suffix):
            continue
        identity = path.name.removesuffix(suffix)
        # A caller-selected square source can be <SN>.<stain>.gef or
        # <SN>.<label>[.raw].label.gef. Only an explicit sample selector
        # disambiguates those qualifiers from dots within the sample itself.
        if suffix == ".gef" and sample_id is not None and identity.startswith(f"{sample_id}."):
            qualifiers = identity.removeprefix(f"{sample_id}.").split(".")
            if all(qualifiers):
                return sample_id, population
        return identity, population
    return None


def _count_candidates(
    files: tuple[Path, ...], family: Family, populations: set[CountPopulation]
) -> dict[CountPopulation, dict[str, list[Path]]]:
    """Index permitted GEF candidates by their requested population and exact sample."""
    candidates: dict[CountPopulation, dict[str, list[Path]]] = {population: {} for population in _COUNT_ARTIFACTS}
    for file in files:
        identity = _count_identity(file)
        if identity is None:
            continue
        sample, population = identity
        if population is not None and population in populations:
            directories = _SQUARE_DIRECTORIES[family] if population == "square" else _CELL_DIRECTORIES[family]
            if file.parent.name in directories:
                candidates[population].setdefault(sample, []).append(file)
    return candidates


def _image_parts(path: Path) -> tuple[str, ImageRole, int] | None:
    """Separate full image suffixes before interpreting sample/stain ordering."""
    if path.name == "bin1_img.tif":
        return "", "expression", 0
    if path.name == "bin1_img_tissue_cut.tif":
        return "", "tissue_cut", 0

    match = _DISTANCE_MASK.fullmatch(path.name)
    if match:
        return match["stem"], "distance_mask", int(match["distance"])

    for suffix, role in _IMAGE_SUFFIXES:
        if path.name.endswith(suffix):
            return path.name.removesuffix(suffix), role, 0
    return None


def _image_identity(stem: str, family: Family, sample: str | None) -> tuple[str, str]:
    """Split sample and stain using the family-specific documented name order."""
    if sample is not None:
        if stem == sample:
            return sample, ""

        # Numbered SAW outputs put the stain before the sample; compact and
        # outs exports put it after. The explicit sample preserves dotted IDs.
        if family == "numbered" and stem.endswith(f"_{sample}"):
            return sample, stem.removesuffix(f"_{sample}")
        if family != "numbered" and stem.startswith(f"{sample}_"):
            return sample, stem.removeprefix(f"{sample}_")
    if family == "compact_numbered" or "_" not in stem:
        return stem, ""
    if family == "numbered":
        # Without a selector, use the documented family split point.
        stain, inferred = stem.split("_", 1)
    else:
        inferred, stain = stem.rsplit("_", 1)
    return inferred, stain


def _select_sample(
    root: DatasetRoot,
    family: Family,
    count_and_analysis_samples: set[str],
    image_files: tuple[Path, ...],
    image_roles: tuple[ImageRole, ...],
) -> str | None:
    """Infer a unique sample from selected counts or analyses, then from images when needed."""
    if count_and_analysis_samples:
        return _unique_sample(root, count_and_analysis_samples)

    samples: set[str] = set()
    for path in image_files:
        parts = _image_parts(path)
        if (
            parts is not None
            and parts[0]
            and parts[1] in image_roles
            and (family == "flat" or path.parent.name in _image_directories(family, parts[1]))
        ):
            samples.add(_image_identity(parts[0], family, None)[0])
    return _unique_sample(root, samples)


def _unique_sample(root: DatasetRoot, samples: set[str]) -> str | None:
    """Return the sole inferred sample or require a selector when several are present."""
    if len(samples) > 1:
        raise _error(root.path, f"samples {sorted(samples)}", "sample_id when more than one sample is present")
    return next(iter(samples), None)


def _count_file(
    root: DatasetRoot,
    candidates: Sequence[Path],
    *,
    override: ArtifactFile | None,
    population: CountPopulation,
    family: Family,
) -> ArtifactFile:
    """Use the explicit count override or resolve one matching artifact from a producer directory."""
    artifact = _COUNT_ARTIFACTS[population]
    context = ReaderErrorContext("stereoseq", artifact)

    if override is not None:
        return override
    if family == "flat":
        raise _error(root.path, f"flat {artifact} without explicit path", f"an explicit {artifact} source override")

    selected = require_unique_path(candidates, context=context, search_path=root.path)
    return require_metadata_file(root, selected, context=context)


def _calibration_sources(
    root: DatasetRoot, candidates: dict[CountPopulation, dict[str, list[Path]]], sample: str | None
) -> tuple[str | None, tuple[SquareSource | CellSource, ...]]:
    """Resolve optional exact-sample GEF companions from the existing inventory."""
    if sample is None:
        # Unnamed expression rasters can use a unique companion sample.
        sample = _unique_sample(root, {name for by_sample in candidates.values() for name in by_sample})
    if sample is None:
        return None, ()

    sources: list[SquareSource | CellSource] = []
    context = ReaderErrorContext("stereoseq", "image calibration companion")
    for kind, by_sample in candidates.items():
        if paths := by_sample.get(sample):
            file = require_metadata_file(
                root, require_unique_path(paths, context=context, search_path=root.path), context=context
            )
            sources.append(SquareSource(file, "all") if kind == "square" else CellSource(file, kind))
    return sample, tuple(sources)


def _image_directories(family: Literal["compact_numbered", "numbered", "outs"], role: ImageRole) -> tuple[str, ...]:
    """Resolve role-specific locations in the documented producer trees."""
    if family == "compact_numbered":
        return ("03.register", "04.tissuecut")
    if family == "outs":
        return ("image",)

    directories = ("04.register", "05.tissuecut")
    if role == "distance_mask":
        # SAW 7 cellCorrect writes expanded masks beside cell GEFs:
        # A8 manual, PDF p.42; A9 manual, PDF p.45.
        # https://github.com/STOmics/SAW/blob/0808e44619f84b67d44c063b2fd24762f6633051/Documents/UserManual/Stereo-seq_Analysis_Workflow_User_Manual_A8.pdf
        return (*directories, "051.cellcut")
    return directories


def _images(
    root: DatasetRoot, family: Family, files: tuple[Path, ...], sample: str | None, roles: tuple[ImageRole, ...]
) -> tuple[ImageSource, ...]:
    """Resolve requested image roles for the selected sample and assign unique element names."""
    selected: dict[str, ImageSource] = {}
    found_roles: set[ImageRole] = set()

    for path in files:
        parts = _image_parts(path)
        if parts is None or parts[1] not in roles:
            continue
        stem, role, distance = parts

        if family != "flat" and path.parent.name not in _image_directories(family, role):
            continue

        inferred, stain = _image_identity(stem, family, sample)
        if stem and inferred != sample:
            continue
        file = require_metadata_file(root, path, context=ReaderErrorContext("stereoseq", role))

        if role == "distance_mask":
            if not stain:
                raise _error(path, "distance mask without stain", "a documented stain/sample distance-mask name")
            name = f"{stain}_distance_mask_{distance}"
        elif stain and role != "expression":
            name = f"{stain}_{role}"
        else:
            name = "expression_tissue_cut" if file.name == "bin1_img_tissue_cut.tif" else role

        # The stain comes from the file name, so it may not be a valid element name.
        name = sanitize_element_name(name, source="stereoseq: the image name from its file name", parameter=None)
        # SpatialData compares element names case-insensitively.
        if name.lower() in selected:
            raise _error(path, f"duplicate image {name!r}", "one image per stain/role/distance")
        selected[name.lower()] = ImageSource(file, name, "image" if role in ("registered", "expression") else "labels")
        found_roles.add(role)

    if missing := set(roles) - found_roles:
        raise _error(root.path, f"missing image roles {sorted(missing)}", "every selected image role")

    return tuple(sorted(selected.values(), key=lambda source: source.name))


def discover_layout(  # noqa: PLR0913, RUF100 - mirrors the public product selections.
    path: str | Path,
    *,
    sample_id: str | None,
    bins: tuple[int, ...] | Literal["all"],
    cell_bins: Literal["none", "unadjusted", "adjusted", "both"],
    square_counts_file: str | Path | None,
    cell_counts_file: str | Path | None,
    adjusted_cell_counts_file: str | Path | None,
    analysis_files: tuple[str | Path, ...],
    image_roles: tuple[ImageRole, ...],
    path_policy: PathPolicy = "strict",
) -> StereoseqLayout:
    """Resolve selected products once, allowing caller overrides outside the root."""
    context = ReaderErrorContext("stereoseq", "dataset layout")
    root = normalize_dataset_root(path, context=context, path_policy=path_policy)

    selected_counts: dict[CountPopulation, str | Path | None] = {}
    if bins:
        selected_counts["square"] = square_counts_file
    if cell_bins in ("unadjusted", "both"):
        selected_counts["unadjusted"] = cell_counts_file
    if cell_bins in ("adjusted", "both"):
        selected_counts["adjusted"] = adjusted_cell_counts_file

    calibrate_images = bool(image_roles) and not (selected_counts or analysis_files)
    discovered_counts = {population for population, override in selected_counts.items() if override is None}
    count_populations = set(_COUNT_ARTIFACTS) if calibrate_images else discovered_counts
    family, count_files, image_files = _inventory(
        root,
        square="square" in count_populations,
        cells=bool(count_populations & {"unadjusted", "adjusted"}),
        image_roles=image_roles,
    )
    candidates = _count_candidates(count_files, family, count_populations)
    analyses = _analysis_sources(root, analysis_files)
    overrides = {
        population: require_caller_file(root, file, context=context)
        for population, file in selected_counts.items()
        if file is not None
    }

    override_samples = {
        identity[0]
        for population, file in overrides.items()
        if (identity := _count_identity(file, sample_id=sample_id if population == "square" else None)) is not None
    }
    if sample_id is not None and override_samples - {sample_id}:
        raise _error(
            root.path, "count override/sample disagreement", "selected count artifacts from the selected sample"
        )

    sample = sample_id
    if sample is None:
        samples = override_samples | {name for population in discovered_counts for name in candidates[population]}
        samples.update(source.sample_id for source in analyses)
        sample = _select_sample(root, family, samples, image_files, image_roles)

    if any(source.sample_id != sample for source in analyses):
        raise _error(root.path, "analysis/sample disagreement", "selected analyses from the selected sample")

    # Resolve only requested count populations; missing unselected products are
    # irrelevant to this invocation.
    square: SquareSource | None = None
    cells: list[CellSource] = []
    for population in selected_counts:
        file = _count_file(
            root,
            candidates[population].get(sample, ()) if sample is not None else (),
            override=overrides.get(population),
            population=population,
            family=family,
        )
        if population == "square":
            square = SquareSource(file, bins)
        else:
            cells.append(CellSource(file, population))

    images = _images(root, family, image_files, sample, image_roles)
    calibration: tuple[SquareSource | CellSource, ...] = ()
    if calibrate_images:
        sample, calibration = _calibration_sources(root, candidates, sample)
    return StereoseqLayout(root, sample, square, tuple(cells), analyses, images, calibration)
