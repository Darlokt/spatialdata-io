"""Resolve the selected Space Ranger HD products and their calibration sources.

Space Ranger 3.0 and 3.1 write binned outputs::

    outs/
    ├── hd_feature_slice.h5                    # or feature_slice.h5
    ├── binned_outputs/
    │   ├── square_002um/                      # native grid for calibrated reads
    │   │   ├── filtered_feature_bc_matrix.h5
    │   │   ├── raw_feature_bc_matrix.h5
    │   │   ├── raw_probe_bc_matrix.h5         # probe-based assays, 2 µm only
    │   │   └── spatial/
    │   │       ├── tissue_positions.parquet
    │   │       ├── scalefactors_json.json
    │   │       ├── tissue_hires_image.png     # optional
    │   │       ├── tissue_lowres_image.png    # optional
    │   │       └── cytassist_image.tiff       # optional
    │   ├── square_008um/                      # same structure
    │   └── square_016um/                      # same; any stored even size such as square_006um
    └── spatial/                               # optional root copies of the three images

Space Ranger 4.0 and 4.1 add segmentation::

    outs/
    ├── feature_slice.h5
    ├── barcode_mappings.parquet               # or segmented_outputs/barcode_mappings.parquet
    ├── binned_outputs/                        # as above
    └── segmented_outputs/
        ├── filtered_feature_cell_matrix.h5
        ├── raw_feature_cell_matrix.h5
        ├── cell_segmentations.geojson
        └── nucleus_segmentations.geojson

Bins may also be flat or under <prefix>_binned_outputs/binned_outputs.
A matching <prefix>_spatial/spatial may supply root images.
Each selected preview prefers the root spatial directory and falls back
to the native grid. A microscope original is supplied explicitly. Root
feature slices and barcode mappings may have a sample prefix. Images and segmentation
require the native grid and scales. A count-free read or CytAssist
registration also requires the feature slice. Only consumed HDF5 sources
establish the library identity.

References
----------
- `10x Genomics, Space Ranger spatial outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
- `10x Genomics, Space Ranger feature-barcode matrices
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/space-ranger-feature-barcode-matrices>`_
- `10x Genomics, Space Ranger segmented outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/segmented-outputs>`_
"""

from __future__ import annotations

import errno
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import DatasetRoot
from spatialdata_io.readers._utils.paths.discovery import list_directory, optional_unique_path, require_unique_path
from spatialdata_io.readers.visium_hd._metadata import reconcile_identities

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactDirectory, ArtifactFile, PathPolicy
    from spatialdata_io.readers.visium_hd._metadata import Identity

_BIN_DIRECTORY = re.compile(r"square_(\d{3,})um")
_BASE_BIN_SIZE = 2


Element = Literal[
    "bins",
    "cell_table",
    "nucleus_boundaries",
    "nucleus_table",
    "fullres_image",
    "hires_image",
    "lowres_image",
    "cytassist_image",
]
BinGeometry = Literal["auto", "labels", "squares", "source_points"]
BinCounts = Literal["filtered", "raw", "raw_probe"]


@dataclass(frozen=True, slots=True)
class Selection:
    """Normalized output choices. Omitted elements enable optional discovery."""

    elements: frozenset[Element] | None = None
    bin_sizes: tuple[int, ...] | Literal["all"] = "all"
    bin_counts: BinCounts = "filtered"
    cell_counts: Literal["filtered", "raw"] = "filtered"
    fullres_image_file: str | Path | None = None
    bin_geometry: BinGeometry = "auto"
    discover_all: bool = False


@dataclass(frozen=True, slots=True)
class BinMatrix:
    """The selected matrix and the population promised by its filename."""

    path: ArtifactFile
    role: BinCounts


@dataclass(frozen=True, slots=True)
class BinLayout:
    """A bin grid with its own positions and scale declarations."""

    size_um: int
    matrix: BinMatrix
    positions: ArtifactFile
    scale_factors: ArtifactFile


@dataclass(frozen=True, slots=True)
class DepositedBins:
    """Selected grids read independently of a native calibration directory."""

    identity: Identity
    bins: tuple[BinLayout, ...]


@dataclass(frozen=True, slots=True)
class NucleusBoundaries:
    """Unlinked nuclei in source order."""

    path: ArtifactFile


@dataclass(frozen=True, slots=True)
class CountedNuclei:
    """Nuclei and the two inputs needed for aggregation."""

    path: ArtifactFile
    mappings: ArtifactFile
    raw: ArtifactFile


@dataclass(frozen=True, slots=True)
class Cells:
    """A linked cell population, optionally accompanied by nuclei."""

    counts: ArtifactFile
    boundaries: ArtifactFile
    nuclei: NucleusBoundaries | CountedNuclei | None


@dataclass(frozen=True, slots=True)
class NucleusTable:
    """A cell population used exclusively to define the nucleus table."""

    counts: ArtifactFile
    nuclei: CountedNuclei


type Segmentation = Cells | NucleusTable | NucleusBoundaries


@dataclass(frozen=True, slots=True)
class FullresImageSource:
    """A microscope image path and the lowercase suffix of its selected name."""

    path: ArtifactFile
    suffix: str


@dataclass(frozen=True, slots=True)
class ImageLayout:
    """Selected optional rasters."""

    hires: ArtifactFile | None
    lowres: ArtifactFile | None
    cytassist: ArtifactFile | None
    fullres: FullresImageSource | None


@dataclass(frozen=True, slots=True)
class VisiumHDLayout:
    """Validated immutable paths and the reconciled source identity."""

    identity: Identity
    feature_slice: ArtifactFile | None
    base_positions: ArtifactFile
    base_scale_factors: ArtifactFile
    native: BinMatrix | None
    coarse: tuple[BinLayout, ...]
    segmentation: Segmentation | None
    images: ImageLayout | None


def _context(artifact: str) -> ReaderErrorContext:
    """Identify the Visium HD artifact involved in a layout error."""
    return ReaderErrorContext(reader="visium_hd", artifact=artifact)


def _download_prefix(name: str, suffixes: tuple[str, ...]) -> str | None:
    """Match logical names before resolving links, trying longer suffixes first."""
    for suffix in suffixes:
        if name == suffix:
            return ""
        if name.endswith("_" + suffix) and len(name) > len(suffix) + 1:
            return name.removesuffix("_" + suffix)
    return None


_FEATURE_NAMES = ("hd_feature_slice.h5", "feature_slice.h5")
_MAPPING_NAMES = ("barcode_mappings.parquet",)


def _packaged_directories(
    root: DatasetRoot, entries: tuple[Path, ...], stem: str, context: ReaderErrorContext
) -> dict[Path, ArtifactDirectory]:
    """Keep staged names for prefix checks and validated paths for listing."""
    directories = {}
    for entry in entries:
        if entry.name == stem:
            directories[entry] = root.directory(entry, context=context)
        elif _download_prefix(entry.name, (stem,)):
            path = entry / stem
            nested = root.optional_directory(path, context=context)
            if nested is not None:
                directories[path] = nested
    return directories


def _bin_entries(root: DatasetRoot, entries: tuple[Path, ...]) -> tuple[Path, tuple[Path, ...]]:
    """Select one logical bin root without combining deposits."""
    context = _context("bin layout")
    candidates = _packaged_directories(root, entries, "binned_outputs", context)
    if any(_BIN_DIRECTORY.fullmatch(entry.name) for entry in entries):
        candidates[root.path] = root.path
    parent = require_unique_path(candidates, context=context, search_path=root.path)
    return parent, entries if parent == root.path else list_directory(candidates[parent], context=context)


def _image_names(selection: Selection) -> dict[str, str]:
    """Select root and native image filenames with the same discovery rules."""
    names = {"hires_image": "tissue_hires_image.png", "lowres_image": "tissue_lowres_image.png"}
    if selection.elements is not None or selection.discover_all:
        names["cytassist_image"] = "cytassist_image.tiff"
    if selection.elements is not None:
        return {key: name for key, name in names.items() if key in selection.elements}
    return names


def _root_images(root: DatasetRoot, entries: tuple[Path, ...], wanted: dict[str, str]) -> Path | None:
    """Only directories supplying selected images compete for precedence."""
    if not wanted:
        return None
    context = _context("image directory")
    candidates = [
        path
        for path, directory in _packaged_directories(root, entries, "spatial", context).items()
        if any(item.name in wanted.values() for item in list_directory(directory, context=context))
    ]
    return optional_unique_path(candidates, context=context, search_path=root.path)


def _check_downloads(
    root: DatasetRoot, bins: Path, images: Path | None, feature: Path | None, mappings: tuple[Path, ...]
) -> None:
    """Check packaging names independently of identities declared inside HDF5."""
    prefixes = {}
    if root.path not in (bins.parent, bins):
        prefixes[bins.parent] = bins.parent.name.removesuffix("_binned_outputs")
    if feature is not None and (prefix := _download_prefix(feature.name, _FEATURE_NAMES)):
        prefixes[feature] = prefix
    for mapping in mappings:
        if prefix := _download_prefix(mapping.name, _MAPPING_NAMES):
            prefixes[mapping] = prefix
    if images is not None and images.parent != root.path:
        if not prefixes:
            raise ReaderFormatError(
                context=_context("image directory"),
                path=images,
                found="a spatial download without a matching prefix on another selected source",
                expected="matching download prefixes or verified images staged under spatial/",
            )
        prefixes[images.parent] = images.parent.name.removesuffix("_spatial")
    if len(set(prefixes.values())) > 1:
        raise ReaderFormatError(
            context=_context("download prefixes"),
            path=root.path,
            found=", ".join(path.name for path in prefixes),
            expected="one common download prefix",
        )


def _image_file(  # noqa: PLR0913, RUF100 - each image prefers its own root entry.
    root: DatasetRoot,
    spatial: Path | None,
    base_spatial: Path | None,
    name: str,
    *,
    artifact: str,
    required: bool = False,
) -> ArtifactFile | None:
    """Prefer each root image independently, rejecting malformed entries."""
    context = _context(artifact)
    if spatial is not None:
        image = root.optional_file(spatial / name, context=context)
        if image is not None:
            return image
    if base_spatial is None:
        return None

    path = base_spatial / name
    if required:
        return root.file(path, context=context)
    return root.optional_file(path, context=context)


def _bin_directories(
    root: DatasetRoot,
    parent: Path,
    entries: tuple[Path, ...],
    selection: tuple[int, ...] | Literal["all"],
    *,
    include_native: bool,
) -> dict[int, ArtifactDirectory]:
    """Resolve the directly nested selected bins and the native calibration bin."""
    context = _context("bin directories")
    needed = None if selection == "all" else set(selection)
    if needed is not None and include_native:
        needed.add(_BASE_BIN_SIZE)
    candidates: dict[int, Path] = {}
    available: set[int] = set()

    for entry in entries:
        match = _BIN_DIRECTORY.fullmatch(entry.name)
        if match is None:
            continue

        size = int(match[1])
        if size > 0 and not size % 2:
            available.add(size)
        if needed is not None and size not in needed:
            continue
        if size <= 0 or size % 2 or size in candidates:
            raise ReaderFormatError(
                context=context,
                found=entry.name,
                expected="unique positive even bin sizes",
                path=parent,
            )
        candidates[size] = entry

    if selection != "all" and (absent := set(selection).difference(candidates)):
        raise ReaderFormatError(
            context=_context("bin selection"),
            found=f"missing sizes {sorted(absent)}",
            expected=f"available sizes {sorted(available)}",
            path=root.path,
        )
    return {size: root.directory(entry, context=context) for size, entry in candidates.items()}


def _mappings(root: DatasetRoot, segmented: ArtifactDirectory, entries: tuple[Path, ...]) -> ArtifactFile | None:
    """Require one mapping across root and segmented outputs."""
    context = _context("barcode mappings")
    candidate = optional_unique_path(entries, context=context, search_path=root.path)
    loose = root.file(candidate, context=context) if candidate is not None else None
    nested = root.optional_file(segmented / "barcode_mappings.parquet", context=context)
    if loose is not None and nested is not None:
        raise ReaderFormatError(
            context=context,
            found="root and segmented mappings",
            expected="exactly one barcode_mappings.parquet",
            path=root.path,
        )

    return loose or nested


def _counted_nuclei(  # noqa: PLR0913 - Mappings and raw counts can each have two source locations.
    root: DatasetRoot,
    nucleus: ArtifactFile,
    directory: ArtifactDirectory,
    entries: tuple[Path, ...],
    *,
    base: ArtifactDirectory,
    native: BinMatrix | None,
    required: bool,
) -> CountedNuclei | None:
    """Resolve the additional inputs for aggregation, reusing native counts when possible."""
    mapping = _mappings(root, directory, entries)
    if mapping is None:
        if not required:
            return None
        mapping = root.file("barcode_mappings.parquet", context=_context("barcode mappings"))

    if native is not None and native.role == "raw":
        raw = native.path
    else:
        path = base / "raw_feature_bc_matrix.h5"
        context = _context("raw 2 micrometre counts")
        raw = root.file(path, context=context) if required else root.optional_file(path, context=context)
        if raw is None:
            return None

    return CountedNuclei(nucleus, mapping, raw)


def _polygons(
    root: DatasetRoot, directory: ArtifactDirectory, items: frozenset[Element] | None
) -> tuple[ArtifactFile | None, ArtifactFile | None]:
    """Resolve paired or independent polygon sources, requiring explicitly named products."""
    cell_path = directory / "cell_segmentations.geojson"
    nucleus_path = directory / "nucleus_segmentations.geojson"

    cell = nucleus = None
    if items is None:
        cell = root.optional_file(cell_path, context=_context("cell boundaries"))
        nucleus = root.optional_file(nucleus_path, context=_context("nucleus boundaries"))
    else:
        if "cell_table" in items:
            cell = root.file(cell_path, context=_context("cell boundaries"))
        if items.intersection(("nucleus_table", "nucleus_boundaries")):
            nucleus = root.file(nucleus_path, context=_context("nucleus boundaries"))

    return cell, nucleus


def _segmentation(
    root: DatasetRoot,
    selection: Selection,
    base: ArtifactDirectory,
    entries: tuple[Path, ...],
    native: BinMatrix | None,
) -> Segmentation | None:
    """Resolve segmentation without requiring cell polygons for a nucleus table.

    Default discovery pairs cell shapes with counts and includes any
    nucleus shapes. Derived nucleus expression is opt-in. It needs the
    cell population, nucleus polygons, mappings and raw 2 µm counts.
    """
    items = selection.elements
    context = _context("segmented outputs")
    if items is not None and items.isdisjoint({"cell_table", "nucleus_boundaries", "nucleus_table"}):
        return None
    directory = (
        root.optional_directory("segmented_outputs", context=context)
        if items is None
        else root.directory("segmented_outputs", context=context)
    )
    if directory is None:
        return None

    cell, nucleus = _polygons(root, directory, items)
    counts_path = directory / f"{selection.cell_counts}_feature_cell_matrix.h5"

    # Cell boundaries always come with a table. Nucleus boundaries can stand alone.
    boundaries = NucleusBoundaries(nucleus) if nucleus is not None else None
    require_table = items is not None and "nucleus_table" in items
    if cell is not None or require_table:
        counts = root.file(counts_path, context=_context("cell counts"))
    elif selection.discover_all and nucleus is not None:
        counts = root.optional_file(counts_path, context=_context("cell counts"))
        if counts is None:
            return boundaries
    else:
        return boundaries

    derived = None
    if nucleus is not None and (selection.discover_all or require_table):
        derived = _counted_nuclei(root, nucleus, directory, entries, base=base, native=native, required=require_table)

    if cell is not None:
        return Cells(counts, cell, derived or boundaries)
    return NucleusTable(counts, derived) if derived is not None else boundaries


def _images(
    root: DatasetRoot,
    base: ArtifactDirectory | None,
    selection: Selection,
    spatial: Path | None,
    wanted: dict[str, str],
) -> ImageLayout | None:
    """Resolve each image independently, preserving the original image's logical suffix."""
    items = selection.elements
    original = None
    if selection.fullres_image_file is not None:
        path = Path(selection.fullres_image_file)
        original = FullresImageSource(
            root.caller_file(path, context=_context("full-resolution image")), path.suffix.lower()
        )
    base_spatial = base / "spatial" if base is not None else None
    files = {
        key: _image_file(root, spatial, base_spatial, name, artifact=key.replace("_", " "), required=items is not None)
        for key, name in wanted.items()
    }
    hires, lowres, cytassist = files.get("hires_image"), files.get("lowres_image"), files.get("cytassist_image")
    if original is None and hires is None and lowres is None and cytassist is None:
        return None
    return ImageLayout(hires, lowres, cytassist, original)


def _bin_layout(root: DatasetRoot, directory: ArtifactDirectory, size: int, matrix: BinMatrix) -> BinLayout:
    """Bind the selected matrix to its own grid and scale declarations."""
    return BinLayout(
        size,
        matrix,
        root.file(directory / "spatial/tissue_positions.parquet", context=_context("tissue positions")),
        root.file(directory / "spatial/scalefactors_json.json", context=_context("scale factors")),
    )


def _require_bins_only(
    root: DatasetRoot,
    base: ArtifactDirectory | None,
    selection: Selection,
    spatial: Path | None,
    wanted: dict[str, str],
) -> None:
    """Reduced grids cannot register images or segmentation alongside the selected bins."""
    segmented = root.optional_directory("segmented_outputs", context=_context("segmented outputs"))
    has_shapes = segmented is not None and any(
        root.optional_file(segmented / name, context=_context("segmentation")) is not None
        for name in ("cell_segmentations.geojson", "nucleus_segmentations.geojson")
    )
    if has_shapes or _images(root, base, selection, spatial, wanted) is not None:
        raise ReaderFormatError(
            context=_context("calibration"),
            path=root.path,
            found="images or segmentation with a bins-only layout",
            expected="a native 2 µm grid and calibrated geometry, or an explicit bins-only selection",
        )


def _selected_bins(
    root: DatasetRoot,
    selection: Selection,
    directories: dict[int, ArtifactDirectory],
    sizes: tuple[int, ...] | Literal["all"],
    *,
    deposited: bool,
) -> tuple[BinMatrix | None, tuple[BinLayout, ...], list[ArtifactFile]]:
    """Select requested matrices independently of the native calibration grid."""
    filename = (
        "raw_probe_bc_matrix.h5"
        if selection.bin_counts == "raw_probe"
        else f"{selection.bin_counts}_feature_bc_matrix.h5"
    )

    native = None
    coarse = []
    sources = []
    for size in sorted(directories if sizes == "all" else sizes):
        directory = directories[size]

        # Native positions and scales also calibrate images and polygons on count-free exports.
        calibration = size == _BASE_BIN_SIZE and not deposited
        if calibration and selection.discover_all and sizes == "all" and selection.bin_counts == "filtered":
            path = root.optional_file(directory / filename, context=_context("bin counts"))
            if path is None:
                continue
        else:
            path = root.file(directory / filename, context=_context("bin counts"))

        matrix = BinMatrix(path, selection.bin_counts)
        sources.append(matrix.path)
        if calibration:
            native = matrix
        else:
            coarse.append(_bin_layout(root, directory, size, matrix))

    return native, tuple(coarse), sources


def _validate_products(
    root: DatasetRoot,
    selection: Selection,
    segmentation: Segmentation | None,
    images: ImageLayout | None,
    *,
    has_bins: bool,
) -> None:
    """Reject discovery options without a matching product."""
    if (
        selection.discover_all
        and selection.cell_counts != "filtered"
        and not isinstance(segmentation, Cells | NucleusTable)
    ):
        message = "cell_counts requires cell_table or nucleus_table."
        raise ValueError(message)

    if selection.discover_all and not has_bins:
        if selection.bin_geometry != "auto":
            message = "bin_geometry requires available bins."
            raise ValueError(message)
        if images is None and segmentation is None:
            raise ReaderFormatError(
                context=_context("dataset layout"),
                path=root.path,
                found="no available elements",
                expected="bins, images or segmentation",
            )


def discover_layout(
    path: str | Path, selection: Selection, *, path_policy: PathPolicy = "strict"
) -> VisiumHDLayout | DepositedBins:
    """Resolve the calibration grid once and reconcile the selected HDF5 sources.

    Only bins can be read from deposited coarse grids alone. A feature slice supplies run
    identity when no count source is selected, and provides the registration needed for CytAssist.
    """
    root = DatasetRoot.open(path, context=_context("dataset root"), path_policy=path_policy)

    sizes = selection.bin_sizes if selection.elements is None or "bins" in selection.elements else ()
    explicit_points = selection.bin_geometry == "source_points"
    entries = list_directory(root.path, context=_context("dataset root"))
    parent, bin_entries = _bin_entries(root, entries)
    directories = _bin_directories(
        root, parent, bin_entries, sizes, include_native=selection.discover_all or not explicit_points
    )
    deposited = explicit_points or (
        _BASE_BIN_SIZE not in directories
        and (selection.elements is None or selection.elements == {"bins"})
        and selection.fullres_image_file is None
        and selection.cell_counts == "filtered"
    )

    wanted = _image_names(selection) if selection.discover_all or not deposited else {}
    spatial = _root_images(root, entries, wanted)
    if selection.discover_all and deposited:
        _require_bins_only(root, directories.get(_BASE_BIN_SIZE), selection, spatial, wanted)

    if not directories or (not deposited and _BASE_BIN_SIZE not in directories):
        raise FileNotFoundError(
            errno.ENOENT,
            "Visium HD needs a native 2 µm grid for images or segmentation, or a stored grid for bins",
            str(parent / "square_002um"),
        )

    native, coarse, sources = _selected_bins(root, selection, directories, sizes, deposited=deposited)
    if deposited:
        return DepositedBins(reconcile_identities(sources), coarse)

    base = directories[_BASE_BIN_SIZE]
    positions = root.file(base / "spatial/tissue_positions.parquet", context=_context("tissue positions"))
    scale = root.file(base / "spatial/scalefactors_json.json", context=_context("scale factors"))

    mappings = tuple(entry for entry in entries if _download_prefix(entry.name, _MAPPING_NAMES) is not None)
    segmentation = _segmentation(root, selection, base, mappings, native)
    if isinstance(segmentation, Cells | NucleusTable):
        sources.append(segmentation.counts)
        if isinstance(segmentation.nuclei, CountedNuclei):
            sources.append(segmentation.nuclei.raw)

    images = _images(root, base, selection, spatial, wanted)
    _validate_products(root, selection, segmentation, images, has_bins=native is not None or bool(coarse))

    context = _context("feature slice")
    candidate = optional_unique_path(
        (entry for entry in entries if _download_prefix(entry.name, _FEATURE_NAMES) is not None),
        context=context,
        search_path=root.path,
    )
    counted = isinstance(segmentation, Cells | NucleusTable) and isinstance(segmentation.nuclei, CountedNuclei)
    _check_downloads(root, parent, spatial, candidate, mappings if counted else ())
    feature = None
    if candidate is not None or not sources or (images is not None and images.cytassist is not None):
        feature = root.file(candidate or "feature_slice.h5", context=context)

    return VisiumHDLayout(
        reconcile_identities(sources, feature_slice=feature),
        feature,
        positions,
        scale,
        native,
        coarse,
        segmentation,
        images,
    )
