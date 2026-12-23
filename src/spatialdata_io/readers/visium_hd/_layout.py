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

Discovery keeps the requested matrices separate from the native grid
used for calibration. With ``elements="all"``, a native directory without
filtered counts can still calibrate larger bins, segmentation or images.
Explicit source points use just their selected grids. Discovery reads
run metadata eagerly through ``_metadata``, which closes each HDF5
file. The layout holds validated paths and run metadata. The reader
loads counts and positions later and leaves raster pixels lazy.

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

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.paths.artifacts import DatasetRoot
from spatialdata_io.readers._utils.paths.discovery import list_directory, optional_unique_path, require_unique_path
from spatialdata_io.readers.visium_hd._metadata import reconcile_run_metadata
from spatialdata_io.readers.visium_hd._transforms import SPOT_PITCH_UM

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactDirectory, ArtifactFile, PathPolicy
    from spatialdata_io.readers.visium_hd._metadata import RunMetadata

_BIN_DIRECTORY = re.compile(r"square_(\d{3,})um")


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
    """Normalized output choices before checking which files are present.

    Defaults include optional companions. Only ``"all"`` discovers
    CytAssist and derived nucleus counts. A set requires every member.
    """

    elements: frozenset[Element] | Literal["all"] | None = None
    bin_sizes: tuple[int, ...] | Literal["all"] = "all"
    bin_counts: BinCounts = "filtered"
    cell_counts: Literal["filtered", "raw"] = "filtered"
    fullres_image_file: str | Path | None = None
    bin_geometry: BinGeometry = "auto"

    @property
    def explicit_elements(self) -> frozenset[Element] | None:
        """Products explicitly required together, or None for either discovery mode."""
        return self.elements if isinstance(self.elements, frozenset) else None

    @property
    def allows_bins_only(self) -> bool:
        """Whether the requested options permit a read without native calibration."""
        return (
            self.explicit_elements in (None, {"bins"})
            and self.fullres_image_file is None
            and self.cell_counts == "filtered"
        )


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

    run_metadata: RunMetadata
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
    """Validated immutable paths and reconciled run metadata."""

    run_metadata: RunMetadata
    feature_slice: ArtifactFile | None
    base_positions: ArtifactFile
    base_scale_factors: ArtifactFile
    native: BinMatrix | None
    coarse: tuple[BinLayout, ...]
    segmentation: Segmentation | None
    images: ImageLayout | None


def counted_nuclei(segmentation: Segmentation | None) -> CountedNuclei | None:
    """Return aggregation inputs for either a joint or a nucleus-only table."""
    if isinstance(segmentation, Cells | NucleusTable) and isinstance(segmentation.nuclei, CountedNuclei):
        return segmentation.nuclei
    return None


def _context(artifact: str) -> SourceIdentity:
    """Identify the Visium HD artifact involved in a layout error."""
    return SourceIdentity(reader="visium_hd", artifact=artifact)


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
    root: DatasetRoot,
    entries: tuple[Path, ...],
    stem: str,
) -> dict[Path, ArtifactDirectory]:
    """Keep staged names for prefix checks and validated paths for listing."""
    directories = {}
    for entry in entries:
        if entry.name == stem:
            directories[entry] = root.directory(entry)
        elif _download_prefix(entry.name, (stem,)):
            path = entry / stem
            nested = root.optional_directory(path)
            if nested is not None:
                directories[path] = nested
    return directories


def _bin_entries(root: DatasetRoot, entries: tuple[Path, ...]) -> tuple[Path, tuple[Path, ...]]:
    """Select one logical bin root without combining deposits."""
    context = _context("bin layout")
    with reading(context):
        candidates = _packaged_directories(root, entries, "binned_outputs")
        if any(_BIN_DIRECTORY.fullmatch(entry.name) for entry in entries):
            candidates[root.path] = root.path
        parent = require_unique_path(candidates, search_path=root.path)
        return parent, entries if parent == root.path else list_directory(candidates[parent])


def _image_names(selection: Selection) -> dict[str, str]:
    """Select root and native image filenames with the same discovery rules."""
    names = {"hires_image": "tissue_hires_image.png", "lowres_image": "tissue_lowres_image.png"}
    if selection.elements is not None:
        names["cytassist_image"] = "cytassist_image.tiff"
    if (required := selection.explicit_elements) is not None:
        return {key: name for key, name in names.items() if key in required}
    return names


def _root_images(root: DatasetRoot, entries: tuple[Path, ...], wanted: dict[str, str]) -> Path | None:
    """Only directories supplying selected images compete for precedence."""
    if not wanted:
        return None
    context = _context("image directory")
    with reading(context):
        candidates = [
            path
            for path, directory in _packaged_directories(root, entries, "spatial").items()
            if any(item.name in wanted.values() for item in list_directory(directory))
        ]
        return optional_unique_path(candidates, search_path=root.path)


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
            message = (
                "Expected matching download prefixes or verified images staged under spatial/. "
                "Found a spatial download without a matching prefix on another selected source."
            )
            failure = ReaderFormatError(message)
            add_source_note(failure, _context("image directory"), images)
            raise failure
        prefixes[images.parent] = images.parent.name.removesuffix("_spatial")
    if len(set(prefixes.values())) > 1:
        message = f"Expected one common download prefix. Found {', '.join(path.name for path in prefixes)}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _context("download prefixes"), root.path)
        raise failure


def _bin_directories(
    root: DatasetRoot, parent: Path, entries: tuple[Path, ...], selection: Selection
) -> tuple[ArtifactDirectory | None, dict[int, ArtifactDirectory]]:
    """Resolve the native reference and the requested matrix directories separately.

    Explicit points skip an unselected native grid. Discovery with ``"all"``
    still needs to check it for images incompatible with pixel-only output.
    """
    context = _context("bin directories")
    required = selection.explicit_elements
    sizes = selection.bin_sizes if required is None or "bins" in required else ()
    needed = None if sizes == "all" else set(sizes)
    if needed is not None and (selection.elements == "all" or selection.bin_geometry != "source_points"):
        needed.add(SPOT_PITCH_UM)
    candidates: dict[int, Path] = {}
    available: set[int] = set()

    for entry in entries:
        match = _BIN_DIRECTORY.fullmatch(entry.name)
        if match is None:
            continue

        size = int(match[1])
        valid_size = size > 0 and size % SPOT_PITCH_UM == 0
        if valid_size:
            available.add(size)
        if needed is not None and size not in needed:
            continue
        if not valid_size or size in candidates:
            message = f"Expected unique positive even bin sizes. Found {entry.name}."
            failure = ReaderFormatError(message)
            add_source_note(failure, context, parent)
            raise failure
        candidates[size] = entry

    if sizes != "all" and (absent := set(sizes).difference(candidates)):
        message = f"Expected available sizes {sorted(available)}. Found missing sizes {sorted(absent)}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _context("bin selection"), root.path)
        raise failure
    with reading(context):
        directories = {size: root.directory(entry) for size, entry in candidates.items()}
    selected = directories if sizes == "all" else {size: directories[size] for size in sizes}
    return directories.get(SPOT_PITCH_UM), selected


def _mappings(root: DatasetRoot, segmented: ArtifactDirectory, entries: tuple[Path, ...]) -> ArtifactFile | None:
    """Require one mapping across root and segmented outputs."""
    context = _context("barcode mappings")
    with reading(context, root.path):
        candidate = optional_unique_path(entries, search_path=root.path)
        loose = root.file(candidate) if candidate is not None else None
        nested = root.optional_file(segmented / "barcode_mappings.parquet")
        if loose is not None and nested is not None:
            message = "Expected exactly one barcode_mappings.parquet. Found root and segmented mappings."
            raise ReaderFormatError(message)

    return loose or nested


def _resolve_nuclei(  # noqa: PLR0913 - Mappings and raw counts can each have two source locations.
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
        with reading(_context("barcode mappings")):
            mapping = root.file("barcode_mappings.parquet")

    if native is not None and native.role == "raw":
        raw = native.path
    else:
        path = base / "raw_feature_bc_matrix.h5"
        context = _context("raw 2 micrometre counts")
        with reading(context):
            raw = root.file(path) if required else root.optional_file(path)
        if raw is None:
            return None

    return CountedNuclei(nucleus, mapping, raw)


def _polygon_paths(directory: ArtifactDirectory) -> tuple[Path, Path]:
    """Identify both GeoJSON paths whose presence signals segmentation."""
    return directory / "cell_segmentations.geojson", directory / "nucleus_segmentations.geojson"


def _segmentation(
    root: DatasetRoot,
    selection: Selection,
    base: ArtifactDirectory,
    entries: tuple[Path, ...],
    native: BinMatrix | None,
) -> Segmentation | None:
    """Resolve segmentation without requiring cell polygons for a nucleus table.

    Explicit products require their polygon files, including nucleus
    boundaries for a nucleus table. Default discovery pairs cell shapes
    with counts and includes any nucleus shapes. Derived nucleus
    expression is opt-in. It needs the cell population, nucleus
    polygons, mappings and raw 2 µm counts.
    """
    items = selection.explicit_elements
    require_table = items is not None and "nucleus_table" in items
    want_cells = items is None or "cell_table" in items
    want_nuclei = items is None or require_table or "nucleus_boundaries" in items
    if not (want_cells or want_nuclei):
        return None

    resolve_directory = root.optional_directory if items is None else root.directory
    with reading(_context("segmented outputs")):
        directory = resolve_directory("segmented_outputs")
    if directory is None:
        return None

    cell_path, nucleus_path = _polygon_paths(directory)
    resolve = root.optional_file if items is None else root.file
    with reading(_context("cell boundaries")):
        cell = resolve(cell_path) if want_cells else None
    with reading(_context("nucleus boundaries")):
        nucleus = resolve(nucleus_path) if want_nuclei else None
    boundaries = NucleusBoundaries(nucleus) if nucleus is not None else None

    # Only a cell table or a derived nucleus table consumes the cell population.
    derive = require_table or selection.elements == "all"
    if cell is None and (nucleus is None or not derive):
        return boundaries
    find_counts = root.file if cell is not None or require_table else root.optional_file
    with reading(_context("cell counts")):
        counts = find_counts(directory / f"{selection.cell_counts}_feature_cell_matrix.h5")
    if counts is None:
        return boundaries

    derived = None
    if nucleus is not None and derive:
        derived = _resolve_nuclei(root, nucleus, directory, entries, base=base, native=native, required=require_table)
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
    original = None
    if selection.fullres_image_file is not None:
        path = Path(selection.fullres_image_file)
        with reading(_context("full-resolution image")):
            original = FullresImageSource(root.caller_file(path), path.suffix.lower())
    # Each root image takes precedence independently. A malformed entry must fail.
    resolve = root.optional_file if selection.explicit_elements is None else root.file
    files = {}
    for key, name in wanted.items():
        context = _context(key.replace("_", " "))
        with reading(context):
            image = root.optional_file(spatial / name) if spatial is not None else None
        if image is None and base is not None:
            with reading(context):
                image = resolve(base / "spatial" / name)
        files[key] = image
    if original is None and not any(files.values()):
        return None
    return ImageLayout(files.get("hires_image"), files.get("lowres_image"), files.get("cytassist_image"), original)


def _grid_files(root: DatasetRoot, directory: ArtifactDirectory) -> tuple[ArtifactFile, ArtifactFile]:
    """Bind each grid to its own positions and scale declarations, even without counts."""
    with reading(_context("tissue positions")):
        positions = root.file(directory / "spatial/tissue_positions.parquet")
    with reading(_context("scale factors")):
        scales = root.file(directory / "spatial/scalefactors_json.json")
    return positions, scales


def _require_bins_only(
    root: DatasetRoot,
    base: ArtifactDirectory | None,
    selection: Selection,
    spatial: Path | None,
    wanted: dict[str, str],
) -> None:
    """Reduced grids cannot register images or segmentation alongside the selected bins."""
    with reading(_context("segmented outputs")):
        segmented = root.optional_directory("segmented_outputs")
        has_shapes = segmented is not None and any(
            root.optional_file(path) is not None for path in _polygon_paths(segmented)
        )
    if has_shapes or _images(root, base, selection, spatial, wanted) is not None:
        message = (
            "Expected a native 2 µm grid and calibrated geometry, or an explicit bins-only selection. "
            "Found images or segmentation with a bins-only layout."
        )
        failure = ReaderFormatError(message)
        add_source_note(failure, _context("calibration"), root.path)
        raise failure


def _selected_bins(
    root: DatasetRoot,
    selection: Selection,
    directories: dict[int, ArtifactDirectory],
    *,
    deposited: bool,
) -> tuple[BinMatrix | None, tuple[BinLayout, ...]]:
    """Select requested matrices independently of the native calibration grid."""
    filename = (
        "raw_probe_bc_matrix.h5"
        if selection.bin_counts == "raw_probe"
        else f"{selection.bin_counts}_feature_bc_matrix.h5"
    )

    optional_native = (
        selection.elements == "all" and selection.bin_sizes == "all" and selection.bin_counts == "filtered"
    )
    native = None
    bins = []
    context = _context("bin counts")
    for size, directory in sorted(directories.items()):
        calibration = size == SPOT_PITCH_UM and not deposited
        resolve = root.optional_file if calibration and optional_native else root.file
        with reading(context):
            path = resolve(directory / filename)
        if path is None:
            continue

        matrix = BinMatrix(path, selection.bin_counts)
        if calibration:
            native = matrix
        else:
            bins.append(BinLayout(size, matrix, *_grid_files(root, directory)))

    return native, tuple(bins)


def _validate_products(
    root: DatasetRoot,
    selection: Selection,
    segmentation: Segmentation | None,
    images: ImageLayout | None,
    *,
    has_bins: bool,
) -> None:
    """Check defaults and "all" once discovery establishes the available products."""
    if selection.explicit_elements is not None:
        return
    if selection.cell_counts != "filtered" and not isinstance(segmentation, Cells | NucleusTable):
        message = "cell_counts requires cell_table or nucleus_table."
        raise ValueError(message)

    if not has_bins:
        if selection.bin_geometry != "auto":
            message = "bin_geometry requires available bins."
            raise ValueError(message)
        if images is None and segmentation is None:
            message = "Expected bins, images or segmentation. Found no available elements."
            failure = ReaderFormatError(message)
            add_source_note(failure, _context("dataset layout"), root.path)
            raise failure


def discover_layout(
    path: str | Path, selection: Selection, *, path_policy: PathPolicy = "strict"
) -> VisiumHDLayout | DepositedBins:
    """Resolve the calibration grid once and reconcile the selected HDF5 sources.

    Only bins can be read from deposited coarse grids alone. A feature slice supplies run
    identity when no count source is selected, and provides the registration needed for CytAssist.
    """
    with reading(_context("dataset root")):
        root = DatasetRoot.open(path, path_policy=path_policy)
        entries = list_directory(root.path)
    parent, bin_entries = _bin_entries(root, entries)
    base, directories = _bin_directories(root, parent, bin_entries, selection)
    deposited = selection.bin_geometry == "source_points" or (base is None and selection.allows_bins_only)

    wanted = _image_names(selection) if selection.elements == "all" or not deposited else {}
    spatial = _root_images(root, entries, wanted)
    if selection.elements == "all" and deposited:
        _require_bins_only(root, base, selection, spatial, wanted)

    if base is None and (not deposited or not directories):
        message = (
            "Expected a native 2 µm grid for images or segmentation, or a stored grid for bins. "
            "Found no usable grid for the selected elements."
        )
        failure = FileNotFoundError(errno.ENOENT, message, str(parent / "square_002um"))
        add_source_note(failure, _context("bin layout"), parent / "square_002um")
        raise failure

    native, bins = _selected_bins(root, selection, directories, deposited=deposited)
    sources = [native.path] if native is not None else []
    sources.extend(grid.matrix.path for grid in bins)
    if base is None or deposited:
        return DepositedBins(reconcile_run_metadata(sources), bins)

    positions, scale = _grid_files(root, base)
    mappings = tuple(entry for entry in entries if _download_prefix(entry.name, _MAPPING_NAMES) is not None)
    segmentation = _segmentation(root, selection, base, mappings, native)
    images = _images(root, base, selection, spatial, wanted)
    _validate_products(root, selection, segmentation, images, has_bins=bool(sources))

    nuclei = counted_nuclei(segmentation)
    if isinstance(segmentation, Cells | NucleusTable):
        sources.append(segmentation.counts)
    if nuclei is not None:
        sources.append(nuclei.raw)

    context = _context("feature slice")
    with reading(context):
        candidate = optional_unique_path(
            (entry for entry in entries if _download_prefix(entry.name, _FEATURE_NAMES) is not None),
            search_path=root.path,
        )
    _check_downloads(root, parent, spatial, candidate, mappings if nuclei is not None else ())
    feature = None
    if candidate is not None or not sources or (images is not None and images.cytassist is not None):
        with reading(context):
            feature = root.file(candidate or "feature_slice.h5")

    return VisiumHDLayout(
        reconcile_run_metadata(sources, feature_slice=feature),
        feature,
        positions,
        scale,
        native,
        bins,
        segmentation,
        images,
    )
