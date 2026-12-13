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
from spatialdata_io.readers._utils.paths.discovery import list_directory, optional_unique_path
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


def _loose_file(
    root: DatasetRoot, names: tuple[str, ...], entries: tuple[Path, ...], *, artifact: str, required: bool
) -> ArtifactFile | None:
    """Resolve one root file under any of ``names``, optionally prefixed by a dataset name."""
    context = _context(artifact)
    candidates = [
        entry for entry in entries if any(entry.name == name or entry.name.endswith(f"_{name}") for name in names)
    ]
    candidate = optional_unique_path(candidates, context=context, search_path=root.path)
    if candidate is None:
        return root.file(names[0], context=context) if required else None
    return root.file(candidate, context=context)


def _image_file(  # noqa: PLR0913, RUF100 - each image prefers its own root entry.
    root: DatasetRoot,
    spatial: ArtifactDirectory | None,
    base_spatial: Path,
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
    path = base_spatial / name
    if required:
        return root.file(path, context=context)
    return root.optional_file(path, context=context)


def _bin_directories(
    root: DatasetRoot, selection: tuple[int, ...] | Literal["all"], *, include_native: bool
) -> dict[int, ArtifactDirectory]:
    """Resolve the directly nested selected bins and the native calibration bin."""
    context = _context("bin directories")
    binned = root.directory("binned_outputs", context=context)
    needed = None if selection == "all" else set(selection)
    if needed is not None and include_native:
        needed.add(_BASE_BIN_SIZE)
    candidates: dict[int, Path] = {}
    available: set[int] = set()

    for entry in list_directory(binned, context=context):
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
                path=binned,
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


def _mappings(root: DatasetRoot, segmented: ArtifactDirectory, entries: tuple[Path, ...]) -> ArtifactFile:
    """Require one mapping across root and segmented outputs."""
    context = _context("barcode mappings")
    loose = _loose_file(root, ("barcode_mappings.parquet",), entries, artifact="barcode mappings", required=False)
    nested = root.optional_file(segmented / "barcode_mappings.parquet", context=context)
    if loose is not None and nested is not None:
        raise ReaderFormatError(
            context=context,
            found="root and segmented mappings",
            expected="exactly one barcode_mappings.parquet",
            path=root.path,
        )

    return loose or nested or root.file("barcode_mappings.parquet", context=context)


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

    counts_path = directory / f"{selection.cell_counts}_feature_cell_matrix.h5"
    cell_path = directory / "cell_segmentations.geojson"
    nucleus_path = directory / "nucleus_segmentations.geojson"
    if items is None:
        cell = root.optional_file(cell_path, context=_context("cell boundaries"))
        path = root.optional_file(nucleus_path, context=_context("nucleus boundaries"))
        optional = NucleusBoundaries(path) if path else None
        return (
            optional if cell is None else Cells(root.file(counts_path, context=_context("cell counts")), cell, optional)
        )

    nuclei: CountedNuclei | NucleusBoundaries | None = None
    if "nucleus_table" in items:
        nucleus = root.file(nucleus_path, context=_context("nucleus boundaries"))
        raw = (
            native.path
            if native is not None and native.role == "raw"
            else root.file(base / "raw_feature_bc_matrix.h5", context=_context("raw 2 micrometre counts"))
        )
        nuclei = CountedNuclei(nucleus, _mappings(root, directory, entries), raw)
        if "cell_table" not in items:
            return NucleusTable(root.file(counts_path, context=_context("cell counts")), nuclei)
    elif "nucleus_boundaries" in items:
        nuclei = NucleusBoundaries(root.file(nucleus_path, context=_context("nucleus boundaries")))
        if "cell_table" not in items:
            return nuclei

    cell = root.file(cell_path, context=_context("cell boundaries"))
    return Cells(root.file(counts_path, context=_context("cell counts")), cell, nuclei)


def _images(root: DatasetRoot, base: ArtifactDirectory, selection: Selection) -> ImageLayout | None:
    """Resolve each image independently, preserving the original image's logical suffix."""
    items = selection.elements
    original = None
    if selection.fullres_image_file is not None:
        path = Path(selection.fullres_image_file)
        original = FullresImageSource(
            root.caller_file(path, context=_context("full-resolution image")), path.suffix.lower()
        )
    if items is not None and items.isdisjoint({"hires_image", "lowres_image", "cytassist_image"}):
        return ImageLayout(None, None, None, original) if original else None
    spatial = root.optional_directory("spatial", context=_context("image directory"))

    def image(key: Element, filename: str) -> ArtifactFile | None:
        """Skip unselected images and require each explicitly requested image."""
        if items is not None and key not in items:
            return None
        return _image_file(
            root, spatial, base / "spatial", filename, artifact=key.replace("_", " "), required=items is not None
        )

    hires = image("hires_image", "tissue_hires_image.png")
    lowres = image("lowres_image", "tissue_lowres_image.png")
    cytassist = image("cytassist_image", "cytassist_image.tiff") if items is not None else None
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
    directories = _bin_directories(root, sizes, include_native=not explicit_points)
    deposited = explicit_points or (
        _BASE_BIN_SIZE not in directories
        and (selection.elements is None or selection.elements == {"bins"})
        and selection.fullres_image_file is None
        and selection.cell_counts == "filtered"
    )

    if not directories or (not deposited and _BASE_BIN_SIZE not in directories):
        raise FileNotFoundError(
            errno.ENOENT,
            "Visium HD needs a native 2 µm grid for images or segmentation, or a stored grid for bins",
            str(root.path / "binned_outputs/square_002um"),
        )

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
        matrix = BinMatrix(root.file(directory / filename, context=_context("bin counts")), selection.bin_counts)
        sources.append(matrix.path)
        if size == _BASE_BIN_SIZE and not deposited:
            native = matrix
        else:
            coarse.append(_bin_layout(root, directory, size, matrix))

    if deposited:
        return DepositedBins(reconcile_identities(sources), tuple(coarse))

    base = directories[_BASE_BIN_SIZE]
    positions = root.file(base / "spatial/tissue_positions.parquet", context=_context("tissue positions"))
    scale = root.file(base / "spatial/scalefactors_json.json", context=_context("scale factors"))

    entries = list_directory(root.path, context=_context("dataset root"))
    segmentation = _segmentation(root, selection, base, entries, native)
    if isinstance(segmentation, Cells | NucleusTable):
        sources.append(segmentation.counts)
        if isinstance(segmentation.nuclei, CountedNuclei):
            sources.append(segmentation.nuclei.raw)

    images = _images(root, base, selection)
    feature = _loose_file(
        root,
        ("feature_slice.h5", "hd_feature_slice.h5"),
        entries,
        artifact="feature slice",
        required=not sources or (images is not None and images.cytassist is not None),
    )

    return VisiumHDLayout(
        reconcile_identities(sources, feature_slice=feature),
        feature,
        positions,
        scale,
        native,
        tuple(coarse),
        segmentation,
        images,
    )
