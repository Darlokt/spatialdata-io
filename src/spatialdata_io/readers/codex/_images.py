"""Read flat TIFF stacks, Processor marker planes, and Uploader montages.

For each source the reader selects the full-resolution level of the only
series or the caller's ``tiff_series``. All outputs are lazy ``c, y, x``.

Flat TIFF, OME-TIFF, BigTIFF or BTF stacks use file-declared axes or an
explicit ``data_axes`` override. Interleaved samples become channels, and
other axes must be singleton. Processor marker files each contribute one
YX plane of the same shape and dtype, assembled in numeric cycle/channel
order. The marker name comes from each filename.

Nolan Uploader montages use ImageJ hyperstacks with cycles as frames (T),
acquisition channels as C, and one best-focus Z plane. The reader flattens
T and C in cycle-major order, preserving the acquisition-channel order
within each cycle. Complete ImageJ labels have priority over the nearest
``channelNames.txt``, followed by generated cycle/channel identifiers.
The sidecar holds one nonblank name per plane and is limited to 1 MiB.

A flat TIFF declares RGB samples with ``PhotometricInterpretation`` RGB (or
JPEG-compressed YCbCr), and a fourth alpha sample with ``ExtraSamples``. OME
can declare an interleaved image as one ``Channel`` with ``SamplesPerPixel="3"``.
When samples supply the channels without an RGB declaration, the reader
names each sample ``<name or ID>:sample:<index>``, for example
``Channel:0:0:sample:0`` to ``Channel:0:0:sample:2``. Otherwise flat channels use unique OME names,
OME IDs, or positional indexes.

An OME scale requires both physical XY sizes for the stored axes. Marker
planes must agree wherever multiple files declare the same scale. Each image
retains its own grid and channel order. The caller supplies ``image_to_table``
to register the raster to a cell table, including a downsampled montage.

Unsupported file axes raise ``ReaderFormatError``. An incompatible
``data_axes`` override raises ``ValueError`` with the image path. Montage
labels follow the source planes through any axis permutation. A labels-only
read needs the reference grid but builds no intensity graph.

References
----------
- `Akoya, CODEX Processor outputs
  <https://help.codex.bio/codex/processor/technical-notes/expected-output>`_
- `Open Microscopy Environment, OME-TIFF specification
  <https://docs.openmicroscopy.org/ome-model/6.3.1/ome-tiff/specification.html>`_
"""

from __future__ import annotations

import codecs
from dataclasses import dataclass
from typing import TYPE_CHECKING

import dask.array as da
import pandas as pd
from anndata.utils import make_index_unique
from spatialdata.models import Image2DModel

from spatialdata_io.readers._akoya._images import QpiScan, inspect_scan, read_scan
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.image.axes import normalize_raster_axes
from spatialdata_io.readers._utils.image.cyx import normalize_cyx_image
from spatialdata_io.readers._utils.image.ome import ome_pixel_sizes_um, require_matching_pixel_sizes
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level

if TYPE_CHECKING:
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._akoya._transforms import Placement
    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.image.tiff.selection import TiffLevelSelection
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_IMAGE_AXES = ("c", "y", "x")
_IMAGE_CONTEXT = SourceIdentity("codex", "stitched image")
_CHANNEL_CONTEXT = SourceIdentity("codex", "montage channel names")
_MAX_CHANNEL_NAMES_BYTES = 1024 * 1024


def _montage_names(path: ArtifactFile, count: int) -> list[str]:
    """Read the bounded sidecar and require one nonblank name per acquisition plane."""
    try:
        with path.open("rb") as handle:
            data = handle.read(_MAX_CHANNEL_NAMES_BYTES + 1)
    except OSError as error:
        add_source_note(error, _CHANNEL_CONTEXT, path)
        raise
    if len(data) > _MAX_CHANNEL_NAMES_BYTES:
        message = "Expected a channel-name file of at most 1 MiB. Found more than 1 MiB."
        failure = ReaderFormatError(message)
        add_source_note(failure, _CHANNEL_CONTEXT, path)
        raise failure

    encoding = "utf-16" if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)) else "utf-8-sig"
    try:
        names = [name.strip() for name in data.decode(encoding).splitlines()]
    except UnicodeDecodeError as error:
        message = f"Expected UTF-8 or BOM-marked UTF-16 text. Found {error!s}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _CHANNEL_CONTEXT, path)
        raise failure from error
    if len(names) != count or any(not name or "\x00" in name for name in names):
        message = (
            f"Expected {count} nonblank channel names in acquisition order. "
            f"Found {len(names)} entries, possibly blank or containing NUL."
        )
        failure = ReaderFormatError(message)
        add_source_note(failure, _CHANNEL_CONTEXT, path)
        raise failure
    return names


def _pixel_sizes(selection: TiffLevelSelection, override: str | None) -> tuple[float | None, ...]:
    """Read physical XY sizes only when the original spatial axes retain their meaning."""
    source = selection.storage.axes
    # An override moving Y or X changes the association of metadata to axes.
    if override is not None and any(source[override.lower().index(axis)].lower() != axis for axis in ("x", "y")):
        return None, None
    with reading(_IMAGE_CONTEXT, selection.metadata.path):
        return ome_pixel_sizes_um(selection.metadata, series=selection.series, axes=("x", "y"))


@dataclass(frozen=True, slots=True)
class MarkerSet:
    """One selected level for each ordered marker name."""

    planes: tuple[tuple[TiffLevelSelection, tuple[int, int, str]], ...]


@dataclass(frozen=True, slots=True)
class Montage:
    """ImageJ axes and complete source-plane names, if available."""

    level: TiffLevelSelection
    axes: tuple[str, ...]
    cycles: int
    channels: int
    labels: tuple[str, ...] | None


@dataclass(frozen=True, slots=True)
class TiffImage:
    """Closed full-resolution source with interpreted YX shape and XY scale."""

    source: TiffLevelSelection | Montage | MarkerSet
    shape: tuple[int, int]
    pixel_size_um: tuple[float, float] | None
    data_axes: str | None


def inspect_cim(path: ArtifactFile, *, grid_only: bool) -> QpiScan:
    """Restrict the shared QPI decoder to CODEX Instrument Manager."""
    scan = inspect_scan(path, context=_IMAGE_CONTEXT, grid_only=grid_only)
    if scan.generation != "cim_qptiff":
        message = f"Expected a CODEX Instrument Manager scan. Found {scan.generation}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _IMAGE_CONTEXT, path)
        raise failure
    return scan


def _grid(level: TiffLevelSelection, override: str | None, *, montage: bool) -> dict[str, int]:
    """Resolve named extents without constructing an array for a reference-only read."""
    shape = level.storage.shape
    axes = tuple((override or "".join(level.storage.axes)).lower().replace("s", "c"))
    allowed = "tcyx" if montage else "cyx"
    reason = None
    if len(axes) != len(shape):
        reason = f"source_axes rank {len(axes)} does not match array rank {len(shape)}"
    elif len(set(axes)) != len(axes) or not {"y", "x"}.issubset(axes):
        reason = f"ambiguous or missing spatial axes {axes}"
    else:
        for axis, size in zip(axes, shape, strict=True):
            if axis not in allowed and size != 1:
                reason = f"Axis {axis!r} has length {size} and is absent from {allowed}"
                break

    if reason is not None:
        if override is not None:
            error = ValueError(reason)
            add_source_note(error, _IMAGE_CONTEXT, level.path)
            raise error
        expected = "an Uploader montage with declared cycle and channel axes" if montage else "axes convertible to CYX"
        message = f"Expected {expected}. Found {reason}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _IMAGE_CONTEXT, level.path)
        raise failure
    return dict(zip(axes, shape, strict=True))


def _check_orientation(level: TiffLevelSelection) -> None:
    """Check only possible base IFDs. Physical page numbers are not series indices."""
    axes = dict(zip(level.storage.axes, level.storage.shape, strict=True))
    pages = level.metadata.pages or ()
    possible = []
    for page in pages:
        dims = dict(zip(page.axes, page.shape, strict=True))
        if page.dtype == level.storage.dtype and all(dims.get(a) == axes.get(a) for a in ("Y", "X")):
            possible.append(page.orientation)
    if not possible or any(o not in (1, None) for o in possible):
        message = (
            f"Expected a top-left reference grid for masks, supply a single-series export if ambiguous. "
            f"Found conflicting or ambiguous TIFF orientation for series {level.series}."
        )
        failure = ReaderFormatError(message)
        add_source_note(failure, _IMAGE_CONTEXT, level.path)
        raise failure


def inspect_image(  # noqa: PLR0913 - Separate TIFF interpretation from reference and emission requirements.
    files: tuple[ArtifactFile, ...],
    *,
    markers: tuple[tuple[int, int, str], ...],
    montage: bool,
    data_axes: str | None,
    tiff_series: int | None,
    masked: bool,
    emit: bool,
) -> TiffImage:
    """Inspect one stack or an ordered set of single-plane marker TIFFs.

    Marker planes must agree on shape, dtype and overlapping physical sizes.
    The reference grid remains available for a mask without scheduling any
    intensity reads. Only emitted montages need embedded channel labels.
    """
    sizes: tuple[float | None, ...] = (None, None)
    levels: list[TiffLevelSelection] = []
    first_shape: tuple[int, int] | None = None
    grid: dict[str, int] = {}
    for path in files:
        with reading(_IMAGE_CONTEXT, path):
            metadata = inspect_tiff(path, include_imagej_labels=montage and emit, include_pages=masked)
        with reading(_IMAGE_CONTEXT, metadata.path):
            level = select_level(metadata, tiff_series, 0, option="tiff_series")
        grid = _grid(level, data_axes, montage=montage)
        if masked:
            _check_orientation(level)

        shape = (grid["y"], grid["x"])
        if markers and (
            grid.get("c", 1) != 1
            or (levels and (shape != first_shape or level.storage.dtype != levels[0].storage.dtype))
        ):
            message = (
                f"Expected one plane per marker, all sharing the same YX shape and dtype. "
                f"Found marker grid {grid} and dtype {level.storage.dtype}."
            )
            failure = ReaderFormatError(message)
            add_source_note(failure, _IMAGE_CONTEXT, path)
            raise failure
        if not levels:
            first_shape = shape

        declared = _pixel_sizes(level, data_axes)
        if markers:
            with reading(_IMAGE_CONTEXT, path):
                require_matching_pixel_sizes(
                    declared,
                    sizes,
                    axes="xy",
                )
        sizes = tuple(a if a is not None else b for a, b in zip(sizes, declared, strict=True))
        levels.append(level)

    source: TiffLevelSelection | MarkerSet | Montage = levels[0]
    if markers:
        source = MarkerSet(tuple(zip(levels, markers, strict=True)))
    elif montage:
        cycles, channels = grid.get("t", 1), grid.get("c", 1)
        labels = levels[0].metadata.imagej_labels
        if labels is not None and (len(labels) != cycles * channels or not all(label.strip() for label in labels)):
            labels = None
        source = Montage(levels[0], tuple(grid), cycles, channels, labels)
    x, y = sizes
    return TiffImage(source, (grid["y"], grid["x"]), None if x is None or y is None else (x, y), data_axes)


def _read_montage(source: Montage, sidecar: ArtifactFile | None) -> tuple[da.Array, list[str]]:
    """Move source-plane names with pixels and generate missing names in output order."""
    raster = read_tiff(source.level, identity=_IMAGE_CONTEXT)
    stack = normalize_raster_axes(raster.data, source.axes, target_axes=("t", "c", "y", "x"), add_missing=("t", "c"))
    cycles, channels = source.cycles, source.channels
    count = cycles * channels

    names = list(source.labels or ())
    if not names and sidecar is not None:
        names = _montage_names(sidecar, count)
    axes = source.axes
    if not names:
        names = [f"cyc{cycle + 1:03d}_ch{channel + 1:03d}" for cycle in range(cycles) for channel in range(channels)]
    elif "t" in axes and "c" in axes and axes.index("c") < axes.index("t"):
        names = [names[channel * cycles + cycle] for cycle in range(cycles) for channel in range(channels)]
    return da.reshape(stack, (count, *stack.shape[2:])), make_index_unique(pd.Index(names)).tolist()


def read_image(
    image: TiffImage | QpiScan, placement: Placement, raster: RasterOptions, *, sidecar: ArtifactFile | None = None
) -> DataArray | DataTree:
    """Build a lazy CYX image with channel labels in the order of the output planes."""
    if isinstance(image, QpiScan):
        return read_scan(
            image, options=raster, channel_names=image.channel_ids, placement=placement, context=_IMAGE_CONTEXT
        )

    source = image.source
    names: list[str] | None
    if isinstance(source, Montage):
        pixels, names = _read_montage(source, sidecar)
    elif isinstance(source, MarkerSet):
        planes = []
        for level, _ in source.planes:
            plane = read_tiff(level, identity=_IMAGE_CONTEXT)
            with reading(_IMAGE_CONTEXT, plane.path):
                cyx, _ = normalize_cyx_image(plane, image.data_axes)
            planes.append(cyx[0])  # Inspection guarantees one channel per marker file.
        pixels = da.stack(planes)
        names = make_index_unique(pd.Index([name for _, (_, _, name) in source.planes])).tolist()
    else:
        with reading(_IMAGE_CONTEXT):
            pixels, names = normalize_cyx_image(
                read_tiff(source, identity=_IMAGE_CONTEXT),
                image.data_axes,
            )

    return Image2DModel.parse(
        pixels,
        dims=_IMAGE_AXES,
        c_coords=names,
        rgb=False,
        scale_factors=raster.image_scale_factors(pixels, element="the stitched image"),
        chunks=raster.image_chunks(),
        transformations={placement.frame: placement.transform},
    )
