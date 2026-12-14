"""Inspect TIFF storage and semantic metadata without decoding pixels.

Besides storage geometry, inspection records the colour model each level
declares for its samples axis ``S``, from the TIFF 6.0 baseline tags
``PhotometricInterpretation`` and ``ExtraSamples`` of its first page::

    photometric           ExtraSamples                 decoded S     color
    2 RGB                 none                         R, G, B       "rgb"
    2 RGB                 1 associated alpha or        R, G, B, A    "rgba"
                          2 unassociated alpha
    6 YCbCr, JPEG         none, interleaved samples    R, G, B       "rgb"
    anything else         -                            unchanged     None

"Anything else" includes ``MinIsBlack`` samples, RGB with an unspecified (0)
or a second extra sample, uncompressed or planar YCbCr, and palette images.
The JPEG codec converts interleaved YCbCr to RGB on decoding (TIFF Technical
Note 2), and ``tifffile`` itself stores JPEG-compressed RGB data as YCbCr, so
that combination declares RGB samples too. Other YCbCr data decodes to luma and
chroma samples.

Readers that assign meaning to physical pages can request the ordered
top-level IFD tags, including the original resolution and position rationals.
ImageJ plane labels can be requested independently. Inspection closes the
TIFF and its temporary stores before returning either selection.
"""

from __future__ import annotations

import struct
from contextlib import ExitStack
from dataclasses import dataclass, field
from operator import index
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import tifffile
import zarr

from spatialdata_io.readers._utils.errors import RasterFormatError, ReaderFormatError, add_reader_context
from spatialdata_io.readers._utils.image.tiff._ome import (
    has_tiff_signature,
    parse_ome_xml,
    validate_ome_grid,
    validate_ome_mappings,
)
from spatialdata_io.readers._utils.image.tiff._pages import (
    imagej_labels,
    integer_tag,
    page_text,
    rational_tag,
    sample_tag,
)
from spatialdata_io.readers._utils.image.tiff._rows import direct_row_axis, physical_page

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from ome_types import OME
    from tifffile.zarr import ZarrTiffStore

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.image.raster import SampleColor
    from spatialdata_io.readers._utils.image.tiff._rows import TiffImage
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

# Old-style, new-style, lossy (DNG) and Aperio JPEG: the compressions whose
# YCbCr data tifffile decodes to RGB.
_JPEG_COMPRESSIONS = frozenset({6, 7, 33007, 34892})
_ALPHA_SAMPLES = frozenset({tifffile.EXTRASAMPLE.ASSOCALPHA, tifffile.EXTRASAMPLE.UNASSALPHA})


@dataclass(frozen=True, slots=True)
class _TiffRasterMetadata:
    """Storage facts of one TIFF series level or physical page.

    ``axes`` and ``shape`` describe the array exposed by ``tifffile`` for this
    level. ``native_chunks`` is the exact selection geometry exposed by its Zarr
    store. ``color`` is the colour model the level declares for its samples
    axis ``S`` (``None`` without one). No semantic axis selection or pyramid
    interpretation is applied.
    """

    shape: tuple[int, ...]
    dtype: np.dtype[np.generic]
    axes: tuple[str, ...]
    native_chunks: tuple[int, ...]
    color: SampleColor | None
    direct_row_axis: int | None = field(default=None, kw_only=True)

    @property
    def row_axis(self) -> int | None:
        """Locate whole rows in storage order, before caller axis interpretation."""
        if self.direct_row_axis is not None:
            return self.direct_row_axis
        return self.axes.index("Y") if "Y" in self.axes else None

    def row_target(self, chunks: Mapping[str, int], axes: Sequence[str] | None = None) -> int | None:
        """Map physical rows to output chunk sizes, leaving rank errors to axis validation."""
        source = self.axes if axes is None else axes
        row = self.row_axis
        if row is None or len(source) != len(self.axes):
            return None
        axis = source[row].lower()
        return chunks.get("c" if axis == "s" else axis)


@dataclass(frozen=True, slots=True)
class TiffPlaneMetadata:
    """Physical source and encoding of a contributing base-level plane."""

    path: Path
    index: int
    orientation: int | None
    compression: int


@dataclass(frozen=True, slots=True)
class TiffLevelMetadata(_TiffRasterMetadata):
    """Storage geometry of a series level in its declared logical dimensions."""

    planes: tuple[TiffPlaneMetadata, ...] = ()


@dataclass(frozen=True, slots=True)
class TiffPageMetadata(_TiffRasterMetadata):
    """Closed storage geometry and selected standard tags from one top-level IFD.

    Empty description or software strings indicate absent or empty text tags.
    Optional numeric tags preserve absence and source values, including exact
    rational components. Min/max sample values are tags 340 and 341.
    """

    index: int
    description: str
    software: str
    x_resolution: tuple[int, int] | None
    y_resolution: tuple[int, int] | None
    resolution_unit: int | None
    x_position: tuple[int, int] | None
    y_position: tuple[int, int] | None
    orientation: int | None
    photometric: int
    samples_per_pixel: int
    min_sample_value: int | float | tuple[int | float, ...] | None
    max_sample_value: int | float | tuple[int | float, ...] | None


@dataclass(frozen=True, slots=True)
class TiffSeriesMetadata:
    """Ordered storage levels for one TIFF image series."""

    levels: tuple[TiffLevelMetadata, ...]


@dataclass(frozen=True, slots=True)
class TiffMetadata:
    """Closed metadata for one logical TIFF source.

    ``ome`` is the complete parsed OME model when OME-XML is present. It exposes
    logical XYZCT sizes, physical sizes and units, channels, planes, acquisition
    metadata, and structured annotations without duplicating a selected subset
    in this package. Callers must treat the owned model as read-only. No open
    TIFF files or Zarr stores escape inspection.
    """

    path: ArtifactFile
    series: tuple[TiffSeriesMetadata, ...]
    ome: OME | None
    pages: tuple[TiffPageMetadata, ...] | None = None
    imagej_labels: tuple[str, ...] | None = None


def _native_chunks(
    tiff: tifffile.TiffFile,
    *,
    series: int,
    level: int,
) -> tuple[int, ...]:
    """Read native chunk sizes from a short-lived store without decoding pixels."""
    # Use the same explicit singleton policy as semantic metadata. Shaped TIFF
    # series retain extra singleton axes in some supported tifffile versions.
    return _store_chunks(tiff.aszarr(series=series, level=level, squeeze=True))


def _store_chunks(store: ZarrTiffStore) -> tuple[int, ...]:
    """Get chunk geometry from a temporary TIFF store and close it on every exit."""
    try:
        array = zarr.open_array(store=store, mode="r")
        return tuple(array.chunks)
    finally:
        store.close()


def _sample_color(image: TiffImage, axes: tuple[str, ...], shape: tuple[int, ...]) -> SampleColor | None:
    """Return the colour model the first page of ``image`` declares for its samples axis ``S``."""
    if "S" not in axes:
        return None
    page = image.keyframe
    extras = tuple(page.extrasamples)
    color: SampleColor | None = None
    if page.photometric == tifffile.PHOTOMETRIC.RGB:
        if not extras:
            color = "rgb"
        elif len(extras) == 1 and extras[0] in _ALPHA_SAMPLES:
            color = "rgba"
    elif (
        page.photometric == tifffile.PHOTOMETRIC.YCBCR
        and page.compression in _JPEG_COMPRESSIONS
        and page.planarconfig == tifffile.PLANARCONFIG.CONTIG
        and not extras
    ):
        color = "rgb"
    # The declaration names the exposed samples axis only if it has one sample per letter.
    if color is None or shape[axes.index("S")] != len(color):
        return None
    return color


def _directory(stored: tifffile.TiffPage | tifffile.TiffFrame | None) -> tifffile.TiffPage:
    """Read each real directory's own tags, including those in linked OME members."""
    if stored is None:
        message = "TIFF series has a missing image plane."
        raise RasterFormatError(message)
    # Only virtual frames have no IFD and share the keyframe's declarations.
    page = stored.keyframe if isinstance(stored, tifffile.TiffFrame) and stored.is_virtual else physical_page(stored)
    if page is None:
        message = f"Virtual TIFF plane {stored.index} has no keyframe."
        raise RasterFormatError(message)
    return page


def _plane_metadata(page: tifffile.TiffPage) -> TiffPlaneMetadata:
    """Read orientation and compression from a physical IFD."""
    source = Path(page.parent.filehandle.path)
    for code in (274, 259):
        if len(page.tags.getall(code) or ()) > 1:
            message = f"TIFF {source} IFD {page.index} needs at most one declaration of tag {code}."
            raise RasterFormatError(message)
    return TiffPlaneMetadata(source, page.index, integer_tag(page, 274), index(page.compression))


def _check_plane(page: tifffile.TiffPage, expected: tifffile.TiffPage, series: int, level: int) -> None:
    """Require one decoded sample and segment layout per OME level, independent of codec."""
    # A keyframe supplies both the decoder grid and the interpretation of each segment.
    # Equal-area tiles of different shapes silently reorder pixels.
    if (
        page.dtype != expected.dtype
        or page.axes != expected.axes
        or page.shaped != expected.shaped
        or page.planarconfig != expected.planarconfig
        or page.chunks != expected.chunks
        or page.chunked != expected.chunked
    ):
        message = (
            f"OME TIFF {page.parent.filehandle.path} series {series} level {level} IFD {page.index} "
            f"has {page.dtype} {page.axes} {page.shaped} planar {page.planarconfig} "
            f"segments {page.chunks} grid {page.chunked}, "
            f"expected {expected.dtype} {expected.axes} {expected.shaped} planar {expected.planarconfig} "
            f"segments {expected.chunks} grid {expected.chunked}."
        )
        raise RasterFormatError(message)


def _level_metadata(  # noqa: PLR0913
    tiff: tifffile.TiffFile,
    level: tifffile.TiffPageSeries,
    *,
    members: ExitStack,
    series_index: int,
    level_index: int,
    include_base_planes: bool = False,
) -> TiffLevelMetadata:
    """Describe a level on the grid that the lazy TIFF decoder will expose.

    Check every OME plane against the shared decoding layout. Retain the
    per-plane details only when requested for level zero. The caller's
    exit stack closes linked files reopened during inspection.
    """
    planes = []
    collect = include_base_planes and level_index == 0
    if tiff.is_ome or collect:
        for stored in level.pages:
            # tifffile closes linked handles after series discovery. Reopen each
            # member once for all its inherited frames, including SubIFDs.
            if isinstance(stored, tifffile.TiffFrame) and not stored.is_virtual and stored.parent.filehandle.closed:
                handle = stored.parent.filehandle
                handle.open()
                members.callback(handle.close)

            page = _directory(stored)
            if tiff.is_ome:
                _check_plane(page, level.keyframe, series_index, level_index)
            if collect:
                planes.append(_plane_metadata(page))

    shape = tuple(level.shape)
    axes = tuple(level.axes)
    native_chunks = _native_chunks(tiff, series=series_index, level=level_index)
    if not shape or any(size <= 0 for size in shape):
        message = f"TIFF series {series_index} level {level_index} has invalid shape {shape}."
        raise RasterFormatError(message)

    # tifffile versions differ in whether series metadata retains shaped-file
    # singleton C/T/Z axes. Match squeeze=True in both metadata and pixel stores,
    # while retaining singleton spatial dimensions.
    dimensions = [(size, axis) for size, axis in zip(shape, axes, strict=True) if size != 1 or axis in ("X", "Y")]
    shape = tuple(size for size, _ in dimensions)
    axes = tuple(axis for _, axis in dimensions)
    if len(native_chunks) != len(shape) or any(size <= 0 for size in native_chunks):
        message = (
            f"TIFF series {series_index} level {level_index} has invalid native "
            f"chunks {native_chunks} for shape {shape}."
        )
        raise RasterFormatError(message)

    return TiffLevelMetadata(
        shape=shape,
        # Canonicalize equivalent NumPy aliases (notably longlong) for Zarr
        # interoperability; dtype.str preserves kind, itemsize, and byte order.
        dtype=np.dtype(level.dtype.str),
        axes=axes,
        native_chunks=native_chunks,
        color=_sample_color(level, axes, shape),
        direct_row_axis=direct_row_axis(tiff, level, shape),
        planes=tuple(planes),
    )


def _page_metadata(tiff: tifffile.TiffFile, page: tifffile.TiffPage) -> TiffPageMetadata:
    """Capture raster storage and optional standard tags for a physical IFD."""
    shape, axes, dtype = page.shape, tuple(page.axes), page.dtype
    if not shape or any(size <= 0 for size in shape) or len(axes) != len(shape) or dtype is None:
        message = f"TIFF IFD {page.index} has invalid raster metadata (shape {shape}, axes {axes}, dtype {dtype})."
        raise RasterFormatError(message)

    native_chunks = _store_chunks(page.aszarr())
    if len(native_chunks) != len(shape) or any(size <= 0 for size in native_chunks):
        message = f"TIFF IFD {page.index} has invalid native chunks {native_chunks} for shape {shape}."
        raise RasterFormatError(message)

    return TiffPageMetadata(
        shape=shape,
        dtype=np.dtype(dtype.str),
        axes=axes,
        native_chunks=native_chunks,
        color=_sample_color(page, axes, shape),
        direct_row_axis=direct_row_axis(tiff, page, shape),
        index=page.index,
        description=page_text(page, 270),
        software=page_text(page, 305),
        x_resolution=rational_tag(page, 282),
        y_resolution=rational_tag(page, 283),
        resolution_unit=integer_tag(page, 296),
        x_position=rational_tag(page, 286),
        y_position=rational_tag(page, 287),
        orientation=integer_tag(page, 274),
        photometric=index(page.photometric),
        samples_per_pixel=page.samplesperpixel,
        min_sample_value=sample_tag(page, 340),
        max_sample_value=sample_tag(page, 341),
    )


def inspect_tiff(
    path: ArtifactFile,
    /,
    *,
    context: ReaderErrorContext,
    include_pages: bool = False,
    include_base_planes: bool = False,
    include_imagej_labels: bool = False,
) -> TiffMetadata:
    """Inspect all TIFF series and levels without decoding raster pixels.

    Parameters
    ----------
    path
        Validated regular file holding a classic TIFF, OME-TIFF, BigTIFF, or
        BTF source. Format bytes, rather than the file-name suffix, determine
        whether the source is a TIFF.
    context
        Reader and artifact identity added to inspection failures.
    include_pages
        Inspect physical top-level IFDs and their selected standard tags in
        file order. Use their indices with :func:`select_page`.
    include_base_planes
        Record orientation and compression for the planes contributing to
        each base level in logical order, including linked OME files.
    include_imagej_labels
        Preserve optional ImageJ Labels from an IJMetadata tag of at most
        16 MiB as a tuple in storage order.

    Returns
    -------
    TiffMetadata
        A closed immutable description suitable for an explicit
        :func:`read_tiff` call.

    Raises
    ------
    RasterFormatError
        If the TIFF signature, OME image mapping, linked files, or storage
        metadata violates the supported contract.
    ReaderFormatError
        If the OME declaration disagrees with the base storage grid or
        tifffile falls back to a series without an OME association.
    OSError
        If the file cannot be read.

    Notes
    -----
    Inspection opens short-lived Zarr stores only to obtain native chunk
    geometry. It never requests a pixel selection or decodes a TIFF segment.
    TIFF page parsing and series discovery can decode metadata in tifffile
    before the opt-in page and ImageJ tag limits are applied.
    Nonspatial singleton axes are omitted explicitly; X and Y remain present
    even when their length is one, independently of TIFF metadata defaults.
    OME spatial dimensions must describe the base level in its storage axes.
    Each physical plane must agree with the level's sample type, sample
    layout, decoded tile or strip shape and segment grid. Linked files may
    use different codecs or byte orders when this contract holds.
    A selected SubIFD level retains its own shape and does not inherit that
    grid directly.
    Failures keep their type and gain a note naming ``context`` and ``path``.
    """
    metadata = inspect_tiff_if_recognized(
        path,
        context=context,
        include_pages=include_pages,
        include_base_planes=include_base_planes,
        include_imagej_labels=include_imagej_labels,
    )
    if metadata is None:
        message = f"File does not contain a classic TIFF or BigTIFF signature: {path}"
        error = RasterFormatError(message)
        add_reader_context(error, context=context, path=path)
        raise error
    return metadata


def inspect_tiff_if_recognized(
    path: ArtifactFile,
    /,
    *,
    context: ReaderErrorContext,
    include_pages: bool = False,
    include_base_planes: bool = False,
    include_imagej_labels: bool = False,
) -> TiffMetadata | None:
    """Inspect a TIFF by content. Return None for other signatures and propagate failures of recognized TIFFs."""
    try:
        if not has_tiff_signature(path):
            return None
        return _inspect(
            path,
            context=context,
            include_pages=include_pages,
            include_base_planes=include_base_planes,
            include_imagej_labels=include_imagej_labels,
        )
    except (OSError, ValueError, struct.error) as error:
        add_reader_context(error, context=context, path=path)
        raise


def _inspect(
    path: ArtifactFile,
    *,
    context: ReaderErrorContext,
    include_pages: bool,
    include_base_planes: bool,
    include_imagej_labels: bool,
) -> TiffMetadata:
    """Inspect the TIFF and its linked members without decoding pixels.

    Validate OME file references before discovering series. Then check
    the declared dimensions against each series' base grid. All file handles
    close before the returned metadata can enter a lazy task.
    """
    with tifffile.TiffFile(path) as tiff, ExitStack() as members:
        ome = parse_ome_xml(path, tiff.ome_metadata)
        if ome is not None:
            validate_ome_mappings(path, tiff, ome)
            if len(ome.images) != len(tiff.series):
                message = (
                    f"OME metadata declares {len(ome.images)} images, "
                    f"but tifffile discovered {len(tiff.series)} image series."
                )
                raise RasterFormatError(message)

        series_metadata: list[TiffSeriesMetadata] = []
        for series_index, series in enumerate(tiff.series):
            levels = tuple(
                _level_metadata(
                    tiff,
                    level,
                    members=members,
                    series_index=series_index,
                    level_index=level_index,
                    include_base_planes=include_base_planes,
                )
                for level_index, level in enumerate(series.levels)
            )

            if ome is not None:
                base = levels[0]
                validate_ome_grid(
                    ome.images[series_index].pixels,
                    dict(zip(base.axes, base.shape, strict=True)),
                    context=context,
                    path=path,
                )

                # tifffile falls back to generic series when it rejects the OME
                # mapping. Equal series counts alone do not prove association.
                if series.kind != "ome":
                    raise ReaderFormatError(
                        context=context,
                        path=path,
                        found=f"OME image {series_index} backed by a {series.kind!r} fallback series",
                        expected="an OME image mapped to its declared TIFF planes",
                    )

            series_metadata.append(TiffSeriesMetadata(levels=levels))

        pages = tuple(_page_metadata(tiff, physical_page(page)) for page in tiff.pages) if include_pages else None
        labels = imagej_labels(tiff) if include_imagej_labels else None

    return TiffMetadata(
        path=path,
        series=tuple(series_metadata),
        ome=ome,
        pages=pages,
        imagej_labels=labels,
    )
