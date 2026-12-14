"""Read contiguous TIFF rows and check uncompressed strips before decoding.

A YX plane, or a YXS plane with interleaved samples, can expose whole rows
as consecutive bytes. The storage checks establish a local, in-file extent
and require the bytes to be in final pixel order. For a series, the selected
plane may have its own physical directory or share an ImageJ pixel run with
other planes. The latter requires a verified extent for the whole stack.

The Dask task owns the open TIFF. For an eligible selection, one seek and
read returns the selected rows in native byte order. Ineligible selections
fall back to the TIFF decoder. For ordinary byte-aligned strips, check
the selected payload lengths before the decoder can fill missing pixels.
"""

from __future__ import annotations

from math import prod
from typing import TYPE_CHECKING

import numpy as np
import tifffile

if TYPE_CHECKING:
    from numpy.typing import NDArray

type TiffImage = tifffile.TiffPage | tifffile.TiffPageSeries


def physical_page(page: tifffile.TiffPage | tifffile.TiffFrame) -> tifffile.TiffPage:
    """Read a full IFD when tifffile cached only a frame with inherited tags."""
    if isinstance(page, tifffile.TiffPage):
        return page
    # A linked OME member may have been closed after series discovery.
    handle = page.parent.filehandle
    if handle.closed:
        with handle:
            handle.open()
            return page.aspage()
    return page.aspage()


def _strip_page(image: TiffImage, shape: tuple[int, ...], selection: tuple[slice, ...]) -> tifffile.TiffPage | None:
    """Resolve the physical directory for a native strip task addressing one page."""
    if isinstance(image, tifffile.TiffPage):
        return image

    prefix = shape[: -image.keyframe.ndim]
    if len(image) != prod(prefix):
        return None
    index = int(np.ravel_multi_index(tuple(part.start for part in selection[: len(prefix)]), prefix))
    stored = image[index]
    if stored is None or (isinstance(stored, tifffile.TiffFrame) and stored.is_virtual):
        return None

    # A TiffFrame can inherit byte counts from the first page even when
    # its own directory declares a shorter strip.
    return physical_page(stored)


def check_strip_sizes(image: TiffImage, shape: tuple[int, ...], selection: tuple[slice, ...]) -> None:
    """Reject short uncompressed strips before tifffile can pad the decoded rows.

    Only check the strips in the requested band. Packed, subsampled and
    compressed storage cannot be sized from the decoded NumPy dtype.
    """
    keyframe = image.keyframe
    if keyframe.is_tiled or keyframe.compression != tifffile.COMPRESSION.NONE:
        return
    page = _strip_page(image, shape, selection)
    if (
        page is None
        or page.is_tiled
        or page.compression != tifffile.COMPRESSION.NONE
        or page.axes not in {"YX", "YXS", "SYX"}
        or shape[-page.ndim :] != page.shape
        or page.dtype is None
        or page.bitspersample != page.dtype.itemsize * 8
        or page.is_subsampled
    ):
        return

    pixels = selection[-page.ndim :]
    rows = pixels[page.axes.index("Y")]
    height = page.rowsperstrip
    samples = page.samplesperpixel if page.axes == "YXS" else 1
    row_bytes = page.imagewidth * samples * page.dtype.itemsize
    # Separate samples each have a full sequence of strips in the same IFD.
    base = pixels[0].start * ((page.imagelength + height - 1) // height) if page.axes == "SYX" else 0
    file_size = page.parent.filehandle.size
    for band in range(rows.start // height, (rows.stop - 1) // height + 1):
        strip = base + band
        offset, count = page.dataoffsets[strip], page.databytecounts[strip]
        if offset == 0 and count == 0:
            # An explicitly absent sparse strip has a defined fill value.
            continue
        required = min(height, page.imagelength - band * height) * row_bytes
        if count < required or offset + required > file_size:
            message = (
                f"corrupted strip {strip} of IFD {page.index} declares {count} bytes at offset {offset}, "
                f"expected at least {required} bytes within a file of size {file_size}."
            )
            raise tifffile.TiffFileError(message)


def _page_row_offset(
    tiff: tifffile.TiffFile, stored: tifffile.TiffPage | tifffile.TiffFrame | None, expected: tifffile.TiffPage
) -> int | None:
    """Locate an in-file contiguous pixel run compatible with the expected plane."""
    if stored is None or stored.parent is not tiff or (isinstance(stored, tifffile.TiffFrame) and stored.is_virtual):
        return None
    page = physical_page(stored)
    if (
        page.axes in {"YX", "YXS"}
        and page.axes == expected.axes
        and page.shape == expected.shape
        and page.dtype is not None
        and page.dtype == expected.dtype
        and page.is_final
        and page.dataoffsets[0] > 0
        and sum(page.databytecounts) == page.nbytes
        and page.dataoffsets[0] + page.nbytes <= tiff.filehandle.size
    ):
        return page.dataoffsets[0]
    return None


def _imagej_stack_offset(tiff: tifffile.TiffFile, level: tifffile.TiffPageSeries) -> int | None:
    """Check an ImageJ run with all its pixels stored before any subsequent IFD."""
    if level.kind != "imagej" or (offset := _page_row_offset(tiff, level[0], level.keyframe)) is None:
        return None
    end = offset + level.nbytes
    if end > tiff.filehandle.size or (tiff.pages.is_multipage and end > tiff.pages[1].offset):
        return None
    return offset


def direct_row_axis(tiff: tifffile.TiffFile, image: TiffImage, shape: tuple[int, ...]) -> int | None:
    """Locate the physical row axis when its tasks can bypass strip decoding."""
    page = image.keyframe
    if page.axes not in {"YX", "YXS"} or not page.is_final or shape[-page.ndim :] != page.shape:
        return None

    row_axis = len(shape) - page.ndim
    if isinstance(image, tifffile.TiffPage):
        eligible = _page_row_offset(tiff, image, page) is not None
    elif image.transform is not None or image.dtype != page.dtype:
        return None
    elif row_axis == 0:
        eligible = len(image) == 1 and _page_row_offset(tiff, image[0], page) is not None
    else:
        # Ordinary multi-page files with several strips per plane retain the
        # native strip grid. Splitting strips requires direct access to every plane.
        if page.is_tiled or len(page.dataoffsets) != 1:
            return None
        eligible = _imagej_stack_offset(tiff, image) is not None or (
            len(image) == prod(shape[:row_axis])
            and all(_page_row_offset(tiff, stored, page) is not None for stored in image)
        )
    return row_axis if eligible else None


def read_contiguous_rows(
    tiff: tifffile.TiffFile,
    image: TiffImage,
    shape: tuple[int, ...],
    selection: tuple[slice, ...],
) -> NDArray[np.generic] | None:
    """Read a band of whole rows from one uncompressed plane in a single file read.

    A TIFF writer can store each row as its own strip or an entire plane as a
    single strip. When the selected rows occupy consecutive bytes in file
    order, a single seek and read avoids per-strip Zarr decoding and can read
    just part of a large strip. ImageJ stacks can store several such planes
    under one physical IFD. Resolve the selected plane before seeking.

    The caller owns the open TIFF. Return an independent native-endian array,
    or ``None`` when the selection requires the ordinary TIFF decoder.
    """
    page = image.keyframe
    if page.dtype is None or shape[-page.ndim :] != page.shape:
        return None
    row_axis = len(shape) - page.ndim
    if any(part.stop - part.start != 1 for part in selection[:row_axis]) or any(
        (part.start, part.stop) != (0, size)
        for part, size in zip(selection[row_axis + 1 :], page.shape[1:], strict=True)
    ):
        return None
    if isinstance(image, tifffile.TiffPage):
        offset = _page_row_offset(tiff, image, page)
    else:
        if image.transform is not None or image.dtype != page.dtype:
            return None
        plane = int(np.ravel_multi_index(tuple(part.start for part in selection[:row_axis]), shape[:row_axis]))
        stack_offset = _imagej_stack_offset(tiff, image) if row_axis else None
        offset = (
            _page_row_offset(tiff, image[plane], page) if stack_offset is None else stack_offset + plane * page.nbytes
        )
    if offset is None:
        return None

    rows = selection[row_axis]
    row_items = prod(page.shape[1:])
    # FileHandle.read_array interprets file order and returns native byte order.
    dtype = np.dtype(tiff.byteorder + page.dtype.char)
    tiff.filehandle.seek(offset + rows.start * row_items * dtype.itemsize)
    data = tiff.filehandle.read_array(dtype, count=(rows.stop - rows.start) * row_items)
    return data.reshape(tuple(part.stop - part.start for part in selection))
