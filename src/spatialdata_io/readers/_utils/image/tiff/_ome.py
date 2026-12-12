"""Validate OME declarations, file identity and image-to-IFD mappings.

Only the entry document supplies channel and plane assignments. A linked
member can contain partial metadata referencing a separate XML companion.

References
----------
https://ome-model.readthedocs.io/en/stable/ome-tiff/specification.html
https://www.openmicroscopy.org/Schemas/OME/2016-06/ome.xsd
"""

from __future__ import annotations

import re
from operator import itemgetter
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

import tifffile
from ome_types import from_xml

from spatialdata_io.readers._utils.errors import RasterFormatError, ReaderFormatError

if TYPE_CHECKING:
    from pathlib import Path

    from ome_types import OME
    from ome_types._conversion import AnyElementTree
    from ome_types.model import Pixels, TiffData

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


_TIFF_SIGNATURES = frozenset({b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"})


# OME 2016-06 ChannelID and ChannelIDKey apply to declarations across images.
_CHANNEL_ID = re.compile(r"(?:urn:lsid:[\w.-]+\.[\w.-]+:)?Channel:\S+")


def has_tiff_signature(path: Path) -> bool:
    """Recognize the byte-order and version signature without relying on the filename."""
    with path.open("rb") as stream:
        return stream.read(4) in _TIFF_SIGNATURES


def _validate_channel_ids(tree: AnyElementTree) -> AnyElementTree:
    """Check normalized declarations before ome-types replaces missing or malformed IDs."""
    seen: set[str] = set()
    for channel in tree.findall(
        "ome:Image/ome:Pixels/ome:Channel", {"ome": "http://www.openmicroscopy.org/Schemas/OME/2016-06"}
    ):
        identifier = channel.get("ID")
        if not identifier or not _CHANNEL_ID.fullmatch(identifier):
            message = f"Expected an explicit OME Channel ID, found {identifier!r}."
            raise RasterFormatError(message)
        if identifier in seen:
            message = f"Duplicate OME Channel ID {identifier!r}."
            raise RasterFormatError(message)
        seen.add(identifier)
    return tree


def parse_ome_xml(path: Path, ome_xml: str | None) -> OME | None:
    """Parse optional OME metadata and attach source context to malformed XML."""
    if ome_xml is None:
        return None
    try:
        return from_xml(ome_xml, validate=False, transformations=(_validate_channel_ids,))
    except RasterFormatError:
        raise
    except Exception as error:
        message = f"Cannot parse OME metadata from TIFF source: {path}"
        raise RasterFormatError(message) from error


def _member_uuid(path: Path, xml: str | None) -> str | None:
    """Check only the member root. BinaryOnly's UUID identifies its companion."""
    if xml is None:
        return None
    if "<!DOCTYPE" in xml:
        message = f"Unsupported XML document type declaration in OME member {path}."
        raise RasterFormatError(message)
    try:
        root = ET.fromstring(xml)  # noqa: S314 - Reject DTDs before parsing linked metadata.
    except ET.ParseError as error:
        message = f"Cannot parse OME member metadata from {path}."
        raise RasterFormatError(message) from error
    return root.get("UUID")


def _require_linked_tiff(path: Path) -> None:
    """Check each external OME source before tifffile can follow the reference."""
    if not path.is_file():
        message = f"OME metadata references a non-file TIFF source: {path}"
        raise RasterFormatError(message)
    if not has_tiff_signature(path):
        message = f"Linked OME source does not have a TIFF signature: {path}"
        raise RasterFormatError(message)


def _logical_plane_range(pixels: Pixels, block: TiffData) -> tuple[int, int]:
    """Return the first logical plane and total planes in OME dimension order."""
    samples = (pixels.channels[0].samples_per_pixel or 1) if pixels.channels else 1
    dimensions = {
        "Z": (pixels.size_z, block.first_z),
        "C": (pixels.size_c // samples, block.first_c),
        "T": (pixels.size_t, block.first_t),
    }
    stride, offset = 1, 0
    for axis in pixels.dimension_order.value[2:]:
        extent, first = dimensions[axis]
        if first >= extent:
            message = f"OME First{axis}={first} is outside the {extent} logical {axis} planes in {pixels.id}."
            raise RasterFormatError(message)
        offset += first * stride
        stride *= extent
    return offset, stride


def _member_planes(path: Path, block: TiffData, members: dict[Path, tuple[int, str | None]]) -> int:
    """Count IFDs once and bind each file to a single declared or referenced UUID."""
    expected = block.uuid.value.strip() if block.uuid is not None else None
    if path not in members:
        _require_linked_tiff(path)
        with tifffile.TiffFile(path) as other:
            uuid = _member_uuid(path, other.ome_metadata)
            members[path] = len(other.pages), uuid
    count, observed = members[path]
    if observed is None and expected is not None:
        members[path] = count, expected
    elif expected is not None and observed != expected:
        message = f"OME member {path} has UUID {observed}, expected {expected}."
        raise RasterFormatError(message)
    return count


def validate_ome_mappings(root: Path, tiff: tifffile.TiffFile, ome: OME) -> None:
    """Check linked files and the mapping between logical planes and physical IFDs.

    A single block only needs file and range checks. For multiple blocks,
    permit overlaps only if both directions of the mapping agree. Keep the
    runs as intervals so large plane counts do not require one entry per plane.
    """
    root = root.resolve()
    paths_by_uuid: dict[str, Path] = {}
    members: dict[Path, tuple[int, str | None]] = {root: (len(tiff.pages), ome.uuid)}
    physical: dict[Path, list[tuple[int, int, tuple[int, int]]]] = {}
    logical: dict[int, list[tuple[int, int, tuple[Path, int]]]] = {}

    for image_number, image in enumerate(ome.images):
        for block in image.pixels.tiff_data_blocks:
            linked = _tiff_data_path(root, ome, block, paths_by_uuid)
            count = block.plane_count
            if count == 0:
                # tifffile interprets zero as an omitted count and would expose undeclared pixels.
                message = f"OME image {image_number} declares PlaneCount=0 for {linked}."
                raise RasterFormatError(message)

            start, total = _logical_plane_range(image.pixels, block)
            file_planes = _member_planes(linked, block, members)
            if count is None:
                count = 1 if "ifd" in block.model_fields_set else file_planes
            used = min(count, total - start)
            if block.ifd + used > file_planes:
                message = (
                    f"OME image {image_number} needs IFD {block.ifd + used - 1} in {linked}, "
                    f"with only {file_planes} IFDs."
                )
                raise RasterFormatError(message)

            if len(ome.images) == 1 and len(image.pixels.tiff_data_blocks) == 1:
                continue

            # Within a block the IFD and the logical plane increase together.
            # Equal offsets and owners give identical assignments over an overlap.
            delta = start - block.ifd
            physical.setdefault(linked, []).append((block.ifd, block.ifd + used, (image_number, delta)))
            logical.setdefault(image_number, []).append((start, start + used, (linked, delta)))

    _require_unique_planes(physical, logical)


def _require_unique_planes(
    physical: dict[Path, list[tuple[int, int, tuple[int, int]]]],
    logical: dict[int, list[tuple[int, int, tuple[Path, int]]]],
) -> None:
    """Require both directions of the OME image-plane to file-IFD mapping to be unambiguous."""
    for path, runs in physical.items():
        if (ifd := _first_conflict(runs)) is not None:
            message = f"OME mapping reuses TIFF IFD {ifd} in {path} for different image planes."
            raise RasterFormatError(message)
    for number, plane_runs in logical.items():
        if (plane := _first_conflict(plane_runs)) is not None:
            message = f"OME image {number} assigns logical plane {plane} to different TIFF IFDs."
            raise RasterFormatError(message)


def _first_conflict[Owner](runs: list[tuple[int, int, Owner]]) -> int | None:
    """Locate the first overlapping half-open interval with a different plane mapping."""
    end = 0
    previous: Owner | None = None
    runs.sort(key=itemgetter(0))
    for start, stop, owner in runs:
        if start < end and owner != previous:
            return start
        previous, end = owner, max(stop, end)
    return None


def _tiff_data_path(root: Path, ome: OME, block: TiffData, paths_by_uuid: dict[str, Path]) -> Path:
    """Return the TIFF file that stores one OME ``TiffData`` block.

    A block without a file reference, or whose UUID is the document's own UUID,
    is stored in the inspected file. Renamed single-file OME-TIFFs keep their
    original ``FileName`` beside their own UUID, and tifffile resolves such
    references by UUID, as the OME-TIFF specification intends.
    """
    if block.uuid is None or block.uuid.value.strip() == ome.uuid:
        return root
    uuid = block.uuid.value.strip()
    known = paths_by_uuid.get(uuid)
    if block.uuid.file_name is None:
        if known is None:
            message = f"OME reference to UUID {uuid} needs a FileName on its first external reference."
            raise RasterFormatError(message)
        return known
    # tifffile opens linked files beside the source's real path, so a symlinked
    # source is checked where tifffile reads instead of zero-filling missing data.
    directory = root.parent
    linked = (directory / block.uuid.file_name).resolve()
    if not linked.is_relative_to(directory):
        message = (
            f"OME metadata reference escapes the TIFF source directory {directory}: "
            f"{block.uuid.file_name!r} resolves to {linked}."
        )
        raise RasterFormatError(message)
    if known is not None and linked != known:
        message = f"OME UUID {uuid} has conflicting file names resolving to {known} and {linked}."
        raise RasterFormatError(message)
    paths_by_uuid[uuid] = linked
    return linked


def validate_ome_grid(
    pixels: Pixels,
    stored: dict[str, int],
    *,
    context: ReaderErrorContext,
    path: ArtifactFile,
) -> None:
    """Verify the OME base grid in named storage axes."""
    for axis, declared in (("X", pixels.size_x), ("Y", pixels.size_y), ("Z", pixels.size_z)):
        # Inspection keeps singleton X/Y axes and omits singleton Z.
        actual = stored.get(axis, 1 if axis == "Z" else None)
        if actual != declared:
            raise ReaderFormatError(
                context=context,
                path=path,
                found=f"OME {axis} dimension {declared} disagrees with its base raster (storage size {actual})",
                expected="matching source and OME spatial dimensions",
            )
