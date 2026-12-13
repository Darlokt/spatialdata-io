"""Inspect selected native grids in the Pyxa OME-NGFF 0.5 mosaic.

Read the bounded group JSON once and inspect each selected array header
once, even when image and labels share a level. The Zarr v3 group can be
unpacked, at the root of a stored-member ZIP, or beneath one ``.ome.zarr/``
wrapper. The supported axes are TCZYX with one time point. Image selection
also validates unsigned sample dtype and ordered OMERO channel names.

Each level declares its own scale and translation. Convert both to
micrometres using each spatial axis's NGFF unit.
For this profile the reader interprets translation as the physical centre
of voxel zero and assumes micrometres for omitted spatial units, as in the
public crops. SpatialData's first centre is at intrinsic coordinate 0.5,
so the transform applies the converted scale followed by ``translation - scale / 2``.

The returned grids contain paths and validated metadata. Directory files
and ZIP archives are closed before return. Inspecting a grid never reads
array samples.

References
----------
https://ngff.openmicroscopy.org/0.5/#axes-md
https://huggingface.co/datasets/Stellaromics/demo/blob/4f1fae7db120a0f8f98fa4173832740e3213e148/scripts/make_xsmall.py
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PureWindowsPath
from typing import TYPE_CHECKING, cast
from zipfile import ZIP_STORED, BadZipFile, ZipFile

import numpy as np
from zarr.core.metadata import ArrayV3Metadata

from spatialdata_io.experimental.pyxa._transforms import MosaicGrid
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError, add_reader_context, warn_user
from spatialdata_io.readers._utils.image.units import NGFF_LENGTHS_UM, length_um
from spatialdata_io.readers._utils.image.zarr import ZarrArraySource
from spatialdata_io.readers._utils.metadata.json import parse_json_object
from spatialdata_io.readers._utils.paths.artifacts import DatasetRoot

if TYPE_CHECKING:
    from fractions import Fraction
    from pathlib import Path

    from zarr.core.common import JSON

    from spatialdata_io.experimental.pyxa._layout import MosaicSource

MOSAIC_CONTEXT = ReaderErrorContext("pyxa", "mosaic")
_ARRAY_AXES = "tczyx"
_ZARR_FORMAT = 3
_MAX_JSON = 1024 * 1024


@dataclass(frozen=True, slots=True)
class MosaicGrids:
    """The separately requested image and label grids from one store."""

    image: MosaicGrid | None
    labels: MosaicGrid | None
    assumed_um_axes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _Level:
    """NGFF array key, ZYX voxel spacing and voxel-zero centre in micrometres."""

    key: str
    spacing: tuple[float, float, float]
    origin: tuple[float, float, float]


def _invalid(path: Path, expected: str, found: str) -> ReaderFormatError:
    """Bind a mosaic metadata violation to its source store."""
    return ReaderFormatError(context=MOSAIC_CONTEXT, path=path, expected=expected, found=found)


def _spatial_factors(axes: object, path: Path) -> tuple[tuple[Fraction, Fraction, Fraction], tuple[str, ...]]:
    """Validate TCZYX order and resolve the three NGFF spatial units once per mosaic."""
    expected = "t,c,z,y,x axes with time, channel and three space dimensions"
    if not isinstance(axes, list) or len(axes) != len(_ARRAY_AXES):
        raise _invalid(path, expected, repr(axes))

    missing = []
    factors = []
    kinds = ("time", "channel", "space", "space", "space")
    for axis, name, kind in zip(axes, _ARRAY_AXES, kinds, strict=True):
        if not isinstance(axis, dict) or axis.get("name") != name or axis.get("type") != kind:
            raise _invalid(path, expected, repr(axes))
        if kind == "space":
            if "unit" not in axis:
                missing.append(name)
            unit = axis.get("unit", "micrometer")
            if not isinstance(unit, str) or unit not in NGFF_LENGTHS_UM:
                raise _invalid(path, f"an NGFF 0.5 spatial unit on axis {name}", repr(unit))
            factors.append(NGFF_LENGTHS_UM[unit])

    z, y, x = factors
    return (z, y, x), tuple(missing)


def _vector(
    value: object, path: Path, factors: tuple[Fraction, Fraction, Fraction], *, scale: bool
) -> tuple[float, float, float]:
    """Check neutral T and C entries and return ZYX spacing or origin in micrometres."""
    neutral = 1 if scale else 0
    if not (
        isinstance(value, list)
        and len(value) == len(_ARRAY_AXES)
        and value[:2] == [neutral, neutral]
        and all(type(v) in (float, int) for v in value)
        and (not scale or all(v > 0 for v in value))
    ):
        raise _invalid(path, "a TCZYX numeric transform with neutral time/channel and positive scale", repr(value))
    try:
        z, y, x = (length_um(v, factor) for v, factor in zip(value[2:], factors, strict=True))
    except (ValueError, OverflowError) as error:
        raise _invalid(path, "a spatial transform representable in micrometres", repr(value)) from error
    return z, y, x


def _channel_names(omero: object, path: Path) -> tuple[str, ...]:
    """Return unique OMERO channel labels in the declared image order."""
    records = omero.get("channels") if isinstance(omero, dict) else None
    if isinstance(records, list) and records:
        names = tuple(record.get("label") if isinstance(record, dict) else None for record in records)
        if all(isinstance(name, str) and name.strip() for name in names) and len(set(names)) == len(names):
            # The check above narrows every item to a nonempty string.
            return cast("tuple[str, ...]", names)
    raise _invalid(path, "unique nonempty OMERO channel labels", "invalid or missing channel metadata")


def _select(
    metadata: dict[str, object], selected: MosaicSource
) -> tuple[dict[int, _Level], tuple[str, ...], tuple[str, ...]]:
    """Validate the NGFF profile and bind just the requested native levels.

    Require TCZYX order and level-specific registration. Image and label
    selections can share a level. Only a requested image needs channel
    labels, since segmentation sampling uses just the spatial grid.
    """
    attributes = metadata.get("attributes")
    ome = attributes.get("ome") if isinstance(attributes, dict) else None
    if (
        metadata.get("node_type") != "group"
        or metadata.get("zarr_format") != _ZARR_FORMAT
        or not isinstance(ome, dict)
        or ome.get("version") != "0.5"
    ):
        raise _invalid(selected.path, "one NGFF 0.5 multiscale image in a Zarr v3 group", "incompatible metadata")

    match ome:
        case {"multiscales": [dict() as multiscale]}:
            pass
        case _:
            raise _invalid(selected.path, "one multiscale record", "incompatible image profile")

    factors, assumed = _spatial_factors(multiscale.get("axes"), selected.path)
    if "coordinateTransformations" in multiscale:
        raise _invalid(
            selected.path, "registration at each stored level", "additional multiscale coordinate transformations"
        )

    datasets = multiscale.get("datasets")
    if not isinstance(datasets, list):
        raise _invalid(selected.path, "a list of native mosaic levels", "missing level list")

    levels: dict[int, _Level] = {}
    for option, index in (("image_level", selected.image_level), ("label_level", selected.label_level)):
        if index is None or index in levels:
            continue
        if index >= len(datasets):
            raise _invalid(selected.path, f"an entry for native {option} {index}", "missing level")
        levels[index] = _level(datasets[index], selected.path, factors)

    channels = _channel_names(ome.get("omero"), selected.path) if selected.image_level is not None else ()
    return levels, channels, assumed


def _level(entry: object, path: Path, factors: tuple[Fraction, Fraction, Fraction]) -> _Level:
    """Parse one contained array key and its ordered scale and translation."""
    if isinstance(entry, dict):
        match entry:
            case {
                "path": str(key),
                "coordinateTransformations": [
                    {"type": "scale", "scale": scale},
                    {"type": "translation", "translation": translation},
                ],
            }:
                if (
                    PureWindowsPath(key).drive
                    or "\x00" in key
                    or "\\" in key
                    or any(part in {"", ".", ".."} for part in key.split("/"))
                ):
                    raise _invalid(path, "a relative array key inside the mosaic", repr(key))
                return _Level(
                    key, _vector(scale, path, factors, scale=True), _vector(translation, path, factors, scale=False)
                )
    raise _invalid(path, "a level with an array path, scale then translation", "unsupported level metadata")


def _json(raw: bytes, path: Path) -> dict[str, object]:
    """Decode one bounded UTF-8 Zarr metadata object using the strict JSON grammar."""
    if len(raw) > _MAX_JSON:
        raise _invalid(path, "at most 1 MiB per Zarr metadata object", "oversized metadata")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise _invalid(path, "UTF-8 Zarr metadata", "invalid encoding") from error
    return parse_json_object(text, context=MOSAIC_CONTEXT, path=path)


def _zip_grids(archive: ZipFile, selected: MosaicSource) -> MosaicGrids:
    """Require unique, unencrypted, stored ZIP members for selected headers and image data.

    Image chunks and shards need direct range access. For a label-only
    level the array header is sufficient. Keep the optional group wrapper
    in each array path so deferred reads address the same members.
    """
    roots = [
        p
        for p in archive.namelist()
        if p == "zarr.json" or (p.count("/") == 1 and p.endswith(".ome.zarr/zarr.json") and not p.startswith("__"))
    ]
    if len(roots) != 1:
        raise _invalid(selected.path, "one root or wrapped .ome.zarr group", repr(roots))
    root = roots[0]

    info = archive.getinfo(root)
    if info.compress_type != ZIP_STORED or info.flag_bits & 1:
        raise _invalid(selected.path, "stored and unencrypted group metadata", root)
    if info.file_size > _MAX_JSON:
        raise _invalid(selected.path, "at most 1 MiB of group metadata", "oversized ZIP member")

    levels, channels, assumed = _select(_json(archive.read(root), selected.path), selected)
    wrapper = root.removesuffix("zarr.json")
    keys = dict.fromkeys(level.key for level in levels.values())

    # Range reads within a selected array require uncompressed, unencrypted
    # ZIP members with unambiguous names, including its chunks and shards.
    headers = {f"{wrapper}{key}/zarr.json" for key in keys}
    pixels = f"{wrapper}{levels[selected.image_level].key}/" if selected.image_level is not None else None
    seen: set[str] = set()
    for member in archive.infolist():
        if member.filename in headers or (pixels is not None and member.filename.startswith(pixels)):
            if member.filename in seen or member.compress_type != ZIP_STORED or member.flag_bits & 1:
                raise _invalid(selected.path, "unique, stored and unencrypted selected ZIP members", member.filename)
            seen.add(member.filename)

    arrays: dict[str, ZarrArraySource] = {}
    for key in keys:
        internal = wrapper + key
        leaf = f"{internal}/zarr.json"
        if leaf not in seen or archive.getinfo(leaf).file_size > _MAX_JSON:
            raise _invalid(selected.path, "a selected array with at most 1 MiB metadata", leaf)
        arrays[key] = _array_source(selected, internal, _json(archive.read(leaf), selected.path))

    return _grids(selected, arrays, levels, channels, assumed)


def _directory_grids(selected: MosaicSource, root: DatasetRoot) -> MosaicGrids:
    """Inspect selected grids in an unpacked store, validating each metadata path."""

    def header_at(key: str) -> dict[str, object]:
        """Open and read one contained metadata file up to the inspection limit."""
        file = root.file(key, context=MOSAIC_CONTEXT)
        with file.open("rb") as stream:
            return _json(stream.read(_MAX_JSON + 1), file)

    levels, channels, assumed = _select(header_at("zarr.json"), selected)
    arrays = {
        key: _array_source(selected, key, header_at(f"{key}/zarr.json"))
        for key in dict.fromkeys(level.key for level in levels.values())
    }

    return _grids(selected, arrays, levels, channels, assumed)


def _grids(
    selected: MosaicSource,
    arrays: dict[str, ZarrArraySource],
    levels: dict[int, _Level],
    channels: tuple[str, ...],
    assumed: tuple[str, ...],
) -> MosaicGrids:
    """Register each level, reusing shared array declarations."""
    grids = {
        index: _grid(arrays[level.key], level, selected.path, channels if index == selected.image_level else ())
        for index, level in levels.items()
    }

    return MosaicGrids(
        grids[selected.image_level] if selected.image_level is not None else None,
        grids[selected.label_level] if selected.label_level is not None else None,
        assumed,
    )


def _array_source(selected: MosaicSource, key: str, header: dict[str, object]) -> ZarrArraySource:
    """Record inspected storage metadata for a nonempty TCZYX array with singleton time."""
    shape = header.get("shape")
    if (
        not isinstance(shape, list)
        or len(shape) != len(_ARRAY_AXES)
        or any(type(n) is not int or n <= 0 for n in shape)
        or shape[0] != 1
    ):
        raise _invalid(selected.path, "a nonempty TCZYX volume with singleton time", repr(shape))
    if header.get("dimension_names") != list(_ARRAY_AXES):
        raise _invalid(selected.path, "an array with TCZYX dimension_names", key)
    try:
        # The strict JSON decoder returns only recursive JSON values.
        array = ArrayV3Metadata.from_dict(cast("dict[str, JSON]", header))
        chunks = array.chunks
        dtype = array.data_type.to_native_dtype()
    except (ValueError, KeyError, TypeError, NotImplementedError) as error:
        raise _invalid(selected.path, "a valid regular Zarr v3 array", f"{key}: {error}") from error

    return ZarrArraySource(
        selected.store,
        key,
        _ZARR_FORMAT,
        array.shape,
        chunks,
        dtype,
    )


def _grid(array: ZarrArraySource, level: _Level, path: Path, channels: tuple[str, ...]) -> MosaicGrid:
    """Validate physical extents and attach channel metadata for a requested image grid."""
    if channels:
        if len(channels) != array.shape[1]:
            raise _invalid(path, f"{array.shape[1]} OMERO channel labels for {array.key}", f"{len(channels)} labels")
        if array.dtype.kind != "u":
            raise _invalid(path, f"unsigned integer mosaic intensities at {array.key}", str(array.dtype))

    # Both the physical outer edges and the intrinsic-to-global transform must be representable.
    with np.errstate(over="ignore", invalid="ignore"):
        spacing = np.asarray(level.spacing)
        lower = np.asarray(level.origin) - 0.5 * spacing
        upper = lower + np.asarray(array.shape[2:]) * spacing
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise _invalid(path, "finite physical mosaic extents in micrometres", "overflowed registered grid")
    return MosaicGrid(array, level.spacing, level.origin, channels)


def inspect_mosaic(selected: MosaicSource) -> MosaicGrids:
    """Inspect both selected grids with no reads of pixels or unselected array headers.

    A shared image and label level needs one array inspection. Return
    only the metadata and validated paths needed after the archive closes.
    """
    try:
        if isinstance(selected.store, DatasetRoot):
            grids = _directory_grids(selected, selected.store)
        else:
            with ZipFile(selected.store) as archive:
                grids = _zip_grids(archive, selected)
    except BadZipFile as error:
        raise _invalid(selected.path, "a readable mosaic ZIP", str(error)) from error
    except OSError as error:
        add_reader_context(error, context=MOSAIC_CONTEXT, path=selected.path)
        raise

    if grids.assumed_um_axes:
        warn_user(
            f"pyxa: missing mosaic units for axes {', '.join(grids.assumed_um_axes)}. "
            "Assuming micrometres following the Stellaromics crop convention. "
            "Verify these units before using global coordinates or derived labels."
        )
    return grids
