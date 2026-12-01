"""Read registered native levels of the Pyxa OME-NGFF 0.5 DAPI mosaic.

The local Zarr v3 group may be unpacked, at the root of a stored-member ZIP,
or beneath a single ``.ome.zarr/`` wrapper. Read the bounded group JSON once
and inspect each selected array once, even when image and labels share a
level. The supported profile declares TCZYX, uint8 samples, one DAPI channel
and one time point. The image drops T and preserves the stored CZYX logical
chunks, including inner chunks of sharded arrays.

Each level declares its own scale and translation in ZYX micrometres. The
vendor interprets translation as the physical centre of voxel zero, including
in the cropped exports whose axis units are implicit. SpatialData's first
centre is at intrinsic coordinate 0.5, so apply the stored scale followed by
``translation - scale / 2``. Odd-sized levels and independently shifted crop
origins make the registration impossible to reconstruct from shape ratios.

Only paths and inspected array metadata reach the lazy graph. The shared
Zarr raster reader reopens the store for each requested chunk. The label
grid supplies calibration and shape, with no reads of mosaic samples.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PureWindowsPath
from typing import TYPE_CHECKING, cast
from zipfile import ZIP_STORED, BadZipFile, ZipFile

import numpy as np
from spatialdata.models import Image3DModel
from spatialdata.transformations import Scale, Sequence, Translation
from zarr.core.metadata import ArrayV3Metadata

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.image import ZarrArraySource, read_zarr
from spatialdata_io.readers._utils.metadata import parse_json_object
from spatialdata_io.readers._utils.paths import normalize_dataset_root, require_file, require_metadata_file

if TYPE_CHECKING:
    from pathlib import Path

    from xarray import DataArray
    from zarr.core.common import JSON

    from spatialdata_io.experimental.pyxa._layout import MosaicSource
    from spatialdata_io.readers._utils.paths import ArtifactDirectory, ArtifactFile

_CONTEXT = ReaderErrorContext("pyxa", "mosaic", "v1")
_ARRAY_AXES = "tczyx"
_AXES = ("z", "y", "x")
_ZARR_FORMAT = 3
_MAX_JSON = 1024 * 1024


@dataclass(frozen=True, slots=True)
class MosaicGrid:
    """One native image grid. Spacing and the physical centre of voxel zero are in ZYX micrometres."""

    array: ZarrArraySource
    spacing: tuple[float, float, float]
    origin: tuple[float, float, float]

    @property
    def shape(self) -> tuple[int, int, int]:
        """Return the ZYX extents used by label sampling."""
        return self.array.shape[2], self.array.shape[3], self.array.shape[4]

    def transformation(self) -> Sequence:
        """Map SpatialData half-integer voxel centres into global micrometres."""
        offset = np.asarray(self.origin) - 0.5 * np.asarray(self.spacing)
        return Sequence([Scale(list(self.spacing), axes=_AXES), Translation(offset, axes=_AXES)])


@dataclass(frozen=True, slots=True)
class MosaicGrids:
    """The separately requested image and label grids from one store."""

    image: MosaicGrid | None
    labels: MosaicGrid | None


@dataclass(frozen=True, slots=True)
class _Level:
    key: str
    spacing: tuple[float, float, float]
    origin: tuple[float, float, float]


def _invalid(path: Path, expected: str, found: str) -> ReaderFormatError:
    return ReaderFormatError(context=_CONTEXT, path=path, expected=expected, found=found)


def _vector(value: object, path: Path, *, scale: bool) -> tuple[float, float, float]:
    neutral = 1 if scale else 0
    if not (
        isinstance(value, list)
        and len(value) == len(_ARRAY_AXES)
        and value[:2] == [neutral, neutral]
        and all(type(v) in (float, int) for v in value)
        and (not scale or all(v > 0 for v in value))
    ):
        raise _invalid(path, "a TCZYX numeric transform with neutral time/channel and positive scale", repr(value))
    return float(value[2]), float(value[3]), float(value[4])


def _select(metadata: dict[str, object], selected: MosaicSource) -> dict[int, _Level]:
    attributes = metadata.get("attributes")
    ome = attributes.get("ome") if isinstance(attributes, dict) else None
    if (
        metadata.get("node_type") != "group"
        or metadata.get("zarr_format") != _ZARR_FORMAT
        or not isinstance(ome, dict)
        or ome.get("version") != "0.5"
    ):
        raise _invalid(selected.path, "one NGFF 0.5 multiscale DAPI image in a Zarr v3 group", "incompatible metadata")
    match ome:
        case {"multiscales": [dict() as multiscale], "omero": {"channels": [{"label": "DAPI"}]}}:
            pass
        case _:
            raise _invalid(
                selected.path, "a single DAPI channel and one multiscale record", "incompatible image profile"
            )
    axes = multiscale.get("axes")
    if (
        not isinstance(axes, list)
        or len(axes) != len(_ARRAY_AXES)
        or not all(
            isinstance(a, dict)
            and a.get("name") == name
            and a.get("type") == kind
            and (kind != "space" or a.get("unit", "micrometer") == "micrometer")
            for a, name, kind in zip(axes, _ARRAY_AXES, ("time", "channel", "space", "space", "space"), strict=True)
        )
    ):
        raise _invalid(selected.path, "t,c,z,y,x axes in micrometres", repr(axes))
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
        levels[index] = _level(datasets[index], selected.path)
    return levels


def _level(entry: object, path: Path) -> _Level:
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
                return _Level(key, _vector(scale, path, scale=True), _vector(translation, path, scale=False))
    raise _invalid(path, "a level with an array path, scale then translation", "unsupported level metadata")


def _json(raw: bytes, path: Path) -> dict[str, object]:
    if len(raw) > _MAX_JSON:
        raise _invalid(path, "at most 1 MiB per Zarr metadata object", "oversized metadata")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise _invalid(path, "UTF-8 Zarr metadata", "invalid encoding") from error
    return parse_json_object(text, context=_CONTEXT, path=path)


def _zip_grids(archive: ZipFile, selected: MosaicSource, store_path: ArtifactFile) -> dict[int, MosaicGrid]:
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
    levels = _select(_json(archive.read(root), selected.path), selected)
    wrapper = root.removesuffix("zarr.json")
    keys = dict.fromkeys(level.key for level in levels.values())
    prefixes = tuple(f"{wrapper}{key}/" for key in keys)
    seen: set[str] = set()
    for member in archive.infolist():
        if member.filename.startswith(prefixes):
            if member.filename in seen or member.compress_type != ZIP_STORED or member.flag_bits & 1:
                raise _invalid(selected.path, "unique, stored and unencrypted selected ZIP members", member.filename)
            seen.add(member.filename)
    arrays: dict[str, ZarrArraySource] = {}
    for key in keys:
        internal = wrapper + key
        leaf = f"{internal}/zarr.json"
        if leaf not in seen or archive.getinfo(leaf).file_size > _MAX_JSON:
            raise _invalid(selected.path, "a selected array with at most 1 MiB metadata", leaf)
        arrays[key] = _array_source(selected, store_path, internal, _json(archive.read(leaf), selected.path))
    return {index: _grid(arrays[level.key], level, selected.path) for index, level in levels.items()}


def _directory_grids(selected: MosaicSource) -> dict[int, MosaicGrid]:
    root = normalize_dataset_root(selected.path, context=_CONTEXT, path_policy=selected.path_policy)

    def header_at(key: str) -> dict[str, object]:
        file = require_metadata_file(root, key, context=_CONTEXT)
        with file.open("rb") as stream:
            return _json(stream.read(_MAX_JSON + 1), file)

    levels = _select(header_at("zarr.json"), selected)
    arrays = {
        key: _array_source(selected, root.path, key, header_at(f"{key}/zarr.json"))
        for key in dict.fromkeys(level.key for level in levels.values())
    }
    return {index: _grid(arrays[level.key], level, selected.path) for index, level in levels.items()}


def _array_source(
    selected: MosaicSource, store_path: ArtifactDirectory | ArtifactFile, key: str, header: dict[str, object]
) -> ZarrArraySource:
    if header.get("dimension_names") != list(_ARRAY_AXES) or header.get("data_type") != "uint8":
        raise _invalid(selected.path, "a uint8 array with TCZYX dimension_names", key)
    try:
        # The strict JSON decoder returns only recursive JSON values.
        array = ArrayV3Metadata.from_dict(cast("dict[str, JSON]", header))
        chunks = array.chunks
    except (ValueError, KeyError, TypeError, NotImplementedError) as error:
        raise _invalid(selected.path, "a valid regular Zarr v3 array", f"{key}: {error}") from error
    if len(array.shape) != len(_ARRAY_AXES) or array.shape[:2] != (1, 1) or min(array.shape) <= 0:
        raise _invalid(selected.path, "a nonempty TCZYX volume with singleton time and channel", str(array.shape))
    return ZarrArraySource(
        store_path,
        selected.storage,
        key,
        _ZARR_FORMAT,
        array.shape,
        chunks,
        np.dtype("uint8"),
        path_policy=selected.path_policy,
    )


def _grid(array: ZarrArraySource, level: _Level, path: Path) -> MosaicGrid:
    # Both the physical outer edges and the intrinsic-to-global transform must be representable.
    with np.errstate(over="ignore", invalid="ignore"):
        spacing = np.asarray(level.spacing)
        lower = np.asarray(level.origin) - 0.5 * spacing
        upper = lower + np.asarray(array.shape[2:]) * spacing
    if not np.isfinite(lower).all() or not np.isfinite(upper).all():
        raise _invalid(path, "finite physical mosaic extents in micrometres", "overflowed registered grid")
    return MosaicGrid(array, level.spacing, level.origin)


def inspect_mosaic(selected: MosaicSource) -> MosaicGrids:
    """Inspect both selected grids with no reads of pixels or unselected array headers."""
    if selected.storage == "zip":
        store_path = require_file(selected.path, context=_CONTEXT)
        try:
            with ZipFile(store_path) as archive:
                grids = _zip_grids(archive, selected, store_path)
        except BadZipFile as error:
            raise _invalid(selected.path, "a readable mosaic ZIP", str(error)) from error
    else:
        grids = _directory_grids(selected)
    return MosaicGrids(
        grids[selected.image_level] if selected.image_level is not None else None,
        grids[selected.label_level] if selected.label_level is not None else None,
    )


def read_image(grid: MosaicGrid) -> DataArray:
    """Build the CZYX image with native samples and registration."""
    # SpatialData returns a DataArray for a single scale.
    return cast(
        "DataArray",
        Image3DModel.parse(
            read_zarr(grid.array, context=_CONTEXT)[0],
            dims=("c", "z", "y", "x"),
            c_coords=["DAPI"],
            transformations={"global": grid.transformation()},
        ),
    )
