"""Create a SpatialData store or append one Generic element under an unused key.

The caller supplies exclusive access. Destination validation is read-only and
precedes payload access. A failure during writing may leave partial output.
"""

from __future__ import annotations

import errno
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import zarr
from spatialdata import SpatialData, read_zarr
from zarr.storage import LocalStore

from spatialdata_io._raster_defaults import DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, reading
from spatialdata_io.readers._utils.names import colliding_element_names, contains_element_name, validate_element_name
from spatialdata_io.readers._utils.paths.artifacts import require_directory, require_file
from spatialdata_io.readers._utils.provenance import set_reader_provenance
from spatialdata_io.readers.generic._images import ImageInput
from spatialdata_io.readers.generic._reader import prepare_input

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["generic_to_zarr"]

_MAX_COMPRESSION_LEVEL = 9
_KINDS = frozenset({"images", "labels", "points", "shapes", "tables"})
_CONTEXT = SourceIdentity("generic", "append destination")


def generic_to_zarr(  # noqa: PLR0913
    path: str | Path,
    *,
    output: str | Path,
    name: str | None = None,
    append: bool = False,
    coordinate_system: str,
    use_feature_ids: bool = False,
    invalid_geometries: Literal["keep", "drop", "raise"] = "keep",
    data_axes: str | None = None,
    tiff_series: int | None = None,
    tiff_level: int = 0,
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] | tuple[int, int, int, int] | None = None,
    raster_compressor: dict[Literal["lz4", "zstd"], int] | None = None,
    shapes_geometry_encoding: Literal["WKB", "geoarrow"] | None = None,
) -> None:
    """Write an image or polygon file to a new or existing SpatialData Zarr store.

    Use :func:`spatialdata_io.generic` to work with the element in memory.
    See the :doc:`single-file guide </readers/generic>` for axis conventions,
    coordinate systems and examples of appending to an existing store.

    Parameters
    ----------
    path
        TIFF (including BTF), PNG, JPEG or polygonal GeoJSON input.
    output
        Choose a new directory unless you set ``append=True``.
    name
        Unused element key, unique across all kinds ignoring case.
        Defaults to ``image`` for a raster and ``shapes`` for GeoJSON.
    append
        Set to ``True`` to add one element to a SpatialData format 0.2 store on Zarr 3.
        Existing elements and dataset provenance are preserved.
    coordinate_system
        Required, nonblank frame name.
        Calibrated images use micrometres, other images use pixels and GeoJSON
        retains source units. Naming a frame does not register the data.
    use_feature_ids
        For GeoJSON, use each feature's top-level ``id`` as its index, as
        described in :func:`spatialdata_io.geojson`. The default uses positional IDs.
    invalid_geometries
        For GeoJSON, ``"keep"`` preserves invalid polygons, ``"drop"`` removes
        their rows without renumbering and ``"raise"`` fails.
    data_axes
        Required for images. Give the decoded axes as a case-insensitive
        permutation of ``yx``, ``cyx``, ``zyx`` or ``czyx``
        such as ``"cyx"``.
    tiff_series
        Zero-based TIFF series. ``None`` reads the only series and
        fails for a TIFF with several.
    tiff_level
        Image only. Zero-based stored TIFF pyramid level. Use zero for PNG and JPEG.
    scale_factors
        For images, integer factors of at least two, one per generated pyramid
        level. Pass an empty sequence for a single scale.
        The default ``"auto"`` sizes the pyramid from the output chunks.
        GeoJSON accepts only the default.
    chunks
        One size for every axis or a tuple in canonical CYX or CZYX order.
        A CYX tuple gives a volume depth of eight. Four sizes require Z.
        The defaults are (1, 1024, 1024) for CYX and (1, 8, 256, 256) for CZYX.
    raster_compressor
        Image only. One codec, ``"lz4"`` or ``"zstd"``, mapped to an integer
        level from 0 to 9. Applies to every stored level of the image.
        ``None`` uses the SpatialData writer default.
    shapes_geometry_encoding
        GeoJSON only. Store the geometry column as ``"WKB"`` or ``"geoarrow"``.
        ``None`` uses the SpatialData writer default (WKB). GeoArrow can
        promote polygons to multipolygons in a mixed geometry column.

    Returns
    -------
    None
        Open the completed store with ``spatialdata.read_zarr(output)``.

    Raises
    ------
    FileExistsError
        If the destination exists during creation or the requested element name is taken during append.
    FileNotFoundError, NotADirectoryError
        If the input is missing or the append destination is missing or not a directory.
    ReaderFormatError
        If the input format, store hierarchy, version or consolidated index is invalid.
    TypeError, ValueError
        For invalid options or incompatible encodings.

    Notes
    -----
    Keep the input available and give the writer exclusive access to the
    destination. A failed write can leave partial output.

    Examples
    --------
    Save a two-channel TIFF from the :doc:`image tutorial </getting-started/first-image>`
    under the key ``slide``.

    >>> from spatialdata import read_zarr
    >>> from spatialdata_io import generic_to_zarr
    >>> generic_to_zarr(
    ...     "slide.tif", output="slide.zarr", name="slide", coordinate_system="slide_pixels", data_axes="cyx"
    ... )
    >>> list(read_zarr("slide.zarr").images)
    ['slide']

    Append polygons drawn in the same slide pixel frame under a new key.
    Reopen the store to inspect both entries.

    >>> generic_to_zarr(
    ...     "regions.geojson", output="slide.zarr", name="regions", coordinate_system="slide_pixels", append=True
    ... )
    >>> reopened = read_zarr("slide.zarr")
    >>> list(reopened.images), list(reopened.shapes)
    (['slide'], ['regions'])
    """
    with reading(SourceIdentity("generic", "input options"), Path(path)):
        source = prepare_input(
            path,
            coordinate_system=coordinate_system,
            use_feature_ids=use_feature_ids,
            invalid_geometries=invalid_geometries,
            data_axes=data_axes,
            tiff_series=tiff_series,
            tiff_level=tiff_level,
            scale_factors=scale_factors,
            chunks=chunks,
        )
    if not isinstance(append, bool):
        message = "append must be a boolean."
        raise TypeError(message)
    is_image = isinstance(source, ImageInput)
    default_name = "image" if is_image else "shapes"
    key = default_name if name is None else validate_element_name(name, parameter="name")
    _validate_write_options(raster_compressor, shapes_geometry_encoding, is_image=is_image)
    destination = Path(output).expanduser()
    with reading(source.context):
        file = require_file(path)
    if append:
        _check_destination(destination, key)
    elif destination.exists() or destination.is_symlink():
        raise FileExistsError(errno.EEXIST, "Destination exists. Use append=True to add an element", str(destination))

    element = source.read(file)
    if append:
        # A nonempty selection avoids loading unrelated eager shapes and tables.
        host = read_zarr(destination, selection=("images",))
        host[key] = element
        host.write_element(
            key, overwrite=False, raster_compressor=raster_compressor, shapes_geometry_encoding=shapes_geometry_encoding
        )
    else:
        result = SpatialData.init_from_elements(elements={key: element})
        set_reader_provenance(result.attrs, reader="generic")
        result.write(
            destination,
            overwrite=False,
            raster_compressor=raster_compressor,
            shapes_geometry_encoding=shapes_geometry_encoding,
        )


def _namespace(root: zarr.Group) -> dict[str, set[str]]:
    """List element groups only, stopping before any element payload."""
    names: dict[str, set[str]] = {}
    for kind, group in root.members():
        if kind not in _KINDS or not isinstance(group, zarr.Group):
            message = f"unexpected root member {kind!r}"
            raise ValueError(message)
        names[kind] = set()
        for key, element in group.members():
            if not isinstance(element, zarr.Group):
                message = f"expected an element group at {kind}/{key}"
                raise TypeError(message)
            names[kind].add(validate_element_name(key, parameter="stored name"))
    return names


def _live_names(destination: Path) -> list[str]:
    """Reject stale consolidated element names and case-insensitive collisions across groups."""
    with LocalStore(destination, read_only=True) as store:
        live = zarr.open_group(store, mode="r", use_consolidated=False)
        attrs = live.attrs.get("spatialdata_attrs")
        if not isinstance(attrs, dict):
            message = "missing SpatialData root attributes"
            raise TypeError(message)
        version = attrs.get("version")
        if (version, live.metadata.zarr_format) != ("0.2", 3):
            message = f"unsupported SpatialData version {version!r} on Zarr {live.metadata.zarr_format}"
            raise ValueError(message)
        groups = _namespace(live)
        indexed = zarr.open_group(store, mode="r")
        if indexed.metadata.consolidated_metadata is not None and _namespace(indexed) != groups:
            message = "stale consolidated metadata disagrees with live element groups"
            raise ValueError(message)
    keys = [key for names in groups.values() for key in names]
    if conflicts := colliding_element_names(keys):
        message = f"conflicting stored element names {conflicts}"
        raise ValueError(message)
    return keys


def _check_destination(destination: Path, key: str) -> None:
    """Reject invalid or ambiguous stores before reading the input payload."""
    with reading(_CONTEXT, destination):
        require_directory(destination)
        try:
            names = _live_names(destination)
        except (ValueError, TypeError, KeyError, FileNotFoundError) as error:
            message = f"Expected a consistent SpatialData 0.2 store on Zarr 3. Found {error!s}."
            raise ReaderFormatError(message) from error
    if contains_element_name(names, key):
        message = f"Name {key!r} already exists. Provide a different name."
        raise FileExistsError(errno.EEXIST, message, str(destination))


def _validate_write_options(
    raster_compressor: dict[Literal["lz4", "zstd"], int] | None,
    shapes_geometry_encoding: Literal["WKB", "geoarrow"] | None,
    *,
    is_image: bool,
) -> None:
    """Validate the encoding for the selected element kind before writing."""
    if raster_compressor is not None:
        if not is_image:
            message = "raster_compressor is only applicable to image inputs."
            raise ValueError(message)
        if not isinstance(raster_compressor, dict):
            message = "raster_compressor must be a dictionary or None."
            raise TypeError(message)
        if len(raster_compressor) != 1:
            message = "raster_compressor must contain exactly one codec."
            raise ValueError(message)
        ((codec, level),) = raster_compressor.items()
        if (
            not isinstance(codec, str)
            or codec not in ("lz4", "zstd")
            or isinstance(level, bool)
            or not isinstance(level, int)
            or not 0 <= level <= _MAX_COMPRESSION_LEVEL
        ):
            message = "raster_compressor must pair 'lz4' or 'zstd' with an integer level from 0 to 9."
            raise ValueError(message)
    if shapes_geometry_encoding is not None:
        if is_image:
            message = "shapes_geometry_encoding is only applicable to GeoJSON inputs."
            raise ValueError(message)
        if not isinstance(shapes_geometry_encoding, str) or shapes_geometry_encoding not in ("WKB", "geoarrow"):
            message = "shapes_geometry_encoding must be 'WKB', 'geoarrow', or None."
            raise ValueError(message)
