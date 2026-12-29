"""Route one caller-selected image or GeoJSON file to its element reader by suffix.

The general reader and converter select a parser from the logical suffix
and share validation before any payload access. Direct image and polygon
operations return the corresponding element without a container.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from spatialdata_io._raster_defaults import DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils.errors import reading
from spatialdata_io.readers._utils.geometry.policy import validate_invalid_geometry_policy
from spatialdata_io.readers._utils.image.axes import validate_data_axes
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.image.raster import image_format
from spatialdata_io.readers._utils.image.tiff.selection import validate_tiff_index
from spatialdata_io.readers._utils.paths.artifacts import require_file
from spatialdata_io.readers.generic._geometry import PolygonInput
from spatialdata_io.readers.generic._images import ImageInput

if TYPE_CHECKING:
    from geopandas import GeoDataFrame
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


# Explicit public options keep format and model contracts inspectable.
def generic(  # noqa: PLR0913, RUF100
    path: str | Path,
    *,
    coordinate_system: str,
    use_feature_ids: bool = False,
    invalid_geometries: Literal["keep", "drop", "raise"] = "keep",
    data_axes: str | None = None,
    tiff_series: int | None = None,
    tiff_level: int = 0,
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] | tuple[int, int, int, int] | None = None,
) -> DataArray | DataTree | GeoDataFrame:
    """Read one image or GeoJSON file as a SpatialData element.

    The suffix selects the reader, ignoring case. TIFF, BTF, PNG and JPEG
    files produce a lazy image via :func:`image`. A ``.geojson`` file produces
    eager polygon shapes via :func:`geojson`. Use :func:`generic_to_zarr` to
    create a store or append one element.

    Parameters
    ----------
    path
        Image or GeoJSON file. ``~`` is expanded.
    coordinate_system
        Required literal frame name with at least one non-whitespace character.
        Calibrated images use micrometres, other images use pixels and GeoJSON
        retains source units. Naming a frame does not register the data.
    use_feature_ids
        For GeoJSON, use each feature's unique top-level ``id`` as its
        index. The default uses positional IDs.
    invalid_geometries
        For GeoJSON, ``"keep"`` preserves invalid polygons, ``"drop"`` removes
        their rows without renumbering and ``"raise"`` fails.
    data_axes
        Required for images. Give the decoded axes as one string, a
        case-insensitive permutation of ``yx``, ``cyx``, ``zyx`` or ``czyx``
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
        The defaults are ``(1, 1024, 1024)`` for CYX and ``(1, 8, 256, 256)``
        for CZYX. Leave as ``None`` for GeoJSON.

    Returns
    -------
    xarray.DataArray, xarray.DataTree or geopandas.GeoDataFrame
        The element described in :func:`image` or :func:`geojson`, with one
        transformation to ``coordinate_system``.

    Raises
    ------
    ValueError
        If the suffix is unsupported, a required image option is missing, an
        option of the other input kind is given, or :func:`image` or
        :func:`geojson` rejects an option.
    ReaderFormatError, RasterFormatError
        The input violates the GeoJSON or image requirements. Pixel decoding
        can also fail when a lazy image is computed.
    IndexError
        The selected TIFF series or level does not exist.
    TypeError
        If an option has an unsupported type, including a raster option that
        compares equal to its default on the GeoJSON route.
    FileNotFoundError, IsADirectoryError
        The input file is missing or is a directory.

    Notes
    -----
    Keep all image files available until computation or writing finishes.
    PNG and JPEG reads decode the whole frame. TIFF reads can use tiles
    or strips. For OME calibration and GeoJSON coordinate conventions, see
    the :doc:`single-file guide </readers/generic>`.

    References
    ----------
    - `OME-TIFF specification <https://ome-model.readthedocs.io/en/stable/ome-tiff/specification.html>`_
    - `GeoJSON FeatureCollection <https://www.rfc-editor.org/rfc/rfc7946.html#section-3.3>`_

    Examples
    --------
    Read a four-pixel window from the first channel of a calibrated CYX image.

    >>> from spatialdata_io import generic
    >>> slide = generic("slide.ome.tif", coordinate_system="global", data_axes="cyx", scale_factors=())
    >>> window = slide.isel(c=0, y=1, x=slice(0, 4)).compute()
    >>> window.values.tolist()
    [24, 25, 26, 27]

    Keep the original IDs of polygons drawn in a separate pixel frame.

    >>> regions = generic("regions.geojson", coordinate_system="source_pixels", use_feature_ids=True)
    >>> regions.index[:2].tolist()
    ['roi-2', 'roi-1']
    """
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
    return source.read(input_file(path, source))


def image(  # noqa: PLR0913, RUF100
    path: str | Path,
    *,
    coordinate_system: str,
    data_axes: str,
    tiff_series: int | None = None,
    tiff_level: int = 0,
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] | tuple[int, int, int, int] | None = None,
) -> DataArray | DataTree:
    """Read a TIFF, PNG or JPEG file as a lazy SpatialData image.

    The case-insensitive file suffix selects the decoder. See the
    :doc:`single-file guide </readers/generic>` for axis examples and
    coordinate conventions.

    Parameters
    ----------
    path
        TIFF, OME-TIFF or BigTIFF (``.tif``, ``.tiff``, ``.btf``), PNG
        (``.png``) or JPEG (``.jpg``, ``.jpeg``). Python expands ``~``.
    coordinate_system
        Literal frame name containing at least one non-whitespace character.
        Units are micrometres when calibrated and pixels otherwise.
    data_axes
        Case-insensitive permutation of ``yx``, ``cyx``, ``zyx`` or ``czyx``
        in decoded storage order. Name the samples axis ``c``, as in
        ``"yxc"`` for interleaved RGB. No display orientation correction is applied.
    tiff_series
        Zero-based series index. Required for TIFFs with several series.
        Leave as ``None`` for PNG and JPEG.
    tiff_level
        Zero-based stored pyramid level. Use zero for PNG and JPEG.
    scale_factors
        Integer factors of at least two for successive pyramid levels generated
        from the selected source level. Pass ``()`` for a single scale. The
        default ``"auto"`` sizes the pyramid from the output chunks.
    chunks
        One size for every axis or a tuple in canonical CYX or CZYX order.
        A CYX tuple gives a volume depth of eight. Four sizes require Z.
        The defaults are ``(1, 1024, 1024)`` for CYX and ``(1, 8, 256, 256)`` for CZYX.

    Returns
    -------
    xarray.DataArray or xarray.DataTree
        A 2D ``(c, y, x)`` or 3D ``(c, z, y, x)`` image. Generating coarser
        levels returns a ``DataTree``. A single level returns a ``DataArray``.
        The selected level retains source values, dtype and channel order.
        Grayscale data gains a singleton channel.

    Raises
    ------
    TypeError
        An option has the wrong type, including irregular chunk partitions.
    ValueError
        Unsupported suffix, invalid frame, incompatible axes, TIFF selection,
        scale factors or chunks.
    ReaderFormatError, RasterFormatError
        A source is malformed or ambiguous, including a multi-series TIFF
        without ``tiff_series`` or OME channel records that disagree with the raster.
    IndexError
        The TIFF series or level does not exist.
    FileNotFoundError, IsADirectoryError
        The input file is missing or is a directory.

    Notes
    -----
    OME channel and sample counts must match the selected level even if
    ``data_axes`` reassigns the channel axis. For an RGB samples axis
    declared as ``c``, channel names are ``r, g, b`` with ``a`` for declared
    alpha. RGB sources include TIFF RGB or
    JPEG-compressed YCbCr, PNG colour types 2, 3 and 6, and three-component
    JPEG. Other OME channels use their names or, for incomplete or repeated
    names, their IDs. Samples of a single OME channel use
    ``<name or ID>:sample:<k>``. Other channels, including reinterpreted
    axes, use positional indices.

    Complete level-zero OME physical sizes for all retained spatial axes give
    a ``Scale`` to micrometres. Nonzero stored levels, partial calibration
    and reinterpreted spatial axes keep an ``Identity`` in pixels. No origin
    is inferred.

    Metadata inspection is eager. Pixel reads are lazy and require the source
    files to remain available. A TIFF crop reads tiles or strips intersecting
    the requested chunks. PNG and JPEG reads decode whole frames. Caller-owned
    sequences remain unchanged.

    References
    ----------
    - `OME-TIFF specification <https://ome-model.readthedocs.io/en/stable/ome-tiff/specification.html>`_

    Examples
    --------
    Read a window from the first channel at native resolution.

    >>> from spatialdata_io import image
    >>> slide = image("slide.ome.tif", coordinate_system="global", data_axes="cyx", scale_factors=())
    >>> window = slide.isel(c=0, y=1, x=slice(0, 4)).compute()
    >>> window.values.tolist()
    [24, 25, 26, 27]
    """
    _validate_frame(coordinate_system)
    source = _image(
        path, coordinate_system, data_axes, tiff_series, tiff_level, scale_factors=scale_factors, chunks=chunks
    )
    return source.read(input_file(path, source))


def geojson(
    path: str | Path,
    *,
    coordinate_system: str,
    use_feature_ids: bool = False,
    invalid_geometries: Literal["keep", "drop", "raise"] = "keep",
) -> GeoDataFrame:
    """Read GeoJSON polygons as a SpatialData shapes element.

    Supply a ``FeatureCollection`` or ``GeometryCollection`` of 2D
    ``Polygon`` or ``MultiPolygon`` geometries. See the
    :doc:`single-file guide </readers/generic>` for examples and the
    supported GeoJSON subset.

    Parameters
    ----------
    path
        GeoJSON file with any suffix. Python expands ``~``.
    coordinate_system
        Literal name of the source frame, containing at least one
        non-whitespace character.
    use_feature_ids
        Use top-level ``id`` values from a ``FeatureCollection`` as the index.
        Every feature must have a unique ID. Use either nonempty UTF-8 strings
        throughout or JSON integers in the signed 64-bit range. Text is preserved
        literally and integers are stored as ``int64``. The default uses
        zero-based row positions.
    invalid_geometries
        For invalid topology such as self-intersection, ``"keep"`` preserves
        the polygon unchanged, ``"drop"`` removes its row without renumbering
        the others and ``"raise"`` fails. Dropping every row fails.

    Returns
    -------
    geopandas.GeoDataFrame
        Eager shapes with one ``geometry`` column and one row per retained
        feature or geometry in source order. Vertices use float64. Holes and
        multipart order follow the source. An ``Identity`` transform preserves
        the source coordinates and units in ``coordinate_system``.

    Raises
    ------
    TypeError
        A frame or policy is not a string, or ``use_feature_ids`` is not boolean.
    ValueError
        The frame name or policy is invalid.
    ReaderFormatError
        Invalid UTF-8 JSON, unsupported or empty collection, malformed feature,
        invalid required IDs or malformed polygon coordinates. Also raised
        for invalid topology under ``"raise"`` or when ``"drop"`` removes all rows.
    FileNotFoundError, IsADirectoryError
        The input file is missing or is a directory.

    Notes
    -----
    Each feature requires an object or null ``properties``. Conflicting
    members such as both ``features`` and ``geometries`` fail. Properties
    and ``crs`` are discarded without reprojection. All requested IDs are validated
    before topology filtering. Every policy requires nonempty polygons with
    finite 2D coordinates and closed rings of at least four positions. The
    reader never closes or repairs a ring.

    References
    ----------
    - `GeoJSON polygons <https://www.rfc-editor.org/rfc/rfc7946.html#section-3.1.6>`_
    - `GeoJSON features <https://www.rfc-editor.org/rfc/rfc7946.html#section-3.2>`_

    Examples
    --------
    Read polygons drawn in source pixels with the default positional index.

    >>> from spatialdata_io import geojson
    >>> regions = geojson("regions.geojson", coordinate_system="source_pixels")
    >>> regions.index[:2].tolist()
    [0, 1]

    To join with an external annotation table, keep the original feature IDs.

    >>> regions = geojson("regions.geojson", coordinate_system="source_pixels", use_feature_ids=True)
    >>> regions.index[:2].tolist()
    ['roi-2', 'roi-1']
    """
    _validate_frame(coordinate_system)
    source = _polygons(coordinate_system, use_feature_ids=use_feature_ids, invalid_geometries=invalid_geometries)
    return source.read(input_file(path, source))


def _validate_frame(coordinate_system: str) -> None:
    """Require a nonblank coordinate system name without changing its spelling."""
    if not isinstance(coordinate_system, str):
        message = "coordinate_system must be a string."
        raise TypeError(message)
    if not coordinate_system.strip():
        message = "coordinate_system must contain a non-whitespace character."
        raise ValueError(message)


def input_file(path: str | Path, source: ImageInput | PolygonInput) -> ArtifactFile:
    """Resolve the staged path only after selecting the decoder and validating options."""
    with reading(source.context):
        return require_file(path)


def _validate_tiff_selection(series: int | None, level: int) -> None:
    """Validate even default-looking values such as False, which compares equal to zero."""
    validate_tiff_index(series, parameter="tiff_series", optional=True)
    validate_tiff_index(level, parameter="tiff_level", optional=False)


def _image(  # noqa: PLR0913
    path: str | Path,
    coordinate_system: str,
    data_axes: str | None,
    tiff_series: int | None,
    tiff_level: int,
    *,
    scale_factors: Sequence[int] | Literal["auto"],
    chunks: int | tuple[int, int, int] | tuple[int, int, int, int] | None,
) -> ImageInput:
    """Bind the decoder and rank to the caller's validated axes before opening the file."""
    kind = image_format(path)
    axes = validate_data_axes(data_axes)
    if axes is None:
        message = "data_axes must be provided for image inputs."
        raise ValueError(message)
    if set(axes).difference("czyx"):
        message = f"data_axes accepts only X, Y, Z and C. Found {data_axes!r}."
        raise ValueError(message)

    _validate_tiff_selection(tiff_series, tiff_level)
    if kind != "tiff" and (tiff_series is not None or tiff_level != 0):
        message = "tiff_series and tiff_level can only select TIFF-family inputs."
        raise ValueError(message)
    if "z" not in axes and isinstance(chunks, tuple) and len(chunks) == len("czyx"):
        message = "Four chunks require a volume with a z axis."
        raise ValueError(message)
    options = make_raster_options(scale_factors, chunks, allow_volume=True)
    return ImageInput(coordinate_system, kind, axes, tiff_series, tiff_level, options)


def _polygons(
    coordinate_system: str, *, use_feature_ids: bool, invalid_geometries: Literal["keep", "drop", "raise"]
) -> PolygonInput:
    """Validate the feature index choice and topology policy for a polygon collection."""
    if not isinstance(use_feature_ids, bool):
        message = "use_feature_ids must be a boolean."
        raise TypeError(message)
    return PolygonInput(coordinate_system, use_feature_ids, validate_invalid_geometry_policy(invalid_geometries))


def prepare_input(  # noqa: PLR0913
    path: str | Path,
    *,
    coordinate_system: str,
    use_feature_ids: bool,
    invalid_geometries: Literal["keep", "drop", "raise"],
    data_axes: str | None,
    tiff_series: int | None,
    tiff_level: int,
    scale_factors: Sequence[int] | Literal["auto"],
    chunks: int | tuple[int, int, int] | tuple[int, int, int, int] | None,
) -> ImageInput | PolygonInput:
    """Choose a single-file reader from the logical suffix before resolving symlinks.

    Image and GeoJSON options share the public entry point. Check that the
    inactive options retain their defaults before opening the input or
    inspecting a conversion destination.
    """
    _validate_frame(coordinate_system)
    if Path(path).suffix.lower() == ".geojson":
        _validate_tiff_selection(tiff_series, tiff_level)
        if data_axes is not None or tiff_series is not None or tiff_level != 0:
            message = "data_axes, tiff_series and tiff_level cannot be used with GeoJSON inputs."
            raise ValueError(message)
        # No sequence is valid here. Reject it without materializing its contents.
        explicit = isinstance(scale_factors, Sequence) and not isinstance(scale_factors, str | bytes)
        if not explicit and not (isinstance(scale_factors, str) and scale_factors == DEFAULT_SCALE_FACTORS):
            message = "scale_factors must be an integer sequence or 'auto'."
            raise TypeError(message)
        if explicit or chunks is not None:
            message = "Explicit scale_factors and chunks cannot be used with GeoJSON inputs."
            raise ValueError(message)
        return _polygons(coordinate_system, use_feature_ids=use_feature_ids, invalid_geometries=invalid_geometries)

    if use_feature_ids is not False:
        message = "use_feature_ids is only applicable to GeoJSON inputs."
        raise ValueError(message)
    if validate_invalid_geometry_policy(invalid_geometries) != "keep":
        message = "invalid_geometries is only applicable to GeoJSON inputs."
        raise ValueError(message)

    return _image(
        path, coordinate_system, data_axes, tiff_series, tiff_level, scale_factors=scale_factors, chunks=chunks
    )
