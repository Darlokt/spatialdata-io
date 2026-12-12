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
from spatialdata_io.readers._utils.geometry.policy import validate_invalid_geometry_policy
from spatialdata_io.readers._utils.image.tiff.selection import validate_tiff_index
from spatialdata_io.readers._utils.paths.artifacts import require_file
from spatialdata_io.readers.generic._geometry import PolygonInput
from spatialdata_io.readers.generic._images import ImageInput, prepare_image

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

    The case-insensitive suffix selects the element:

    - ``.tif``, ``.tiff``, ``.btf``, ``.png``, ``.jpg``, ``.jpeg``: a lazy
      image read by :func:`image`.
    - ``.geojson``: eager polygon shapes read by :func:`geojson`.

    No filename convention or software version is inferred.

    Parameters
    ----------
    path
        Image or GeoJSON file. ``~`` is expanded.
    coordinate_system
        Required literal frame name with at least one non-whitespace character.
        Calibrated images use micrometres, other images use pixels and GeoJSON
        retains source units. Naming a frame does not register the data.
    use_feature_ids
        GeoJSON only: use each feature's top-level ``id`` as its index, as
        described in :func:`geojson`. The default uses positional IDs.
    invalid_geometries
        GeoJSON only: ``"keep"`` preserves invalid polygons, ``"drop"`` removes
        their rows without renumbering and ``"raise"`` fails.
    data_axes
        Image only, required: the axes of the decoded array as one string, a
        case-insensitive permutation of ``yx``, ``cyx``, ``zyx`` or ``czyx``
        such as ``"cyx"``.
    tiff_series
        Image only: zero-based TIFF series. ``None`` reads the only series and
        fails for a TIFF with several.
    tiff_level
        Image only. Zero-based stored TIFF pyramid level. Use zero for PNG and JPEG.
    scale_factors
        Image only: integer factors of at least two, one per generated pyramid
        level. Pass an empty sequence for a single scale.
        The default ``"auto"`` sizes the pyramid from the output chunks.
        GeoJSON accepts only the default.
    chunks
        One size for every axis or a tuple in canonical CYX or CZYX order.
        A CYX tuple gives a volume depth of eight. Four sizes require Z.
        The defaults are (1, 1024, 1024) for CYX and (1, 8, 256, 256) for CZYX.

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
        :func:`geojson` rejects an option or the file.
    TypeError
        If an option has an unsupported type, including a raster option that
        compares equal to its default on the GeoJSON route.
    IndexError, FileNotFoundError, IsADirectoryError
        As raised by :func:`image` or :func:`geojson`.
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
    return source.read(source_file(path, source))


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

    Supported inputs are TIFF, OME-TIFF and BigTIFF (``.tif``, ``.tiff``,
    ``.btf``), PNG (``.png``) and JPEG (``.jpg``, ``.jpeg``), selected by the
    case-insensitive suffix.

    Parameters
    ----------
    path
        Raster file to read. ``~`` is expanded.
    coordinate_system
        Required literal frame name with at least one non-whitespace character.
        Calibrated images use micrometres, other images use pixels and GeoJSON
        retains source units. Naming a frame does not register the data.
    data_axes
        A case-insensitive permutation of ``yx``, ``cyx``, ``zyx`` or ``czyx`` in
        decoded storage order. Name the samples axis ``c``, as in ``"yxc"``
        for interleaved RGB. No display orientation correction is applied.
    tiff_series
        Zero-based TIFF series. ``None`` reads the only series and fails for a
        file with several. Must be ``None`` for PNG and JPEG.
    tiff_level
        Zero-based stored pyramid level of the selected series. Must be zero
        for PNG and JPEG.
    scale_factors
        Integer factors of at least two, one per pyramid level generated from
        the selected source level; empty for a single scale.
        The default ``"auto"`` sizes the pyramid from the output chunks.
        GeoJSON accepts only the default.
    chunks
        One size for every axis or a tuple in canonical CYX or CZYX order.
        A CYX tuple gives a volume depth of eight. Four sizes require Z.
        The defaults are (1, 1024, 1024) for CYX and (1, 8, 256, 256) for CZYX.

    Returns
    -------
    xarray.DataArray or xarray.DataTree
        A 2D ``(c, y, x)`` or 3D ``(c, z, y, x)`` image. A ``DataTree``
        is returned when at least one coarser level is generated.

        - Values, dtype and channel order are those of the source; grayscale
          data receives a singleton channel.
        - Channel coordinates: ``r, g, b`` (``r, g, b, a`` with declared
          alpha) when the caller's ``c`` axis is the file's samples axis and
          the file declares them RGB: TIFF ``PhotometricInterpretation`` RGB
          or JPEG-compressed YCbCr, PNG colour types 2, 3 and 6, and
          three-component JPEG. Otherwise OME channel names (or IDs when
          names are missing or repeated) when the caller's ``c`` axis is the
          declared OME channel axis, where the samples of one OME channel are
          named ``<name or ID>:sample:<k>``. Otherwise, including non-OME
          TIFFs, grayscale PNG and reinterpreted channel axes, the positional
          indexes ``0, 1, ...``.
        - Coordinates: complete level-zero OME physical sizes of every retained
          spatial axis give a ``Scale`` into micrometres. Otherwise, including
          nonzero stored levels, partial calibration and reinterpreted spatial
          axes, an ``Identity`` keeps source pixels. No origin is inferred.
        - Laziness: construction decodes no pixels. A computed TIFF region
          decodes the source tiles or strips its chunks intersect; a PNG or
          JPEG computation decodes the whole frame.

    Raises
    ------
    TypeError
        If ``data_axes`` or ``coordinate_system`` is not a string, or the TIFF
        selection, scale factors or chunk sizes have the wrong type, including
        irregular per-axis chunk partitions.
    ValueError
        If the suffix, axes, coordinate system name, TIFF selection, scale
        factors or chunks are invalid, or the axes do not match the decoded
        array (with a note naming the image). Malformed files raise the
        subclasses ``ReaderFormatError`` or ``RasterFormatError`` with the
        reader context, including a TIFF with several series and no
        ``tiff_series``, and OME channel records that disagree with the raster
        channels.
    IndexError
        If the TIFF series or level does not exist.
    FileNotFoundError, IsADirectoryError
        If ``path`` does not name an existing regular file.

    Notes
    -----
    TIFF metadata inspection is eager and bounded. Caller-owned sequences are not mutated.
    """
    _validate_frame(coordinate_system)
    source = prepare_image(
        Path(path).suffix.lower(),
        coordinate_system=coordinate_system,
        data_axes=data_axes,
        tiff_series=tiff_series,
        tiff_level=tiff_level,
        scale_factors=scale_factors,
        chunks=chunks,
    )
    return source.read(source_file(path, source))


def geojson(
    path: str | Path,
    *,
    coordinate_system: str,
    use_feature_ids: bool = False,
    invalid_geometries: Literal["keep", "drop", "raise"] = "keep",
) -> GeoDataFrame:
    """Read GeoJSON polygons as a SpatialData shapes element.

    ``FeatureCollection`` and ``GeometryCollection`` documents of 2D
    ``Polygon`` and ``MultiPolygon`` geometries are supported; a single
    geometry or ``Feature`` document is not.

    Parameters
    ----------
    path
        GeoJSON file with any suffix. ``~`` is expanded.
    coordinate_system
        Name of the coordinate system of the source coordinates, preserved
        literally; it must contain a non-whitespace character.
    use_feature_ids
        Use top-level ``id`` values from a ``FeatureCollection`` as the index.
        Every feature must have a unique ID, and IDs must all be nonempty UTF-8
        strings or all be JSON integers in the signed 64-bit range. Text is preserved
        literally and integers are stored as ``int64``. IDs are validated before
        any invalid geometry is dropped. The default uses positional IDs.
    invalid_geometries
        Policy for polygons that are not valid by ``shapely.is_valid``, such
        as self-intersecting rings: ``"keep"`` preserves them unchanged,
        ``"drop"`` removes their entire rows without renumbering the others,
        and ``"raise"`` fails. Dropping every row fails.

    Returns
    -------
    geopandas.GeoDataFrame
        Eager shapes with a single ``geometry`` column, one row per feature or
        geometry in source order, and the selected index.

        - Vertices become float64; holes and multipart order follow the source.
          Nothing is closed or repaired.
        - Every Feature requires object or null ``properties``. Properties and ``crs`` are discarded.
        - Coordinates: an ``Identity`` to ``coordinate_system``; the units are
          those of the source and geographic coordinates are not reprojected.

    Raises
    ------
    TypeError
        If ``coordinate_system`` or ``invalid_geometries`` is not a string,
        or ``use_feature_ids`` is not a boolean.
    ValueError
        If ``coordinate_system`` or ``invalid_geometries`` has an invalid value.
    ReaderFormatError
        Under every policy, if the file is not strict UTF-8 JSON, the document
        is not a nonempty supported collection, or a geometry is missing,
        empty, nonpolygonal, nonplanar or nonfinite, or has an open or short
        ring.
        Also if ``use_feature_ids=True`` and a collection or its IDs violate
        the Feature ID contract.
        Also for invalid geometries under ``"raise"`` and when ``"drop"``
        removes every row.
    FileNotFoundError, IsADirectoryError
        If ``path`` does not name an existing regular file.
    """
    _validate_frame(coordinate_system)
    source = _polygons(coordinate_system, use_feature_ids=use_feature_ids, invalid_geometries=invalid_geometries)
    return source.read(source_file(path, source))


def _validate_frame(coordinate_system: str) -> None:
    if not isinstance(coordinate_system, str):
        message = "coordinate_system must be a string."
        raise TypeError(message)
    if not coordinate_system.strip():
        message = "coordinate_system must contain a non-whitespace character."
        raise ValueError(message)


def _polygons(
    coordinate_system: str, *, use_feature_ids: bool, invalid_geometries: Literal["keep", "drop", "raise"]
) -> PolygonInput:
    if not isinstance(use_feature_ids, bool):
        message = "use_feature_ids must be a boolean."
        raise TypeError(message)
    return PolygonInput(coordinate_system, use_feature_ids, validate_invalid_geometry_policy(invalid_geometries))


def source_file(path: str | Path, source: ImageInput | PolygonInput) -> ArtifactFile:
    """Resolve staged links only after choosing the parser from the logical path."""
    return require_file(Path(path).expanduser(), context=source.context)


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
    """Select and validate a single read before the converter checks its destination."""
    _validate_frame(coordinate_system)
    suffix = Path(path).suffix.lower()
    if suffix == ".geojson":
        validate_tiff_index(tiff_series, parameter="tiff_series", optional=True)
        validate_tiff_index(tiff_level, parameter="tiff_level", optional=False)
        if data_axes is not None or tiff_series is not None or tiff_level != 0:
            message = "data_axes, tiff_series and tiff_level cannot be used with GeoJSON inputs."
            raise ValueError(message)
        if (
            (isinstance(scale_factors, str) and scale_factors != DEFAULT_SCALE_FACTORS)
            or not isinstance(scale_factors, Sequence)
            or isinstance(scale_factors, bytes)
        ):
            message = "scale_factors must be an integer sequence or 'auto'."
            raise TypeError(message)
        if not isinstance(scale_factors, str) or chunks is not None:
            message = "Explicit scale_factors and chunks cannot be used with GeoJSON inputs."
            raise ValueError(message)
        return _polygons(coordinate_system, use_feature_ids=use_feature_ids, invalid_geometries=invalid_geometries)

    if use_feature_ids is not False:
        message = "use_feature_ids is only applicable to GeoJSON inputs."
        raise ValueError(message)
    if validate_invalid_geometry_policy(invalid_geometries) != "keep":
        message = "invalid_geometries is only applicable to GeoJSON inputs."
        raise ValueError(message)
    return prepare_image(
        suffix,
        coordinate_system=coordinate_system,
        data_axes=data_axes,
        tiff_series=tiff_series,
        tiff_level=tiff_level,
        scale_factors=scale_factors,
        chunks=chunks,
    )
