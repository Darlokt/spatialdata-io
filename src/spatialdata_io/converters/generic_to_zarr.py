"""Persist generic SpatialData elements to Zarr stores."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal

from spatialdata import SpatialData

from spatialdata_io._raster_defaults import DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils.names import contains_element_name, validate_element_name
from spatialdata_io.readers.generic import generic
from spatialdata_io.readers.generic._images import VALID_IMAGE_TYPES
from spatialdata_io.readers.generic._shapes import VALID_SHAPE_TYPES

if TYPE_CHECKING:
    from collections.abc import Sequence

    from spatialdata_io.readers.generic._images import Chunks

__all__ = ["generic_to_zarr"]

_MAX_COMPRESSION_LEVEL = 9


def generic_to_zarr(  # noqa: PLR0913, RUF100
    path: str | Path,
    output: str | Path,
    name: str | None = None,
    data_axes: str | None = None,
    coordinate_system: str | None = None,
    *,
    tiff_series: int | None = None,
    tiff_level: int = 0,
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: Chunks | None = None,
    use_feature_ids: bool = False,
    invalid_geometries: Literal["keep", "drop", "raise"] = "keep",
    raster_compressor: dict[Literal["lz4", "zstd"], int] | None = None,
    shapes_geometry_encoding: Literal["WKB", "geoarrow"] | None = None,
) -> None:
    """Read a generic element and persist it in a SpatialData Zarr store.

    Parameters
    ----------
    path
        Image or GeoJSON input supported by :func:`generic`.
    output
        Destination SpatialData Zarr store. A missing store is created and an
        existing store receives one new element.
    name
        Valid SpatialData element name. Defaults to the input filename stem.
    data_axes
        Explicit image axes. Required for images and invalid for GeoJSON.
    coordinate_system
        Target frame name. ``None`` selects ``"global"`` for a new store.
        Explicit names must contain a non-whitespace character and are
        preserved literally. A name is required when appending: it asserts
        the intended correspondence to an existing frame, or names a separate frame.
        Calibrated images use micrometres; GeoJSON retains source units.
        Naming a shared frame does not convert or register GeoJSON coordinates.
    tiff_series
        Zero-based TIFF series. ``None`` reads the only series and fails for a
        TIFF with several. Must be ``None`` for non-TIFF inputs.
    tiff_level
        Zero-based TIFF pyramid level. Must remain zero for non-TIFF inputs.
    scale_factors
        Integer factors of at least two, one per generated image pyramid
        level. Empty returns a single scale. Explicit factors require an image.
        The default ``"auto"`` sizes the pyramid from the output chunks.
    chunks
        One positive image chunk size per canonical axis, applied at every
        pyramid level: an integer, a tuple in canonical ``CYX``/``CZYX`` order,
        or a mapping keyed by exactly the canonical axes. ``None`` selects
        ``(1, 1024, 1024)`` for ``CYX`` and ``(1, 8, 256, 256)`` for
        ``CZYX``. Invalid for GeoJSON inputs.
    use_feature_ids
        GeoJSON only: store each feature's top-level ``id`` as its index, as
        described in :func:`spatialdata_io.geojson`. The default uses positional IDs.
    invalid_geometries
        GeoJSON topology policy, forwarded to :func:`generic`. Defaults to
        preserving source polygons; malformed geometry fails in every mode.
    raster_compressor
        Image only. One codec, ``"lz4"`` or ``"zstd"``, mapped to an integer
        level from 0 to 9. Applies to every stored level of the image.
        ``None`` uses the SpatialData writer default.
    shapes_geometry_encoding
        GeoJSON only. Store the geometry column as ``"WKB"`` or ``"geoarrow"``.
        ``None`` uses the SpatialData writer default (WKB). GeoArrow can
        promote polygons to multipolygons in a mixed geometry column.

    Raises
    ------
    TypeError
        If an element or frame name is not a string, or image scale factors
        or chunk sizes are not integers, or the raster compressor is not a dictionary.
    ValueError
        If the input options are invalid or ``name`` already exists, ignoring letter case.

    Notes
    -----
    The function writes no status text to standard output. CLI presentation is
    owned by the command wrapper.
    """
    if coordinate_system is not None:
        if not isinstance(coordinate_system, str):
            message = "coordinate_system must be a string or None."
            raise TypeError(message)
        if not coordinate_system.strip():
            message = "coordinate_system must contain a non-whitespace character."
            raise ValueError(message)

    input_path = Path(path)
    output_path = Path(output)
    element_name = validate_element_name(input_path.stem if name is None else name, parameter="name")
    _validate_write_options(input_path, raster_compressor, shapes_geometry_encoding)

    spatial_data: SpatialData | None = None
    if output_path.exists():
        spatial_data = SpatialData.read(output_path)
        existing_names = (existing for _, existing, _ in spatial_data.gen_elements())
        if contains_element_name(existing_names, element_name):
            message = (
                f"Name {element_name!r} already exists in {output_path}; provide a different "
                "name or delete the existing element."
            )
            raise ValueError(message)
        if coordinate_system is None:
            message = "Appending requires an explicit coordinate_system to establish a shared or independent frame."
            raise ValueError(message)

    element = generic(
        path=input_path,
        data_axes=data_axes,
        coordinate_system=coordinate_system,
        tiff_series=tiff_series,
        tiff_level=tiff_level,
        scale_factors=scale_factors,
        chunks=chunks,
        use_feature_ids=use_feature_ids,
        invalid_geometries=invalid_geometries,
    )

    if spatial_data is not None:
        spatial_data[element_name] = element
        spatial_data.write_element(
            element_name=element_name,
            raster_compressor=raster_compressor,
            shapes_geometry_encoding=shapes_geometry_encoding,
        )
        return

    spatial_data = SpatialData.init_from_elements(elements={element_name: element})
    spatial_data.write(
        output_path, raster_compressor=raster_compressor, shapes_geometry_encoding=shapes_geometry_encoding
    )


def _validate_write_options(
    path: Path,
    raster_compressor: dict[Literal["lz4", "zstd"], int] | None,
    shapes_geometry_encoding: Literal["WKB", "geoarrow"] | None,
) -> None:
    """Apply the same public checks before creating a store or appending an element."""
    suffix = path.suffix.lower()
    if raster_compressor is not None:
        if suffix in VALID_SHAPE_TYPES:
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
        if suffix in VALID_IMAGE_TYPES:
            message = "shapes_geometry_encoding is only applicable to GeoJSON inputs."
            raise ValueError(message)
        if not isinstance(shapes_geometry_encoding, str) or shapes_geometry_encoding not in ("WKB", "geoarrow"):
            message = "shapes_geometry_encoding must be 'WKB', 'geoarrow', or None."
            raise ValueError(message)
