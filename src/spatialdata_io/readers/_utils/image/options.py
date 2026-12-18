"""Validate raster options and choose output chunks and generated resolutions.

Planar readers with a selectable TIFF series can validate source axes,
series and output options together before discovery. Each reader decides
which files and products accept those options.

Image chunks include channels. Labels on the same grid use just the
spatial sizes. Pass these sizes to the model to avoid its default
rechunking. Automatic pyramids halve only axes larger than 1.5 chunks.
Explicit levels apply the same factor to every spatial axis.

Each level must retain at least one sample per axis. Keep labels wider
than 32 bits at native resolution because downsampling can round large IDs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING, Literal

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS, DEFAULT_VOLUME_CHUNKS

if TYPE_CHECKING:
    import dask.array as da


_IMAGE_AXES = ("c", "y", "x")
_SPATIAL_AXES = ("z", "y", "x")
_VOLUME_AXES = ("c", *_SPATIAL_AXES)
_MIN_SCALE_FACTOR = 2
# Generated label levels keep IDs of at most 32 bits exactly; SpatialData's
# downsampling turns a uint64 ID of 2**53 + 1 into 2**53.
_MAX_EXACT_LABEL_BYTES = 4


@dataclass(frozen=True, slots=True)
class RasterOptions:
    """Validated output options for planar or volumetric rasters.

    An empty factor sequence keeps one scale. A nonempty sequence sets the
    reductions explicitly. With ``"auto"``, shape and chunk sizes determine them.
    """

    scale_factors: tuple[int, ...] | Literal["auto"]
    _chunks: tuple[int, int, int] | tuple[int, int, int, int] | None

    @property
    def chunks(self) -> tuple[int, int, int]:
        """Return the planar CYX chunk sizes."""
        if self._chunks is None:
            return DEFAULT_CHUNKS
        return self._chunks[0], self._chunks[-2], self._chunks[-1]

    def image_chunks(self, *, volume: bool = False) -> dict[str, int]:
        """Return the chunk sizes of an image in axis order."""
        if not volume:
            return dict(zip(_IMAGE_AXES, self.chunks, strict=True))
        if self._chunks is None:
            sizes = DEFAULT_VOLUME_CHUNKS
        elif len(self._chunks) == len(_VOLUME_AXES):
            sizes = self._chunks
        else:
            c, y, x = self.chunks
            sizes = (c, DEFAULT_VOLUME_CHUNKS[1], y, x)
        return dict(zip(_VOLUME_AXES, sizes, strict=True))

    def label_chunks(self, *, volume: bool = False) -> dict[str, int]:
        """Return the spatial chunk sizes in axis order."""
        sizes = self.image_chunks(volume=volume)
        del sizes["c"]
        return sizes

    def pyramid_scale_factors(
        self, shape: tuple[int, ...], /, *, element: str, spatial_chunks: tuple[int, ...] | None = None
    ) -> list[int | dict[str, int]] | None:
        """Choose model factors for a YX or ZYX grid.

        Automatic levels halve only axes larger than 1.5 chunks, rounding
        down after each step. Explicit factors shrink every spatial axis
        together. Return ``None`` when the base grid is the only level.
        """
        if self.scale_factors == "auto":
            axes = _SPATIAL_AXES[-len(shape) :]
            chunks = spatial_chunks
            if chunks is None:
                chunks = tuple(self.label_chunks(volume=len(shape) == len(_SPATIAL_AXES)).values())
            levels: list[int | dict[str, int]] = []
            while True:
                # Compare against 1.5 times the chunk size with integer arithmetic.
                factors = tuple(2 if 2 * size > 3 * chunk else 1 for size, chunk in zip(shape, chunks, strict=True))
                if all(factor == 1 for factor in factors):
                    return levels or None
                levels.append(dict(zip(axes, factors, strict=True)))
                shape = tuple(size // factor for size, factor in zip(shape, factors, strict=True))

        if self.scale_factors and min(shape) < prod(self.scale_factors):
            extent = " x ".join(map(str, shape))
            message = (
                f"Requested scale factors {self.scale_factors} exceed the spatial extent of {element} "
                f"({extent} pixels)."
            )
            raise ValueError(message)
        return list(self.scale_factors) or None

    def image_scale_factors(
        self, data: da.Array, /, *, element: str, spatial_chunks: tuple[int, ...] | None = None
    ) -> list[int | dict[str, int]] | None:
        """Resolve the generated levels for an image without reading its pixels.

        Parameters
        ----------
        data
            Lazy CYX or CZYX image. Only its shape is inspected.
        element
            Reader description of the element for the error message.
        spatial_chunks
            Output sizes in spatial axis order for readers using custom or native
            chunks. Defaults to the configured spatial chunk sizes.

        Raises
        ------
        ValueError
            If the product of the factors exceeds a spatial extent.
        """
        shape = tuple(int(size) for size in data.shape[1:])
        return self.pyramid_scale_factors(shape, element=element, spatial_chunks=spatial_chunks)

    def label_scale_factors(
        self, data: da.Array, /, *, element: str, spatial_chunks: tuple[int, ...] | None = None
    ) -> list[int | dict[str, int]] | None:
        """Choose pyramid levels without reading labels.

        Labels wider than 32 bits stay single-scale in automatic mode.
        Explicit downsampling can lose integer precision for large IDs.
        Even with smaller IDs, coarse levels can omit small objects.

        Parameters
        ----------
        data
            Lazy YX or ZYX labels. Only the shape and dtype are inspected.
        element
            Reader description of the element for error messages.
        spatial_chunks
            Optional output chunk sizes in YX or ZYX order for automatic levels.

        Raises
        ------
        ValueError
            If explicit factors request downsampling of labels wider than
            32 bits or exceed a spatial extent.
        """
        if data.dtype.itemsize > _MAX_EXACT_LABEL_BYTES:
            if self.scale_factors == "auto":
                return None
            if self.scale_factors:
                message = (
                    f"Generated label pyramids require <=32-bit labels; {element} has {data.dtype} labels. "
                    "Use scale_factors=() to keep 64-bit IDs exact."
                )
                raise ValueError(message)

        shape = tuple(int(size) for size in data.shape)
        return self.pyramid_scale_factors(shape, element=element, spatial_chunks=spatial_chunks)


def _validated_factors(scale_factors: Sequence[int] | Literal["auto"]) -> tuple[int, ...] | Literal["auto"]:
    """Freeze explicit factors without resolving an automatic pyramid before the grid is known."""
    if isinstance(scale_factors, str) and scale_factors == "auto":
        return "auto"

    if isinstance(scale_factors, str | bytes) or not isinstance(scale_factors, Sequence):
        message = 'scale_factors must be a sequence of integer downsampling factors or "auto".'
        raise TypeError(message)

    factors = tuple(scale_factors)
    if any(isinstance(factor, bool) or not isinstance(factor, int) for factor in factors):
        message = "scale_factors must contain integers."
        raise TypeError(message)
    if any(factor < _MIN_SCALE_FACTOR for factor in factors):
        message = "scale_factors must contain factors of at least 2; pass () for a single scale."
        raise ValueError(message)

    return factors


def make_raster_options(
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] | tuple[int, int, int, int] | None = DEFAULT_CHUNKS,
    *,
    allow_volume: bool = False,
) -> RasterOptions:
    """Validate public pyramid and chunk options once and own the caller's sequence.

    Parameters
    ----------
    scale_factors
        Integer downsampling factors of at least two, one per generated pyramid
        level, applied equally to images and labels. Use ``"auto"`` to halve
        spatial axes that exceed 1.5 times the corresponding chunk size, or
        an empty sequence for a single scale.
    chunks
        One positive size for every axis, or three positive sizes in ``c, y, x``
        order. With volume support, a four-tuple gives the ``c, z, y, x`` sizes.
        Three-tuples use the default depth. With volume support, ``None``
        selects the defaults for each raster's rank. Labels use the spatial sizes.
    allow_volume
        Accept a CZYX tuple, rank-specific defaults and scalar sizes for all axes.

    Raises
    ------
    TypeError
        If the factors are neither a sequence of integers nor ``"auto"``, or
        chunks are neither an integer nor a tuple of integers.
    ValueError
        If a factor is below two, or chunks are not positive or a tuple does not
        match an accepted axis order.
    """
    factors = _validated_factors(scale_factors)

    if chunks is None:
        if allow_volume:
            return RasterOptions(factors, None)
        message = "chunks must be a positive integer or a tuple of positive integers."
        raise TypeError(message)

    sizes = chunks if isinstance(chunks, tuple) else (chunks,)
    if any(isinstance(size, bool) or not isinstance(size, int) for size in sizes):
        message = "chunks must be a positive integer or a tuple of positive integers."
        raise TypeError(message)

    ranks = (len(_IMAGE_AXES), len(_VOLUME_AXES)) if allow_volume else (len(_IMAGE_AXES),)
    wrong_rank = isinstance(chunks, tuple) and len(sizes) not in ranks
    if wrong_rank or any(size <= 0 for size in sizes):
        orders = "three c, y, x sizes or four c, z, y, x sizes" if allow_volume else "three c, y, x sizes"
        message = f"chunks must be positive, with {orders} when a tuple is given."
        raise ValueError(message)

    if isinstance(chunks, tuple):
        return RasterOptions(factors, chunks)
    sizes = (chunks, chunks, chunks, chunks) if allow_volume else (chunks, chunks, chunks)
    return RasterOptions(factors, sizes)


@dataclass(frozen=True, slots=True)
class ImageOptions:
    """Validated planar image selection and owned pyramid and chunk options."""

    raster: RasterOptions
    data_axes: str | None
    tiff_series: int | None


def make_image_options(
    *,
    data_axes: str | None = None,
    tiff_series: int | None = None,
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] = DEFAULT_CHUNKS,
) -> ImageOptions:
    """Validate planar source and output options before opening any files.

    Normalize a caller's axis override to lowercase and validate the optional
    zero-based series index before freezing the planar raster options. Leave
    both selections unset by default. The reader checks compatibility with
    the selected products and file formats. Axis rank and series bounds
    require the inspected source.
    """
    # Chunk and pyramid options alone need neither Dask nor the TIFF package.
    from spatialdata_io.readers._utils.image.axes import validate_data_axes  # noqa: PLC0415
    from spatialdata_io.readers._utils.image.tiff.selection import validate_tiff_index  # noqa: PLC0415

    axes = validate_data_axes(data_axes)
    validate_tiff_index(tiff_series, parameter="tiff_series", optional=True)
    raster = make_raster_options(scale_factors, chunks)
    return ImageOptions(raster, axes, tiff_series)
