"""Lazy raster result and declared sample colours."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import dask.array as da

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

# The colour model a source declares for its interleaved samples axis: red,
# green and blue samples, optionally followed by one alpha sample. Each letter
# names one sample in order.
type SampleColor = Literal["rgb", "rgba"]


@dataclass(frozen=True, slots=True)
class LazyRaster:
    """A lazy raster array in decoder-declared axis order.

    Attributes
    ----------
    data
        Dask array whose graph owns no open source resources.
    axes
        Single-character axis names in the current array order. ``s`` is the
        source's interleaved samples axis (TIFF ``S``, PNG and JPEG samples).
    path
        Inspected source file used by the lazy graph.
    color
        The colour model the source declares for its samples axis ``s``, or
        ``None`` when it declares none (grayscale, other photometric models,
        unspecified extra samples, or no samples axis).
    """

    data: da.Array
    axes: tuple[str, ...]
    path: ArtifactFile
    color: SampleColor | None = None
