"""Image formats, lazy raster results and declared sample colours."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    import dask.array as da

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

type ImageFormat = Literal["tiff", "png", "jpeg"]
_FORMATS: dict[str, ImageFormat] = {
    ".tif": "tiff",
    ".tiff": "tiff",
    ".btf": "tiff",
    ".png": "png",
    ".jpg": "jpeg",
    ".jpeg": "jpeg",
}

# The colour model a source declares for its interleaved samples axis: red,
# green and blue samples, optionally followed by one alpha sample. Each letter
# names one sample in order.
type SampleColor = Literal["rgb", "rgba"]


def image_format(path: str | Path, /, *, parameter: str = "path") -> ImageFormat:
    """Select a decoder by the caller's filename before resolving staged links."""
    suffix = Path(path).suffix.lower()
    kind = _FORMATS.get(suffix)
    if kind is None:
        message = f"Unsupported image suffix {suffix!r} for {parameter}. Expected one of {tuple(_FORMATS)}."
        raise ValueError(message)
    return kind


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
