"""Select one legacy library and import its stored image grids.

Only the chosen library supplies pixels. Space Ranger defines the relative
resolution of each preview. Legacy XY uses integer pixel centres, while
SpatialData places the first pixel centre at (0.5, 0.5).

References
----------
- https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs
- https://squidpy.scverse.org/en/stable/api/squidpy.pl.spatial_scatter.html
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
from spatialdata.models import Image2DModel
from spatialdata.transformations import Scale, Sequence, Translation

from spatialdata_io.readers._utils.names import colliding_element_names, sanitize_element_name

if TYPE_CHECKING:
    from anndata import AnnData
    from numpy.typing import NDArray
    from xarray import DataArray, DataTree

_SPATIAL_DIMENSIONS = 2


@dataclass(frozen=True, slots=True)
class LegacyImage:
    """Identify a validated image and its relative pixel resolution."""

    key: str
    element: str
    scale: float


@dataclass(frozen=True, slots=True)
class LegacyLibrary:
    """Carry selected row ordinals and validated image interpretation."""

    name: str | None
    rows: NDArray[np.int64] | None
    images: tuple[LegacyImage, ...]


def _mapping(value: object, *, location: str) -> Mapping[str, object]:
    """Check nonempty string keys in external library metadata."""
    if not isinstance(value, Mapping) or any(not isinstance(key, str) or not key for key in value):
        message = f"{location} must be a mapping with nonempty string keys."
        raise TypeError(message)
    # Runtime key validation establishes the generic mapping contract.
    return cast("Mapping[str, object]", value)


def _option(value: str | None, *, name: str) -> None:
    """Validate a caller-supplied library or observation key."""
    if value is not None and (not isinstance(value, str) or not value):
        message = f"{name} must be a nonempty string or None."
        raise TypeError(message)


def _positive(value: object, *, field: str) -> float:
    """Require a finite, positive real number for an image scale or spot diameter."""
    if isinstance(value, bool) or not isinstance(value, Real):
        msg = f"{field} requires a positive finite number."
        raise TypeError(msg)
    try:
        number = float(value)
    except OverflowError as error:
        msg = f"{field} is out of range."
        raise ValueError(msg) from error
    if not np.isfinite(number) or number <= 0:
        msg = f"{field} must be positive and finite."
        raise ValueError(msg)
    return number


def _scale(scales: Mapping[str, object], *, library: str, image: str) -> float:
    """Resolve the standard image scale and reject divergent plotting conventions."""
    key = f"tissue_{image}_scalef"
    label = f"Legacy library {library!r} image {image!r} scale factor"
    scale = _positive(scales.get(key), field=f"{label} at {key!r}")
    if not np.isfinite(1.0 / scale):
        msg = f"{label} has no finite inverse."
        raise ValueError(msg)

    # Squidpy can select a different key containing the requested resolution.
    for name, value in scales.items():
        competing = name == image or (image in {"hires", "lowres"} and image in name)
        if name != key and competing and _positive(value, field=f"{label} at {name!r}") != scale:
            msg = f"{label} conflicts between {key!r} and {name!r}."
            raise ValueError(msg)
    return scale


def _image(value: object, *, library: str, key: str) -> None:
    """Require a nonempty eager YX or YXC array before the ownership copy."""
    if not isinstance(value, np.ndarray):
        message = f"Legacy library {library!r} image {key!r} requires an eager NumPy image."
        raise TypeError(message)
    if value.ndim not in (2, 3) or any(size == 0 for size in value.shape) or value.dtype.kind not in "buif":
        message = f"Legacy library {library!r} image {key!r} requires nonempty YX or YXC real numerical pixels."
        raise ValueError(message)


def _memberships(adata: AnnData, key: str, names: tuple[str, ...]) -> pd.Series:
    """Validate the library column across all observations before selection."""
    observations = cast("pd.DataFrame", adata.obs)
    if key not in observations:
        message = f"Legacy library observation column {key!r} is missing."
        raise ValueError(message)
    if observations.columns.tolist().count(key) != 1:
        message = f"Legacy library observation column {key!r} is ambiguous; expected one column."
        raise ValueError(message)
    values = observations[key]
    observed = pd.unique(values)
    if values.isna().any() or any(not isinstance(value, str) or not value for value in observed):
        message = f"Legacy library column {key!r} requires non-null, nonempty string identifiers."
        raise ValueError(message)
    if names and not values.isin(names).all():
        msg = f"Legacy library column {key!r} contains unknown library identifiers; expected {names!r}."
        raise ValueError(msg)
    return values


def _library_images(dataset: Mapping[str, object], *, name: str) -> tuple[LegacyImage, ...]:
    """Bind the original image names to distinct output keys and preview scales."""
    images = _mapping(dataset.get("images", {}), location=f"Legacy library {name!r} images")
    scales = _mapping(dataset.get("scalefactors", {}), location=f"Legacy library {name!r} scalefactors")
    selections: list[LegacyImage] = []
    for key, value in images.items():
        if key == "segmentation":
            msg = "Legacy segmentation labels are unsupported. Use cosmx() with the original NanoString files."
            raise ValueError(msg)
        _image(value, library=name, key=key)
        element = sanitize_element_name(f"{key}_image", source="Legacy image", parameter=None)
        selections.append(LegacyImage(key, element, _scale(scales, library=name, image=key)))

    if images.keys() & {"hires", "lowres"} and "spot_diameter_fullres" in scales:
        _positive(scales["spot_diameter_fullres"], field=f"Library {name!r} spot_diameter_fullres")
    if collisions := colliding_element_names(image.element for image in selections):
        msg = f"Legacy image names collide: {collisions!r}."
        raise ValueError(msg)
    return tuple(selections)


def select_library(adata: AnnData, *, library_id: str | None, library_key: str | None) -> LegacyLibrary:
    """Validate one legacy library and explicitly associated observation rows."""
    _option(library_id, name="library_id")
    _option(library_key, name="library_key")
    libraries = _mapping(adata.uns.get("spatial", {}), location="uns['spatial']")
    names = tuple(libraries)
    memberships = _memberships(adata, library_key, names) if library_key is not None else None
    if memberships is not None and not names:
        names = tuple(memberships.unique().tolist())

    if library_id is None:
        if len(names) > 1:
            message = f"Multiple legacy libraries {names!r}; specify library_id and library_key."
            raise ValueError(message)
        library_id = names[0] if names else None
    elif library_id not in names:
        message = f"Unknown legacy library {library_id!r}; available libraries are {names!r}."
        raise ValueError(message)
    if len(names) > 1 and memberships is None:
        message = "Selecting among multiple legacy libraries requires library_key observation associations."
        raise ValueError(message)

    rows = None
    if memberships is not None and library_id is not None:
        rows = np.flatnonzero(memberships.eq(library_id).to_numpy(dtype=bool))
        if rows.size == 0:
            message = f"Legacy library {library_id!r} has no associated observations."
            raise ValueError(message)
    if library_id is None:
        return LegacyLibrary(None, rows, ())

    dataset = _mapping(libraries.get(library_id, {}), location=f"Library {library_id!r}")
    return LegacyLibrary(library_id, rows, _library_images(dataset, name=library_id))


def has_embedded_images(table: AnnData) -> bool:
    """Validate embedded image grids without treating scale metadata alone as an overlay."""
    libraries = _mapping(table.uns.get("spatial", {}), location="uns['spatial']")
    for name, value in libraries.items():
        dataset = _mapping(value, location=f"Library {name!r}")
        if "images" in dataset and _library_images(dataset, name=name):
            if len(libraries) != 1:
                msg = "Exporting embedded images requires a single associated library."
                raise ValueError(msg)
            return True
    return False


def read_images(
    adata: AnnData, library: LegacyLibrary, *, frame: str, rgb: bool | None
) -> dict[str, DataArray | DataTree]:
    """Wrap owned image pixels with their exact image-index-to-legacy mapping."""
    images: dict[str, DataArray | DataTree] = {}
    if not library.images:
        return images

    # select_library validated these dictionaries before the table ownership copy.
    dataset = cast("Mapping[str, Mapping[str, np.ndarray]]", adata.uns["spatial"][library.name])
    for image in library.images:
        values = dataset["images"][image.key]
        if values.ndim == _SPATIAL_DIMENSIONS:
            values = values[:, :, None]
        transformation = Sequence(
            [Translation([-0.5, -0.5], axes=("x", "y")), Scale([1.0 / image.scale] * 2, axes=("x", "y"))]
        )
        try:
            images[image.element] = Image2DModel.parse(
                values, dims=("y", "x", "c"), transformations={frame: transformation}, rgb=rgb
            )
        except (TypeError, ValueError) as error:
            error.add_note(f"while importing legacy library {library.name!r}, image {image.key!r}")
            raise
    return images
