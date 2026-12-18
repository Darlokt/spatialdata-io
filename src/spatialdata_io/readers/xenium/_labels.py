"""Build lazy Xenium nucleus and cell segmentation labels from ``cells.zarr.zip``.

The cell archive reader has already selected the YX mask and checked its
integer dtype and calibration. Read the native chunks through the shared
Zarr source, register them in ``global`` micrometres using the stored mask
calibration, then apply the caller's label chunks and requested pyramid levels.
The mask retains its source integer values for instance lookup.

References
----------
- `10x Genomics, Xenium Zarr arrays and label conventions
  <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/advanced/xoa-output-zarr>`_
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from spatialdata.models import Labels2DModel
from spatialdata.transformations import Scale

from spatialdata_io.readers._utils.errors import ReaderFormatError, add_source_note
from spatialdata_io.readers._utils.image.zarr import read_zarr

if TYPE_CHECKING:
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.errors import SourceIdentity
    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.image.zarr import ZarrArraySource
    from spatialdata_io.readers.xenium._cells import MaskGrid
    from spatialdata_io.readers.xenium._layout import Element, XeniumLayout


def read_labels(
    source: ZarrArraySource, *, spacing_xy: tuple[float, float], raster: RasterOptions, context: SourceIdentity
) -> DataArray | DataTree:
    """Return one mask as a lazy ``(y, x)`` labels element in the micrometre frame.

    Tasks follow the native Zarr chunks, about one eighth of the image per axis in
    vendor stores, so even a small selection decodes whole vendor chunks.

    Raises
    ------
    ValueError
        If ``raster`` requests more downsampling than the mask extent allows.
    """
    data = read_zarr(source, identity=context)
    scale_factors = raster.label_scale_factors(data, element=context.artifact)
    return Labels2DModel.parse(
        data,
        dims=("y", "x"),
        transformations={"global": Scale(list(spacing_xy), axes=("x", "y"))},
        scale_factors=scale_factors,
        chunks=raster.label_chunks(),
    )


def build_labels(
    layout: XeniumLayout, masks: MaskGrid | None, elements: frozenset[Element], raster: RasterOptions
) -> dict[str, DataArray | DataTree]:
    """Register each requested mask in micrometres and reject missing or placeholder masks."""
    labels: dict[str, DataArray | DataTree] = {}
    for role, requested in (("cell", "cell_labels" in elements), ("nucleus", "nucleus_labels" in elements)):
        if not requested:
            continue

        context = layout.experiment.context(f"{role} labels")
        if masks is None or role not in masks.sources:
            message = (
                f"Expected a {role} mask in cells.zarr.zip; omit {role}_labels from elements. "
                f"Found no usable {role} mask (absent, or a single-polygon-set Xenium Ranger import)."
            )
            failure = ReaderFormatError(message)
            add_source_note(failure, context, layout.cells_store)
            raise failure

        labels[f"{role}_labels"] = read_labels(
            masks.sources[role], spacing_xy=masks.spacing_xy, raster=raster, context=context
        )
    return labels
