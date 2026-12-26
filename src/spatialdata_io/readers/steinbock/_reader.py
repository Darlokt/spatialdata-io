"""Read processed Steinbock image, mask and cell exports.

Each acquisition has a local origin. Metadata from the optional H5AD can
supply missing calibration, so the final transforms depend on the selected
exports. Only after resolving these grids can the table and lazy rasters
share a physical frame. The original TIFF basename identifies the acquisition
across product selections and matches the H5AD observation owner.

References
----------
https://bodenmillergroup.github.io/steinbock/latest/cli/export/
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from spatialdata import SpatialData

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils.errors import warn_user
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.provenance import set_reader_provenance
from spatialdata_io.readers.steinbock._layout import MaskLayout, discover_layout, validate_selection
from spatialdata_io.readers.steinbock._rasters import build_rasters, inspect_rasters
from spatialdata_io.readers.steinbock._tables import link_table, read_table

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers.steinbock._layout import Element, ImageLayout
    from spatialdata_io.readers.steinbock._rasters import Rasters


_CALIBRATION_SOURCES = {"images.csv": "images_csv", "H5AD": "h5ad", "image OME": "image_ome"}


def steinbock(  # noqa: PLR0913, RUF100 - Explicit product, source and shared raster choices.
    path: str | Path,
    *,
    elements: Sequence[Element] | Literal["all"] | None = None,
    mask_directory: str | Path | None = None,
    table_file: str | Path | None = None,
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] = DEFAULT_CHUNKS,
    path_policy: Literal["strict", "relaxed"] = "strict",
) -> SpatialData:
    """Read selected images, segmentations and measured objects from one Steinbock project.

    Use the masks that produced the H5AD measurements. Matching filenames
    and grid sizes alone cannot establish that pairing. See the
    :doc:`Steinbock guide </readers/steinbock>` for the expected exports.

    Parameters
    ----------
    path
        Project root with selected exports and optional ``images.csv``.
    elements
        Pass ``"all"`` to discover available families. A measurement file
        requires the corresponding masks.
        By default require all three products. A nonempty sequence of distinct
        choices replaces that default. ``fullres_image`` reads ``ome/*.ome.tiff``,
        ``cell_labels`` reads integer masks and ``table`` reads the concatenated
        H5AD together with its masks. Every selected family must be complete.
    mask_directory
        Flat directory of ``*.tiff`` segmentations, default ``masks/``.
        With a table, supply both overrides or omit both. The caller asserts
        that this segmentation produced the measurements.
    table_file
        Concatenated H5AD, default ``cells.h5ad``. Only valid with ``table``.
        Both overrides resolve relative to the project or may be absolute.
    scale_factors
        Integer factors of at least two, empty for no pyramid. Default ``"auto"``
        uses shared chunk-based levels. A pair with 64-bit masks stays single
        scale and rejects explicit downsampling to protect label IDs.
    chunks
        Positive integer or CYX sizes, default ``(1, 1024, 1024)``. Masks use YX.
    path_policy
        By default ``"strict"`` confines relative artifacts to the project and
        absolute mask directory entries to that directory. ``"relaxed"`` permits
        staged symlinks to external targets. Relative paths cannot use ``..``.

    Returns
    -------
    SpatialData
        Lazy scientific CYX images and YX labels named by product. Multiple
        acquisitions append ``_<sanitized stem>`` to each raster key. The eager
        ``table`` keeps H5AD order, CSR expression, ``Image`` and links via
        categorical ``region`` and unsigned ``cell_id``. Each mask must have
        at least one observation. In ``attrs["spatialdata_io"]``, each raster's
        ``elements`` record points to its ``acquisitions`` entry by original TIFF
        basename. A pooled table keeps its per-row links and frames. Its
        ``elements["table"]`` record describes the segmentation pairing.

    Raises
    ------
    TypeError, ValueError
        Invalid choices or incompatible options.
    ReaderFormatError, RasterFormatError
        Malformed or conflicting exports.
    FileNotFoundError, NotADirectoryError, IsADirectoryError
        A required artifact is missing or has the wrong kind.

    Warns
    -----
    UserWarning
        If a selected acquisition lacks complete XY calibration and remains in pixels.
        For sanitized names or combined duplicate sparse entries.

    Notes
    -----
    ``images.csv``, selected H5AD acquisition extents and selected image OME
    sizes supply XY calibration in that order. Mask OME spacing is checked
    for agreement but cannot establish calibration. Independent fields use
    ``um_<stem>`` (one calibrated field uses ``global``) or ``pixels_<stem>``.
    Regionprops XY centres in ``spatial_pixels`` use zero-based indices.
    With complete calibration ``spatial`` is ``(xy + 0.5) * spacing`` in µm.
    Missing centroids omit both arrays. Mask membership is never checked by
    reading pixels. Keep selected TIFFs accessible until computation or writing.

    References
    ----------
    https://bodenmillergroup.github.io/steinbock/latest/cli/export/
    https://zenodo.org/records/7624451

    Examples
    --------
    Count the measured cells in each of two DeepCell masks.

    >>> from spatialdata_io import steinbock
    >>> sdata = steinbock("project", elements=("table",), mask_directory="masks_deepcell", table_file="cells.h5ad")
    >>> cells_per_mask = sdata.tables["table"].obs["region"].value_counts()
    >>> cells_per_mask.sort_index().to_dict()
    {'cell_labels_a': 2, 'cell_labels_b': 2}

    Look up the mask's XY spacing in micrometres per pixel.

    >>> metadata = sdata.attrs["spatialdata_io"]
    >>> acquisition = metadata["elements"]["cell_labels_a"]["acquisition_id"]
    >>> metadata["acquisitions"][acquisition]["spacing_xy_um"]
    [0.5, 2.5]
    """
    selected = validate_selection(elements, mask_directory, table_file)
    options = make_raster_options(scale_factors, chunks)

    layout = discover_layout(
        path, selected=selected, mask_directory=mask_directory, table_file=table_file, path_policy=path_policy
    )
    rasters = inspect_rasters(layout)
    path_h5ad = layout.table if isinstance(layout, MaskLayout) else None
    table = read_table(path_h5ad, rasters) if path_h5ad is not None else None

    # Embedded acquisition extents can complete the calibration used by both rasters.
    images, labels = build_rasters(rasters, options)
    tables = {"table": link_table(table, path_h5ad)} if path_h5ad is not None and table is not None else {}
    result = SpatialData(images=images, labels=labels, tables=tables)
    metadata = set_reader_provenance(result.attrs, reader="steinbock")
    _publish_metadata(metadata, layout, rasters, explicit=table_file is not None)
    return result


def _publish_metadata(
    metadata: dict[str, JsonValue],
    layout: ImageLayout | MaskLayout,
    rasters: Mapping[str, Rasters],
    *,
    explicit: bool,
) -> None:
    """Link emitted products to final grids by the same literal filenames as H5AD rows."""
    acquisitions: dict[str, JsonValue] = {}
    elements: dict[str, JsonValue] = {}
    missing = []
    for name, item in rasters.items():
        grid = item.grid
        frame = grid.frame
        calibration = grid.calibration
        if calibration is None:
            acquisitions[name] = {"frame": frame, "units": "pixel"}
            missing.append(frame)
        else:
            acquisitions[name] = {
                "frame": frame,
                "units": "micrometer",
                "calibration_source": _CALIBRATION_SOURCES[calibration.source],
                "spacing_xy_um": list(calibration.spacing),
            }

        if item.image is not None:
            elements[item.image.source.key] = {"acquisition_id": name}
        if item.labels is not None:
            elements[grid.acquisition.key] = {"acquisition_id": name}

    if missing:
        warn_user(
            f"steinbock: {len(missing)} acquisition(s) lack complete XY calibration. "
            f"Keeping their pixel frames, starting with {missing[0]}. See attrs['spatialdata_io']['acquisitions']."
        )

    if isinstance(layout, MaskLayout) and layout.table is not None:
        table: dict[str, JsonValue] = {
            "source": {
                "mask_directory": layout.mask_name,
                "table_file": layout.table.name if explicit else "cells.h5ad",
            },
            "pairing": "explicit" if explicit else "default",
            "pixel_membership_checked": False,
        }
        if len(acquisitions) == 1:
            table["acquisition_id"] = next(iter(acquisitions))
        elements["table"] = table

    metadata["acquisitions"] = acquisitions
    metadata["elements"] = elements
