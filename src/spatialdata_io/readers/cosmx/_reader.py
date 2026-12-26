"""Select products from one CosMx acquisition and assemble a SpatialData object.

The CSV prefix identifies the acquisition. Every selection needs metadata
for the cell centres. A table alone preserves the reported coordinates
without testing registration. Transcripts require a signed translation
for each populated field of view. Rasters require positive signs on both
axes, even when selected without a table.

References
----------
https://nanostring-biostats.github.io/CosMx-Analysis-Scratch-Space/posts/flat-file-exports/flat-files-compare.html
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal, get_args

from spatialdata import SpatialData

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils.elements import select_elements
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.provenance import set_reader_provenance
from spatialdata_io.readers.cosmx._counts import read_counts
from spatialdata_io.readers.cosmx._layout import Element, TableSource, discover_layout, validate_file_prefix
from spatialdata_io.readers.cosmx._rasters import build_rasters, label_regions
from spatialdata_io.readers.cosmx._tables import align_counts, build_table, read_metadata
from spatialdata_io.readers.cosmx._transcripts import assignment_index, read_transcripts
from spatialdata_io.readers.cosmx._transforms import place_fovs

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from dask.dataframe import DataFrame

    from spatialdata_io.readers._utils.metadata.json import JsonValue


def _pixel_size(value: float | None) -> float | None:
    """Accept a finite positive micrometre scale or leave global coordinates in pixels."""
    if value is None:
        return None
    msg = "pixel_size_um must be a positive finite number or None."
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(msg)
    try:
        size = float(value)
    except OverflowError as error:
        raise ValueError(msg) from error
    if not math.isfinite(size) or size <= 0:
        raise ValueError(msg)
    return size


def cosmx(  # noqa: PLR0913, RUF100 - Explicit supported format options.
    path: str | Path,
    *,
    elements: Sequence[Element] | Literal["all"] | None = None,
    file_prefix: str | None = None,
    pixel_size_um: float | None = None,
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] = DEFAULT_CHUNKS,
    path_policy: Literal["strict", "relaxed"] = "strict",
) -> SpatialData:
    """Read a CosMx Spatial Molecular Imager flat-file export.

    Use ``elements=("table",)`` to inspect cell counts without registering
    fields of view.

    Parameters
    ----------
    path
        Flat-file directory with ``<prefix>_metadata_file.csv`` and the files
        for your selection. Both 2021 and AtoMx profiles are recognized by
        their columns. Each CSV can be plain or gzip compressed.
    elements
        Pass ``"all"`` to discover available products for one acquisition.
        Transcript points require the count axes.
        By default require ``"table"`` and ``"transcripts"`` and include
        ``"composite_images"`` and ``"cell_labels"`` when present. An explicit
        nonempty sequence replaces these defaults and requires every named
        product, including at least one raster per requested family. The
        table links to masks only when both products are returned.
    file_prefix
        Literal prefix, inferred from the sole ``*_metadata_file.csv[.gz]``.
        Spaces are allowed. Path separators and NUL are invalid. Rasters
        require a single acquisition, even with an explicit prefix.
    pixel_size_um
        Positive finite micrometres per global pixel, from the caller's
        acquisition or export evidence. It places every element in ``global``
        micrometres. ``None`` keeps the global pixel frame ``global_pixels``.
    scale_factors
        Integer factors of at least two, one per generated pyramid level of the
        images and labels; empty for a single scale.
        The default ``"auto"`` sizes the pyramid from the output chunks.
    chunks
        One positive size for every axis or three ``c, y, x`` sizes of the
        images; labels use the ``y`` and ``x`` sizes. By default one channel per
        chunk and square 1024-pixel tiles. Nondefault chunks or scale factors
        require at least one raster.
    path_policy
        ``"strict"`` requires all discovered artifacts to resolve within the
        export. ``"relaxed"`` accepts links to externally staged files. Their
        logical filenames determine the format in both modes.

    Returns
    -------
    spatialdata.SpatialData
        Selected products and import metadata in ``attrs["spatialdata_io"]``.
        The ``dataset`` record holds ``source.file_prefix`` and any supplied
        ``pixel_size_um``. When transcripts are selected,
        ``elements.transcripts.source.targets`` keeps all targets in matrix order.

        - ``tables["table"]`` follows metadata cell order. Its eager CSR counts
          follow the matrix feature order, including controls. Integer counts
          use float32 through ``2**24`` and float64 through ``2**53``. After
          excluding matrix background rows (``cell_ID`` zero), counts and
          metadata must describe the same cells.
        - ``obs`` holds uint64 ``fov`` and ``cell_ID``. With masks, ``region``
          identifies the target ``fov_<n>_cell_labels``, where ``cell_ID`` is
          the label value. Observation names use vendor ``cell`` IDs when
          present and row positions otherwise.
        - ``obsm`` holds float64 XY centres in ``spatial_pixels`` (local) and
          ``spatial_global_pixels`` (global). Supplying ``pixel_size_um`` adds
          ``spatial`` in micrometres.
        - ``images["fov_<n>_composite_image"]`` and ``labels["fov_<n>_cell_labels"]``
          are lazy CYX images and YX masks with source dtypes and orientation.
        - ``points["transcripts"]`` contains lazy global pixel positions with
          categorical ``target`` in matrix order, uint64 ``fov`` and ``cell_ID``
          (zero for unassigned), and local coordinates. Optional ``z_raw``
          is a slice number.

    Raises
    ------
    TypeError
        If an option has the wrong type.
    ValueError
        If an option has an invalid value, or ``pixel_size_um`` makes a cell
        coordinate nonfinite.
    FileNotFoundError, NotADirectoryError, IsADirectoryError
        If a required artifact is missing or has the wrong filesystem kind.
    ReaderFormatError
        If the layout, a schema, a value, the cell populations, the label
        coverage or the FOV placement violates the supported contract. Values
        in transcript partitions fail when the partition is computed.

    Warns
    -----
    UserWarning
        If cell metadata column names are sanitized.

    Notes
    -----
    A table alone needs no FOV registration. Transcripts and rasters
    require a consistent offset between local and global coordinates on
    each axis, allowing for sign and printed precision. The observed AtoMx
    3.10.5 pancreas export fails this check. For a supported reversed axis,
    select ``elements=("table", "transcripts")`` to omit rasters.

    Rasters require positive axis signs. In the local ``fov_<n>_pixels``
    frame, row ``r``, column ``c`` of an H-row image maps to ``(c, H - r)``.
    Supply masks and images from the same acquisition. The reader checks
    ID range without scanning the mask pixels for membership.

    Keep sources available until writing or computation finishes. Each
    transcript must occupy one physical line. A single gzip member loads
    as one partition. JPEG and PNG crops decode the whole frame. See the
    :doc:`CosMx guide </readers/cosmx>` for file layouts, numeric spellings,
    annotation types and registration requirements.

    References
    ----------
    - `CosMx flat-file comparison <https://nanostring-biostats.github.io/CosMx-Analysis-Scratch-Space/posts/flat-file-exports/flat-files-compare.html>`_

    Examples
    --------
    Read counts alone for a single export.

    >>> from spatialdata_io import cosmx
    >>> counts = cosmx("export", elements=("table",))
    >>> list(counts.tables)
    ['table']
    >>> counts.attrs["spatialdata_io"]["dataset"]["source"]["file_prefix"]
    'Lung 5'

    Request the masks for this two-field export using its filename prefix.

    >>> cells = cosmx("export", elements=("table", "cell_labels"), file_prefix="Lung 5")
    >>> sorted(cells.labels)
    ['fov_10_cell_labels', 'fov_2_cell_labels']
    """
    selected = select_elements(elements, get_args(Element))
    validate_file_prefix(file_prefix)
    size = _pixel_size(pixel_size_um)
    options = make_raster_options(scale_factors, chunks)
    custom = options.scale_factors != DEFAULT_SCALE_FACTORS or options.chunks != DEFAULT_CHUNKS
    message = "Nondefault scale_factors or chunks require composite_images or cell_labels."
    if custom and isinstance(selected, frozenset) and selected.isdisjoint(("composite_images", "cell_labels")):
        raise ValueError(message)

    layout = discover_layout(path, elements=selected, file_prefix=file_prefix, path_policy=path_policy)
    if custom and not layout.images and layout.labels is None:
        raise ValueError(message)

    source = layout.source
    table = isinstance(source, TableSource)
    metadata = read_metadata(layout.metadata)
    regions = label_regions(metadata, layout.labels) if table and layout.labels else ()
    placements = place_fovs(layout, metadata.fov_rows, metadata.samples)

    points: dict[str, DataFrame] = {}
    expression = None
    if source is not None:
        expression = align_counts(read_counts(source.counts, source.features, expression=table), metadata)
        if source.transcripts is not None:
            points["transcripts"] = read_transcripts(
                source.transcripts,
                owners=assignment_index(metadata, source.features),
                count_path=source.counts.path,
                placements=placements,
                pixel_size_um=size,
            )

    images, labels = build_rasters(layout, metadata, placements, options=options, pixel_size_um=size)
    tables = {}
    if expression is not None and source is not None:
        tables["table"] = build_table(expression, metadata, source.features, regions=regions, pixel_size_um=size)

    result = SpatialData(images=images, labels=labels, points=points, tables=tables)
    record = set_reader_provenance(result.attrs, reader="cosmx")
    dataset: dict[str, JsonValue] = {"source": {"file_prefix": layout.file_prefix}}
    if size is not None:
        dataset["pixel_size_um"] = size
    record["dataset"] = dataset
    if source is not None and source.transcripts is not None:
        record["elements"] = {"transcripts": {"source": {"targets": list(source.features)}}}
    return result
