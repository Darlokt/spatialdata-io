"""Select products from one CosMx acquisition and assemble a SpatialData object.

Metadata supplies the acquisition identity and local and global cell centres.
Only spatial overlays require evidence for a common placement.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, get_args

from spatialdata import SpatialData

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.provenance import set_reader_provenance
from spatialdata_io.readers.cosmx._counts import read_counts
from spatialdata_io.readers.cosmx._layout import Element, TableSource, discover_layout, validate_file_prefix
from spatialdata_io.readers.cosmx._rasters import build_rasters, label_regions
from spatialdata_io.readers.cosmx._tables import align_counts, build_table, read_metadata
from spatialdata_io.readers.cosmx._transcripts import assignment_index, read_transcripts
from spatialdata_io.readers.cosmx._transforms import place_fovs

if TYPE_CHECKING:
    from pathlib import Path

    from dask.dataframe import DataFrame


def _selection(elements: Sequence[Element] | None) -> frozenset[Element] | None:
    if elements is None:
        return None
    if (
        isinstance(elements, str | bytes)
        or not isinstance(elements, Sequence)
        or not all(isinstance(item, str) for item in elements)
    ):
        msg = "elements must be a sequence of product names."
        raise TypeError(msg)
    selected = frozenset(elements)
    if not selected or len(selected) != len(elements):
        msg = "elements must be nonempty and contain no duplicates."
        raise ValueError(msg)
    if unknown := selected.difference(get_args(Element)):
        msg = f"Unknown elements {sorted(unknown)!r}. Choose from {get_args(Element)}."
        raise ValueError(msg)
    return selected


def _pixel_size(value: float | None) -> float | None:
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
    elements: Sequence[Element] | None = None,
    file_prefix: str | None = None,
    pixel_size_um: float | None = None,
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] = DEFAULT_CHUNKS,
    path_policy: Literal["strict", "relaxed"] = "strict",
) -> SpatialData:
    """Read a CosMx Spatial Molecular Imager flat-file export.

    The 2021 and AtoMx flat-file profiles are recognized by their columns.
    No version label is read. Each CSV may use ``.csv`` or ``.csv.gz``::

        export/
        ├── <prefix>_exprMat_file.csv
        ├── <prefix>_metadata_file.csv
        ├── <prefix>_fov_positions_file.csv      # optional
        ├── <prefix>_tx_file.csv                 # with transcripts
        ├── CellComposite/<any>_F<fov>.jpg       # optional; .jpeg, .png or .tif
        └── CellLabels/<any>_F<fov>.tif          # optional; .tiff

    Polygon, overlay, compartment and morphology files are not read.

    Parameters
    ----------
    path
        Export directory.
    elements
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
        Selected products, with the prefix and any calibration in ``attrs["cosmx"]``.

        - ``tables["table"]``: one row per metadata cell, in metadata order.
          ``X`` is an eager canonical CSR count array, float32 through 2**24 and
          otherwise float64 through 2**53. Features are every count column except ``fov`` and
          ``cell_ID``, in source order, including negative and system controls.
          The per-FOV background rows (``cell_ID`` 0) are removed, and the
          remaining count and metadata populations must be identical.
          Observation names are the vendor ``cell`` IDs when present, else row
          positions ``"0"``, ``"1"``, ...
        - ``obs``: uint64 ``fov`` and ``cell_ID``; nullable float64 ``Area``,
          ``Area.um2``, ``AspectRatio``, ``Width``, ``Height`` and
          ``Mean.*``/``Max.*``; every other metadata column as text (an exact
          AtoMx ``cell_id`` copy of ``cell`` is dropped); categorical
          ``region`` (``fov_<n>_cell_labels``) and ``spatial_pixel_frame`` (the FOV's
          local frame ``fov_<n>_pixels``, categories in FOV order). With labels, the table links each cell to
          ``fov_<n>_cell_labels`` by ``cell_ID``; IDs must fit that FOV's label dtype.
          Without labels the table is unlinked and has no ``region`` column.
        - ``obsm``: ``spatial_pixels`` local cell centres and
          ``spatial_global_pixels`` global cell centres, both float64 pixels;
          with ``pixel_size_um`` also ``spatial``, global centres in
          micrometres. ``uns["spatialdata_io_positions"]`` declares their units
          and frames.
        - ``images["fov_<n>_composite_image"]``: lazy ``(c, y, x)`` composite with source
          pixels and dtype. Channels are ``r, g, b(, a)`` when the file declares
          RGB(A) samples. Other channels use OME names when available or positions.
        - ``labels["fov_<n>_cell_labels"]``: lazy integer ``(y, x)`` labels on the
          image grid.
        - ``points["transcripts"]``: lazy points at the global
          pixel position, with categorical ``target`` (categories are the count
          features), uint64 ``fov`` and ``cell_ID`` (0 for unassigned), float64
          ``x_local`` and ``y_local``, and, when present, int64 ``z_raw`` (the
          vendor's slice number), text ``CellComp`` and ``cell``.

    Raises
    ------
    TypeError
        If an option has the wrong type.
    ValueError
        If an option has an invalid value, or ``pixel_size_um`` makes a cell
        coordinate nonfinite.
    FileNotFoundError, NotADirectoryError, IsADirectoryError
        If a required artifact is missing or has the wrong filesystem kind.
    spatialdata_io.readers._utils.errors.ReaderFormatError
        If the layout, a schema, a value, the cell populations, the label
        coverage or the FOV placement violates the supported contract. Values
        in transcript partitions fail when the partition is computed.

    Warns
    -----
    UserWarning
        If cell metadata column names are sanitized.

    Notes
    -----
    The reader uses the following coordinate systems.

    - ``fov_<n>_pixels`` (for example ``"fov_2_pixels"``): each FOV's local
      pixel frame. The vertical axis is reversed. The pixel at row ``r`` and
      column ``c`` of an ``H``-row FOV is at ``(c, H - r)``, as measured on the
      2021 release and an AtoMx export. Raster pixels are returned unflipped.
    - ``global_pixels`` without ``pixel_size_um``, or ``global`` with it:
      the export's global frame in pixels or micrometres. ``global`` always
      means micrometres, so an uncalibrated read has no ``global``.

    Each FOV's local-to-global map is ``global = ±local + offset`` per axis,
    derived from every metadata cell and accepted only when one offset lies
    within all printed rounding bounds. Pixel FOV
    positions must agree with the cells. When both axis signs are positive,
    pixel positions also place FOVs without cells or rasters. Wholly
    cell-empty exports cannot determine the axis signs and are unsupported.
    For exports with a reversed global axis, read counts and transcripts
    with ``elements=("table", "transcripts")``. The raster orientation
    has only been established for exports with positive axes.
    The observed AtoMx 3.10.5 pancreas grid fails this registration test.
    No scale is inferred from
    stage positions, millimetre fields or TIFF metadata.

    A table alone skips placement and the positions file. Transcripts
    require a scan of the two matrix keys even without a table. Positive
    assignments must match a metadata pair and, when shared, its literal
    ``cell`` value. Zero IDs remain unassigned. Raster-only selections
    skip the matrix. Stage matching composite and segmentation files
    from the same acquisition. Label pixels are never scanned for IDs.

    Counts and identifiers use typed uint64 CSV ingestion and reject values
    outside uint64. Transcript ``z`` remains signed int64. Integers accept
    hexadecimal and surrounding spaces or tabs, and reject decimal/exponent
    spellings and leading plus signs. Arrow reads hexadecimal ``z`` spellings
    above ``0x7fffffffffffffff`` as wrapped negative values
    (``0xffffffffffffffff`` is -1), which a signed field cannot detect.
    Floats round directly to float64; coordinates must be finite. Only empty
    fields and ``NA`` in optional numeric metadata are missing. Text
    annotations remain literal. Cell-centre and pixel FOV position spellings
    remain decimal text to preserve their printed rounding intervals.

    Building the result reads the transcript header and no pixel or transcript
    task runs. Plain transcript CSV partitions hold about 8 MiB of records.
    Each transcript record occupies one physical line and has paired quotes.
    Gzip transcripts are read sequentially as concatenated record-aligned
    members with verified CRCs. A single gzip stream forms one nonempty
    partition. JPEG and PNG composites decode their whole frame for any
    selection. Keep source files available until computation or writing finishes.

    References
    ----------
    - `CosMx flat-file comparison <https://nanostring-biostats.github.io/CosMx-Analysis-Scratch-Space/posts/flat-file-exports/flat-files-compare.html>`_

    Examples
    --------
    >>> from spatialdata_io import cosmx
    >>> cells = cosmx("export", elements=("table", "cell_labels"), file_prefix="Lung 5")
    """
    selected = _selection(elements)
    validate_file_prefix(file_prefix)
    size = _pixel_size(pixel_size_um)
    options = make_raster_options(scale_factors, chunks)
    custom = options.scale_factors != DEFAULT_SCALE_FACTORS or options.chunks != DEFAULT_CHUNKS
    message = "Nondefault scale_factors or chunks require composite_images or cell_labels."
    if custom and selected is not None and selected.isdisjoint(("composite_images", "cell_labels")):
        raise ValueError(message)
    layout = discover_layout(path, elements=selected, file_prefix=file_prefix, path_policy=path_policy)
    if custom and selected is None and not layout.images and layout.labels is None:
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
    identity: dict[str, str | float] = {"file_prefix": layout.file_prefix}
    if size is not None:
        identity["pixel_size_um"] = size
    result.attrs["cosmx"] = identity
    set_reader_provenance(result.attrs, reader="cosmx")
    return result
