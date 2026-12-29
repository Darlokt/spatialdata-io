"""Assemble selected DBiT products with separate grid and image frames.

Spots link the eager H5AD to squares on the barcode grid. Images keep
their own native pixel coordinates unless the caller confirms that the
oriented grid fills the image. No physical spacing is inferred.
"""

from __future__ import annotations

from numbers import Real
from typing import TYPE_CHECKING, Literal, get_args

from spatialdata import SpatialData

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils.elements import select_elements
from spatialdata_io.readers._utils.errors import warn_user
from spatialdata_io.readers._utils.image.options import make_image_options
from spatialdata_io.readers._utils.image.tiff.selection import validate_tiff_index
from spatialdata_io.readers._utils.names import validate_element_name
from spatialdata_io.readers._utils.provenance import set_reader_provenance
from spatialdata_io.readers.dbit._images import read_image
from spatialdata_io.readers.dbit._layout import Element, SpotsLayout, discover_layout, validate_overrides
from spatialdata_io.readers.dbit._tables import SQUARES, read_spots

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from spatialdata_io.readers._utils.image.options import ImageOptions
    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers.dbit._layout import ImageOnlyLayout


_DEFAULT_INSET = 0.125
_HALF_CELL = 0.5


def _validate_options(dataset_id: str | None, image_alignment: str, spot_inset: float) -> float:
    """Check the frame identifier and alignment mode and return the validated grid inset."""
    if dataset_id is not None:
        validate_element_name(dataset_id, parameter="dataset_id")

    if not isinstance(image_alignment, str):
        message = "image_alignment must be a string."
        raise TypeError(message)
    if image_alignment not in ("unregistered", "grid_extent"):
        message = "image_alignment must be 'unregistered' or 'grid_extent'."
        raise ValueError(message)

    if isinstance(spot_inset, bool) or not isinstance(spot_inset, Real):
        message = "spot_inset must be a real number."
        raise TypeError(message)
    if not 0 <= spot_inset < _HALF_CELL:
        message = "spot_inset must be finite and in [0, 0.5)."
        raise ValueError(message)
    return float(spot_inset)


def dbit(  # noqa: PLR0913 - Explicit scientific and source choices.
    path: str | Path,
    *,
    elements: Sequence[Element] | Literal["all"] | None = None,
    dataset_id: str | None = None,
    table_file: str | Path | None = None,
    barcode_positions_file: str | Path | None = None,
    tissue_image_file: str | Path | None = None,
    image_alignment: Literal["unregistered", "grid_extent"] = "unregistered",
    spot_inset: float = _DEFAULT_INSET,
    data_axes: str | None = None,
    tiff_series: int | None = None,
    tiff_level: int = 0,
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] = DEFAULT_CHUNKS,
    path_policy: Literal["strict", "relaxed"] = "strict",
) -> SpatialData:
    """Read one prepared DBiT acquisition with optional tissue imaging.

    For spots, pair a barcode-indexed H5AD with the two-column axis map
    described in the :doc:`DBiT-seq guide </readers/dbit>`.

    Parameters
    ----------
    path
        Dataset directory. Relative file overrides resolve here. Absolute
        overrides can point elsewhere.
    elements
        Pass ``"all"`` to discover spots and the tissue image independently.
        A spot table requires barcode positions.
        By default require ``spots`` and include ``tissue_image`` when present.
        An explicit nonempty sequence replaces the defaults and requires
        each named product once. Spots always include the table and squares.
    dataset_id
        Frame component. Defaults to the sanitized canonical directory name.
        Supply a distinct ID for each acquisition or replacement image.
    table_file
        H5AD with unique B-then-A observation prefixes. Defaults to the
        only top-level .h5ad file (case insensitive).
    barcode_positions_file
        Plain headerless TSV of position and eight DNA bases. Defaults to
        ``barcode_list.txt``. Both axes must cover 1 through N, N at most 50.
    tissue_image_file
        TIFF/BTF, PNG or JPEG override. Defaults to ``tissue_lowres_image.png``.
        An override or nondefault image option requires an image.
    image_alignment
        Separate frames by default. ``grid_extent`` asserts that the entire
        oriented grid fills the image edge to edge and requires both products.
    spot_inset
        Inset on each edge in grid cells, in [0, 0.5). Zero fills each cell.
        The centre must remain strictly inside the float64 square.
    data_axes
        Explicit TIFF source axes such as CYX. Defaults to file metadata.
    tiff_series
        Zero-based series, required for multiple series.
    tiff_level
        Stored level of the selected series, default 0. TIFF options require
        an explicit TIFF-family file.
    scale_factors
        Generated pyramid factors, ``"auto"`` from image chunks by default.
        Pass an empty sequence for the native grid only.
    chunks
        One size for all axes or a (c, y, x) tuple, default (1, 1024, 1024).
    path_policy
        ``"strict"`` keeps dataset links inside the root. ``"relaxed"`` allows
        staged symlinks to external artifacts.

    Returns
    -------
    SpatialData
        ``table`` has eager CSR X and optional CSR counts, linked to
        ``spot_squares`` by the complete ``spot_id`` in H5AD order. The
        ``spatial_grid`` embedding holds XY centres in ``dbit_<id>_grid``.
        Imported spatial values move to ``spatial_source``. The lazy CYX
        ``tissue_image`` has its own pixel frame. In ``attrs["spatialdata_io"]``,
        ``dataset`` identifies the acquisition. The ``spot_squares`` and
        ``tissue_image`` records in ``elements`` describe the selected grids.
        Joint reads record the alignment choice on the squares.

    Raises
    ------
    TypeError, ValueError
        A choice is invalid or conflicts with the requested products.
    FileNotFoundError
        A required file is absent.
    ReaderFormatError
        A selected layout, map, identifier or annotation is ambiguous or malformed.

    Warns
    -----
    UserWarning
        A derived name needs repair or duplicate sparse entries are summed.

    Notes
    -----
    Keep image files available until computation or writing finishes.
    PNG and JPEG reads decode the whole frame, even for small crops.

    X follows B and Y follows A, with centres half a cell below the
    one-based ordinals. Join by full observation ID and check off-diagonal
    landmarks before overlay.
    No physical calibration is inferred. Native AtlasXBrowser directories
    and three-column paired maps need separate preparation.

    References
    ----------
    - `DBiT-seq preprocessing and barcode maps
      <https://github.com/MingyuYang-Yale/DBiT-seq/tree/4487131b0ecfb1e490bf16829d7376ea5fbe1c9e>`_

    Examples
    --------
    Read the spots alone and inspect the first few grid centres in H5AD order.

    >>> from spatialdata_io import dbit
    >>> sdata = dbit("dataset", elements=("spots",))
    >>> sdata.attrs["spatialdata_io"]["elements"]["spot_squares"]["grid_axes"]
    ['B', 'A']
    >>> sdata.tables["table"].obsm["spatial_grid"][:2].tolist()
    [[0.5, 1.5], [1.5, 0.5]]
    """
    selected = select_elements(elements, get_args(Element))
    inset = _validate_options(dataset_id, image_alignment, spot_inset)
    override = validate_overrides(table_file, barcode_positions_file, tissue_image_file)
    options = make_image_options(
        data_axes=data_axes, tiff_series=tiff_series, scale_factors=scale_factors, chunks=chunks
    )
    validate_tiff_index(tiff_level, parameter="tiff_level", optional=False)
    if (override is None or override[1] != "tiff") and (data_axes is not None or tiff_series is not None or tiff_level):
        message = "data_axes, tiff_series and tiff_level require a TIFF-family tissue_image_file."
        raise ValueError(message)

    align = image_alignment == "grid_extent"
    raster = options.raster
    needs_image = (
        override is not None
        or align
        or raster.scale_factors != DEFAULT_SCALE_FACTORS
        or raster.chunks != DEFAULT_CHUNKS
    )
    needs_spots = table_file is not None or barcode_positions_file is not None or align or inset != _DEFAULT_INSET

    if isinstance(selected, frozenset):
        if needs_image and "tissue_image" not in selected:
            message = "Image options require tissue_image in elements."
            raise ValueError(message)
        if needs_spots and "spots" not in selected:
            message = "Table, barcode, spot_inset and grid_extent options require spots in elements."
            raise ValueError(message)
    elif selected is None and needs_image:
        selected = frozenset[Element](get_args(Element))

    layout = discover_layout(
        path,
        elements=selected,
        dataset_id=dataset_id,
        table_file=table_file,
        barcode_positions_file=barcode_positions_file,
        image_override=override,
        path_policy=path_policy,
    )
    if selected == "all":
        if needs_image and layout.image is None:
            message = "Image options require a tissue_image, but none was found."
            raise ValueError(message)
        if needs_spots and not isinstance(layout, SpotsLayout):
            message = "Spot options require spots, but no H5AD was found."
            raise ValueError(message)
    return _read_products(layout, options, tiff_level=tiff_level, image_alignment=image_alignment, inset=inset)


def _read_products(
    layout: SpotsLayout | ImageOnlyLayout,
    options: ImageOptions,
    *,
    tiff_level: int,
    image_alignment: Literal["unregistered", "grid_extent"],
    inset: float,
) -> SpatialData:
    """Establish the native image grid before loading expression and linking spots."""
    images = {}
    shapes = {}
    tables = {}
    records: dict[str, JsonValue] = {}
    grid = None
    if layout.image is not None:
        images["tissue_image"], grid = read_image(
            layout.image, layout.dataset_id, options=options, tiff_level=tiff_level
        )
        records["tissue_image"] = grid.metadata()

    warning = None
    if isinstance(layout, SpotsLayout):
        tables["table"], shapes[SQUARES], side, duplicates = read_spots(
            layout, spot_inset=inset, aligned_image=grid if image_alignment == "grid_extent" else None
        )
        squares: dict[str, JsonValue] = {"grid_side": side, "grid_axes": ["B", "A"], "spot_inset": inset}
        if grid is not None:
            squares["image_alignment"] = image_alignment
        records[SQUARES] = squares
        if duplicates:
            warning = f"dbit {layout.table.name}: " + "; ".join(map(str, duplicates))

    result = SpatialData(images=images, shapes=shapes, tables=tables)
    metadata = set_reader_provenance(result.attrs, reader="dbit")
    metadata["dataset"] = {"dataset_id": layout.dataset_id}
    metadata["elements"] = records

    if warning:
        warn_user(warning)
    return result
