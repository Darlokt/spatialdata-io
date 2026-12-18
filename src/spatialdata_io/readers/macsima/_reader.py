"""Read co-registered MACSima measurements from processed MACS iQ View exports.

Each selected region contributes independently requested images and unlinked
channel tables. Inspection and annotation handling are eager. Image data
remain lazy. Product provenance follows the emitted C axis or table index,
including positions where the source lacks a document UUID.

References
----------
- `Miltenyi Biotec, MACS iQ View processing and registration
  <https://static.miltenyibiotec.com/asset/150655405641/document_pqr9fnu8q962n9lcl510jc9j7u/MACS_iQ_View_Analysis_Software_MACSima_Imaging_Platform_appnote#page=1>`_
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, get_args

from spatialdata import SpatialData

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils.elements import select_elements
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.names import colliding_element_names
from spatialdata_io.readers._utils.provenance import set_reader_provenance
from spatialdata_io.readers.macsima._images import make_images
from spatialdata_io.readers.macsima._layout import Element, discover_layout
from spatialdata_io.readers.macsima._schemas import MAX_ID
from spatialdata_io.readers.macsima._tables import make_channel_table

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from anndata import AnnData
    from xarray import DataArray, DataTree

    from spatialdata_io.readers._utils.image.options import RasterOptions
    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers.macsima._images import Padding
    from spatialdata_io.readers.macsima._layout import MacsimaLayout, Region


def _selection[T: (str, int)](name: str, items: Sequence[T] | None, kind: type[T]) -> frozenset[T] | None:
    """Validate a nonempty set of distinct selectors, excluding booleans from numeric IDs."""
    if items is None:
        return None
    if (
        isinstance(items, str | bytes)
        or not isinstance(items, Sequence)
        or any(isinstance(i, bool) or not isinstance(i, kind) for i in items)
    ):
        message = f"{name} must be a sequence of {kind.__name__} values."
        raise TypeError(message)
    values = frozenset(items)
    if not values or len(values) != len(items):
        message = f"{name} must be nonempty and contain distinct values."
        raise ValueError(message)
    return values


def _choice(name: str, value: str, choices: tuple[str, ...]) -> None:
    """Require one of the reader's literal option spellings."""
    if not isinstance(value, str):
        message = f"{name} must be a string."
        raise TypeError(message)
    if value not in choices:
        message = f"{name} must be one of {choices}, found {value!r}."
        raise ValueError(message)


def _products(elements: Sequence[Element] | Literal["all"] | None, marker: str | None) -> tuple[Element, ...]:
    """Keep product order independent of the request and restrict marker selection to nuclear products."""
    selection = select_elements(elements, get_args(Element))
    if selection is None:
        selected = frozenset[Element](("fullres_image", "channel_table"))
    else:
        selected = frozenset[Element](get_args(Element)) if selection == "all" else selection
    if marker is not None:
        if not isinstance(marker, str):
            message = "nuclei_marker must be a string."
            raise TypeError(message)
        if not marker.strip() or selected.isdisjoint(("nuclei_image", "nuclei_channel_table")):
            message = "nuclei_marker requires a nonblank marker and a nuclear product."
            raise ValueError(message)
    return tuple(e for e in get_args(Element) if e in selected)


def _region_names(layout: str, regions: Sequence[str] | None) -> frozenset[str] | None:
    """Restrict region filters to visible immediate subdirectories of a multi-region export."""
    _choice("layout", layout, ("single_region", "multiple_regions"))
    names = _selection("regions", regions, str)
    if names and (
        layout != "multiple_regions"
        or any(not name or name.startswith(".") or name == "__MACOSX" or "/" in name or "\\" in name for name in names)
    ):
        message = "regions requires visible immediate folder names in layout='multiple_regions'."
        raise ValueError(message)
    return names


def _tables(region: Region, products: tuple[Element, ...]) -> dict[str, AnnData]:
    """Interpret shared channels once and build independent tables in each product's channel order."""
    rows = {}
    tables = {}
    for product in products:
        if product not in ("channel_table", "nuclei_channel_table"):
            continue
        indices = region.indices(product)
        for i in indices:
            if i not in rows:
                channel = region.channels[i]
                rows[i] = channel.source.table_row(channel.marker, channel.image_type)
        tables[region.key(product)] = make_channel_table(
            [region.channels[i].name for i in indices], [rows[i] for i in indices]
        )
    return tables


def _metadata_values(values: Iterable[str | None]) -> list[JsonValue]:
    """List each declared producer or version label once in lexical order."""
    return [*sorted({value for value in values if value})]


def _provenance(
    region: Region, products: tuple[Element, ...], versions: set[str | None], padding: dict[int, Padding]
) -> dict[str, JsonValue]:
    """Associate each output label with its source UUID and summarize only emitted measurements."""
    emitted: set[int] = set()
    by_product: dict[str, JsonValue] = {}
    for product in products:
        indices = region.indices(product)
        emitted.update(indices)
        channels: list[JsonValue] = []
        for i in indices:
            channel = region.channels[i]
            entry: dict[str, JsonValue] = {"name": channel.name, "file_uuid": channel.source.file_uuid}
            if channel.image_type is None:
                entry["unrecognized_image_type"] = channel.source.scan
            if product.endswith("_image") and i in padding:
                entry["padding_yx"] = [list(pair) for pair in padding[i]]
            channels.append(entry)
        by_product[region.key(product)] = {"channels": channels}

    sources = [region.channels[i].source for i in emitted]
    formats = {s.metadata_version for s in sources}
    versions.update(formats)
    record: dict[str, JsonValue] = {
        "folder": region.name,
        "profile": region.channels[0].source.acquisition.profile,
        "software_versions": _metadata_values(s.software for s in sources),
        "format_versions": _metadata_values(formats),
        "preprocessors": _metadata_values(s.preprocessor for s in sources),
        "preprocessor_versions": _metadata_values(s.preprocessor_version for s in sources),
        "products": by_product,
    }
    if "fullres_image" in products or "nuclei_image" in products:
        record.update(frame=region.frame, unit="µm")
    return record


def _assemble(layout: MacsimaLayout, products: tuple[Element, ...], raster: RasterOptions) -> SpatialData:
    """Report a format version only if all emitted channels share one declaration."""
    duplicates = colliding_element_names(r.key(e) for r in layout.regions for e in products)
    if duplicates:
        message = f"Expected distinct product keys. Found collisions {duplicates}."
        failure = ReaderFormatError(message)
        add_source_note(failure, SourceIdentity("macsima", "element keys"), layout.root.path)
        raise failure

    images: dict[str, DataArray | DataTree] = {}
    tables: dict[str, AnnData] = {}
    versions: set[str | None] = set()
    regions: dict[str, JsonValue] = {}
    for region in layout.regions:
        available = tuple(p for p in products if region.indices(p))
        tables.update(_tables(region, available))
        region_images, padding = make_images(region, available, raster)
        images.update(region_images)
        regions[region.region_id] = _provenance(region, available, versions, padding)

    result = SpatialData(images=images, tables=tables)
    set_reader_provenance(result.attrs, reader="macsima", format_version=versions.pop() if len(versions) == 1 else None)
    result.attrs["macsima"] = {"regions": regions}
    return result


def macsima(  # noqa: PLR0913 - Independent scientific and raster options.
    path: str | Path,
    *,
    elements: Sequence[Element] | Literal["all"] | None = None,
    layout: Literal["single_region", "multiple_regions"] = "single_region",
    regions: Sequence[str] | None = None,
    cycles: Sequence[int] | None = None,
    nuclei_marker: str | None = None,
    channel_names: Literal["marker", "cycle_marker"] = "marker",
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] = DEFAULT_CHUNKS,
    path_policy: Literal["strict", "relaxed"] = "strict",
) -> SpatialData:
    """Read processed, co-registered MACSima OME-TIFFs from MACS iQ View.

    Supply one self-contained, single-plane TIFF per measurement. The
    reader builds the channel table from OME annotations. See the
    :doc:`MACSima guide </readers/macsima>` for single and multiple regions.
    Supported profiles use the Image annotations ``MICS cycle type``
    (observed in OMAP-10) or ``ScanType`` (OMAP-23). Raw acquisitions
    and experiment backups are outside this contract.

    Parameters
    ----------
    path
        Directory containing processed regions or channel files.
    elements
        Pass ``"all"`` to include nuclear products wherever the stain remains
        after cycle filtering. If supplied, the marker must occur in every region.
        By default require both ``fullres_image`` and ``channel_table``.
        A nonempty sequence replaces the defaults. Each product is
        independent and required in every selected region. Request
        ``nuclei_image`` or ``nuclei_channel_table`` for nuclear stains.
    layout
        ``"single_region"`` reads one region recursively. With
        ``"multiple_regions"`` each visible immediate subdirectory
        represents a separate region. Files at the root are ignored.
    regions
        Exact immediate directory names in multiple-region mode.
        Omit to include all regions with TIFFs.
    cycles
        Nonnegative integer cycle IDs, required in every selected region.
        Omit to include all cycles. Nuclear selection follows this filter.
    nuclei_marker
        Exact stain marker from ``var["marker"]`` after cycle selection.
        Pass ``"DAPI"`` (the default) even when the channel label is
        ``"R1 DAPI"``. Requires a nuclear product. Bleach, autofluorescence
        and unknown acquisition types remain in the full products only.
    channel_names
        ``"marker"`` uses marker names. ``"cycle_marker"`` prefixes
        ``R<cycle>`` and a space. Bleach adds ``_background``. Repeats receive
        suffixes ``(1)``, ``(2)``, and so on before deriving nuclear products.
    scale_factors
        ``"auto"`` generates levels according to image and chunk size.
        Supply successive integer factors of at least two or ``()`` for
        native resolution only. Table-only requests use the default.
    chunks
        One positive size or a ``(c, y, x)`` tuple, by default
        ``(1, 1024, 1024)``. Table-only requests use the default.
    path_policy
        ``"strict"`` keeps resolved sources inside the dataset root.
        ``"relaxed"`` permits staged links to external sources.

    Returns
    -------
    SpatialData
        Each requested key names a lazy CYX image in the original dtype or
        an independent unlinked AnnData with zero observations, no ``X`` and one
        ``var`` row per channel. Multiple regions prefix keys with
        ``region_001_``, ``region_002_``, etc., in lexical directory order
        before filtering. Automatically skipped empty folders retain their
        ordinals. The corresponding records under
        ``attrs["macsima"]["regions"]`` give per-product labels and source
        UUIDs in output order. Padded planes record ``padding_yx`` as
        ``[[top, bottom], [left, right]]`` in native pixels. Unrecognized
        codes appear under ``unrecognized_image_type``. A single region
        uses record ``region_001``.

    Raises
    ------
    TypeError
        An option has the wrong type.
    ValueError
        A selection is empty, repeated, incompatible or unavailable.
    ReaderFormatError, RasterFormatError
        Malformed TIFF or OME metadata, conflicting acquisition annotations,
        an invalid local plane mapping or incompatible grids.
    OSError
        A required file or directory cannot be accessed.

    Warns
    -----
    UserWarning
        A preview or empty region was skipped, an unknown acquisition
        code was preserved, some planes lacked positions while others
        declared them, or the image required zero-padding.

    Notes
    -----
    The reader inspects headers eagerly and orders measurements by cycle,
    marker with bleach suffix and logical path. Images require a common
    dtype and matching square pixel sizes in µm or nm. Integral XY pixel
    positions locate the upper left plane corners. An absent pair means
    (0, 0). Planes are lazily zero-padded to their union, with the minimum
    X and Y as the local origin. Nuclear stains share the full image grid
    when both images are requested. Otherwise only the requested image
    planes determine the grid. Scale maps pixel centres to micrometres
    in ``global`` or the independent region frame, such as ``region_002``.
    Table-only reads need no physical calibration. Unknown acquisition
    codes retain their original text in ``image_type``. Table columns are
    ``marker``, ``cycle`` (uint64),
    ``image_type``, ``well``, ``roi_id`` (nullable UInt64), ``fluorophore``,
    ``clone`` and ``exposure_ms`` (float64). Keep TIFFs available until
    lazy reads or writes finish. A compressed strip may span a whole plane.

    References
    ----------
    - `Miltenyi Biotec, processing and registration in MACS iQ View
      <https://static.miltenyibiotec.com/asset/150655405641/document_pqr9fnu8q962n9lcl510jc9j7u/MACS_iQ_View_Analysis_Software_MACSima_Imaging_Platform_appnote#page=1>`_
    - `Miltenyi Biotec, MACSima Imaging System software manual, section 3.1.3
      <https://static.miltenyibiotec.com/asset/150655405641/document_1himiastl16uff4a1hnierro6n?content-disposition=inline#page=26>`_
    - `OMAP-10 <https://doi.org/10.5281/zenodo.18196366>`_ and
      `OMAP-23 <https://doi.org/10.5281/zenodo.18196452>`_ processed exports.

    Examples
    --------
    Read cycle 1 of region B in an experiment with directories A and B.

    >>> from spatialdata_io import macsima
    >>> sdata = macsima(
    ...     "experiment",
    ...     elements=("fullres_image", "channel_table"),
    ...     layout="multiple_regions",
    ...     regions=("B",),
    ...     cycles=(1,),
    ...     channel_names="cycle_marker",
    ...     scale_factors=(),
    ... )
    >>> channels = sdata.tables["region_002_channel_table"].var
    >>> channels.index.tolist()
    ['R1 CD3', 'R1 DAPI']

    Select the nuclear stain by its original marker and compare the
    cycle-prefixed label with the marker.

    >>> nuclear = macsima(
    ...     "experiment",
    ...     elements=("nuclei_channel_table",),
    ...     layout="multiple_regions",
    ...     regions=("B",),
    ...     cycles=(1,),
    ...     nuclei_marker="DAPI",
    ...     channel_names="cycle_marker",
    ... )
    >>> nuclear.tables["region_002_nuclei_channel_table"].var["marker"].to_dict()
    {'R1 DAPI': 'DAPI'}
    """
    products = _products(elements, nuclei_marker)
    folders = _region_names(layout, regions)
    selected = _selection("cycles", cycles, int)
    if selected and any(i < 0 or i > MAX_ID for i in selected):
        message = "cycles must be in uint64 range."
        raise ValueError(message)
    _choice("channel_names", channel_names, ("marker", "cycle_marker"))

    raster = make_raster_options(scale_factors, chunks)
    if not any(e.endswith("_image") for e in products) and (
        raster.scale_factors != DEFAULT_SCALE_FACTORS or raster.chunks != DEFAULT_CHUNKS
    ):
        message = "Nondefault scale_factors or chunks require an image."
        raise ValueError(message)

    nuclear = any(e.startswith("nuclei_") for e in products)
    discovered = discover_layout(
        path,
        layout=layout,
        regions=folders,
        cycles=selected,
        channel_names=channel_names,
        nuclei_marker=(nuclei_marker or "DAPI") if nuclear else None,
        optional_marker=elements == "all" and nuclei_marker is None,
        path_policy=path_policy,
    )
    return _assemble(discovered, products, raster)
