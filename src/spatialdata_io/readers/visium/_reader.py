"""Read requested classic Visium products from a single Space Ranger library.

A spot product always comprises the sparse table and its barcode-indexed
circles. The matrix determines the population. Image requests are independent
of counts, and the original can stand alone without a scale document. When
selected together, products share the same pixel registration and optional
physical calibration. Inspect the original before building previews or
spots so both can use its native grid and any verified OME spacing.

Counts and positions load eagerly, while image pixels remain lazy.
Dataset identity names frames and metadata only.

References
----------
- `10x Genomics, Space Ranger spatial outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
- `10x Genomics, Space Ranger feature-barcode matrices
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/space-ranger-feature-barcode-matrices>`_
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, get_args

from spatialdata import SpatialData

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils.elements import select_elements
from spatialdata_io.readers._utils.errors import SourceIdentity, reading
from spatialdata_io.readers._utils.image.options import make_image_options
from spatialdata_io.readers._utils.image.raster import image_format
from spatialdata_io.readers._utils.names import validate_element_name
from spatialdata_io.readers._utils.provenance import set_reader_provenance
from spatialdata_io.readers.visium._geometry import CIRCLES, Grid, pixel_frame
from spatialdata_io.readers.visium._images import read_fullres, read_previews
from spatialdata_io.readers.visium._layout import Element, SpatialLayout, discover_layout
from spatialdata_io.readers.visium._metadata import dataset_metadata, read_scale_factors
from spatialdata_io.readers.visium._tables import build_spots

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from spatialdata_io.readers._utils.image.options import ImageOptions
    from spatialdata_io.readers.visium._layout import VisiumLayout


def visium(  # noqa: PLR0913 - Explicit format choices.
    path: str | Path,
    *,
    elements: Sequence[Element] | Literal["all"] | None = None,
    dataset_id: str | None = None,
    counts_source: str | Path | None = None,
    fullres_image_file: str | Path | None = None,
    make_var_names_unique: bool = True,
    data_axes: str | None = None,
    tiff_series: int | None = None,
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] = DEFAULT_CHUNKS,
    path_policy: Literal["strict", "relaxed"] = "strict",
) -> SpatialData:
    """Read one classic Visium library from 10x Genomics Space Ranger.

    For the default selection, pass the Space Ranger output directory containing
    the count matrix and ``spatial/``. The :doc:`Visium guide </readers/visium>`
    shows the 1.x and 2.0+ position files and how to calibrate a slide.
    For binned and segmented outputs see :func:`spatialdata_io.visium_hd`.

    Parameters
    ----------
    path
        Dataset directory. Relative file options resolve against this root.
    elements
        Pass ``"all"`` to discover available products, including previews
        when the spot matrix is absent.
        By default require ``spots``, discover available ``hires_image`` and
        ``lowres_image`` previews and include a supplied ``fullres_image``.
        An explicit sequence replaces the defaults. Every product must exist.
        Select ``spots`` for both the table and circles. Each image can stand
        alone. Previews require scale factors, the original needs only its file.
    dataset_id
        Library key in table metadata and prefix for pixel frames. Defaults to
        the HDF5 library ID, then the matrix filename prefix. Supply it when
        reading spots without either. Image-only reads use local frames by
        default. Use letters, digits, dots, underscores or hyphens, excluding
        ``.``, ``..``, ``_`` and names starting with ``__``.
    counts_source
        HDF5 file (``.h5`` or ``.hdf5``) or MEX directory for spots. The default
        prefers standard filtered HDF5, then MEX, then a single sample-prefixed
        filtered source. MEX members may independently be gzip-compressed.
        MEX requires ``features.tsv`` or ``features.tsv.gz``. Extra legacy
        ``genes.tsv`` and ``genes.tsv.gz`` files are ignored.
        Select raw counts explicitly to retain spots outside tissue.
    fullres_image_file
        Original TIFF, BigTIFF, BTF, PNG or JPEG. Required for ``fullres_image``.
        Explicit absolute source paths may lie outside the dataset.
    make_var_names_unique
        Append numeric suffixes to repeated feature names in ``var_names``.
        All columns retain source order and ``var["gene_ids"]`` keeps the
        original IDs. Select individual genes after reading. Setting this to
        ``False`` requires spots, including when using ``elements="all"``.
    data_axes
        Explicit TIFF source axes such as ``"CYX"``. Reassigning spatial
        axes disables physical calibration.
    tiff_series
        Zero-based series, required for multi-series TIFFs. Uses level zero.
    scale_factors
        Pyramid for the original. ``"auto"`` uses the chunk sizes. Use an empty
        sequence for one scale or specify integer reduction factors of at least
        two. Previews remain single-scale.
    chunks
        One positive size for every axis or C, Y, X sizes. The default is (1, 1024, 1024).
    path_policy
        ``"strict"`` confines discovered files and relative overrides to the
        root. ``"relaxed"`` allows symlinks to external targets.

    Returns
    -------
    SpatialData
        ``tables["table"]`` contains eager canonical CSR counts in matrix order.
        ``obs["spot_id"]`` matches the index of ``shapes["spot_circles"]`` and
        ``region`` names that element. Centres in ``obsm["spatial_pixels"]``
        are float64 XY in full-resolution pixels. Images are lazy CYX arrays
        with source dtypes and channel order. An original with verified equal
        OME X and Y spacing adds ``global`` and ``obsm["spatial"]`` in micrometres.
        When available, ``attrs["spatialdata_io"]["dataset"]`` holds the resolved
        ``dataset_id`` and its ``source`` records the Space Ranger release and
        HDF5 count matrix format version.

    Raises
    ------
    TypeError, ValueError
        If options are invalid, incompatible or missing a required library ID.
    FileNotFoundError, NotADirectoryError, IsADirectoryError
        If an input is missing or of the wrong kind.
    ReaderFormatError
        If selected artifacts are ambiguous, malformed or inconsistent.

    Warns
    -----
    UserWarning
        If the HDF5 matrix declares an unfamiliar format version.
        If a supplied OME original cannot establish isotropic XY calibration.
        If a derived library name or feature tag needs repair, or AnnData
        encounters duplicate symbols during name handling.

    Notes
    -----
    Keep input files available for deferred computation. TIFF reads use native
    storage segments. PNG and JPEG decode whole frames. No inputs are modified.
    Position row and column become Y and X respectively. The display radius
    is half the reported spot diameter. It does not establish physical units.

    References
    ----------
    - `Space Ranger spatial outputs
      <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
    - `Space Ranger feature-barcode matrices
      <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/space-ranger-feature-barcode-matrices>`_

    Examples
    --------
    Request the hires preview with the spot table and circles.

    >>> from spatialdata_io import visium
    >>> slide = visium("outs", elements=("spots", "hires_image"), dataset_id="slide")
    >>> slide.attrs["spatialdata_io"]["dataset"]["dataset_id"]
    'slide'
    >>> list(slide.images)
    ['hires_image']
    >>> slide.tables["table"].obsm["spatial_pixels"][:2].tolist()
    [[20.0, 10.0], [40.0, 30.0]]

    Select a gene by its source ID and inspect its feature name.

    >>> table = slide.tables["table"]
    >>> gene = table[:, table.var["gene_ids"].isin(["gene-id-a"]).to_numpy()]
    >>> gene.var_names.tolist()
    ['gene-a']

    Discover all available products. This run contains both previews.

    >>> complete = visium("outs", elements="all", dataset_id="slide")
    >>> sorted(complete.images)
    ['hires_image', 'lowres_image']
    """
    selected = select_elements(elements, get_args(Element))
    if dataset_id is not None:
        validate_element_name(dataset_id, parameter="dataset_id", reserved=("_",))
    if not isinstance(make_var_names_unique, bool):
        message = "make_var_names_unique must be a boolean."
        raise TypeError(message)

    if isinstance(selected, frozenset):
        if "spots" not in selected and (counts_source is not None or not make_var_names_unique):
            message = "counts_source and feature name options require spots."
            raise ValueError(message)
        if ("fullres_image" in selected) != (fullres_image_file is not None):
            message = "Select fullres_image and supply fullres_image_file together."
            raise ValueError(message)

    # The caller's suffix determines which image options apply before I/O.
    # A staged symlink can point to a file with a different suffix.
    original = fullres_kind = None
    if fullres_image_file is not None:
        fullres_kind = image_format(fullres_image_file, parameter="fullres_image_file")
        original = (fullres_image_file, fullres_kind)

    options = make_image_options(
        data_axes=data_axes, tiff_series=tiff_series, scale_factors=scale_factors, chunks=chunks
    )
    if fullres_kind != "tiff" and (options.data_axes is not None or options.tiff_series is not None):
        message = "data_axes and tiff_series require a TIFF-family fullres_image_file."
        raise ValueError(message)
    if fullres_kind is None and options.raster.scale_factors not in (DEFAULT_SCALE_FACTORS, ()):
        message = "scale_factors require fullres_image_file; the hires and lowres images stay single-scale."
        raise ValueError(message)

    layout = discover_layout(
        path,
        elements=selected,
        dataset_id=dataset_id,
        counts_source=counts_source,
        original=original,
        path_policy=path_policy,
    )
    return _read_products(layout, options, make_var_names_unique=make_var_names_unique)


def _read_products(layout: VisiumLayout, options: ImageOptions, *, make_var_names_unique: bool) -> SpatialData:
    """Build the selected elements in registration order and publish the library identity.

    An original can stand alone. For any Space Ranger product, share one
    grid between the previews and the linked spot pair. Only a selected
    HDF5 matrix can supply the producer release used in diagnostics.
    """
    # Only discovery can reveal that a valid "all" request has images alone.
    spots = layout.spots if isinstance(layout, SpatialLayout) else None
    if spots is None and not make_var_names_unique:
        message = "Feature name options require spots."
        raise ValueError(message)

    version = spots.version if spots else None
    images = {}
    reference = spacing = None
    if layout.fullres_image is not None:
        images["fullres_image"], reference, spacing = read_fullres(
            layout.fullres_image, options=options, frame=pixel_frame(layout.dataset_id), version=version
        )

    shapes = {}
    tables = {}
    if isinstance(layout, SpatialLayout):
        # Even without previews, circles need the radius and both preview transforms.
        with reading(SourceIdentity("visium", "scale factors", version), layout.scale_factors):
            scales = read_scale_factors(layout.scale_factors)
        grid = Grid(layout.dataset_id, scales, spacing)
        images.update(read_previews(layout, grid, reference=reference, raster=options.raster))
        if spots is not None:
            shapes[CIRCLES], tables["table"] = build_spots(spots, grid, make_var_names_unique=make_var_names_unique)

    result = SpatialData(images=images, shapes=shapes, tables=tables)
    metadata = set_reader_provenance(result.attrs, reader="visium")
    if dataset := dataset_metadata(layout.dataset_id, spots.metadata if spots else None):
        metadata["dataset"] = dataset
    return result
