"""Read selected products of one registered, processed ISS field.

ISS describes a family of techniques. This experimental reader supports the
file roles exemplified by the Cartana release below, without inferring a
producer version or deriving identities from paths.

References
----------
Tong Li, Cartana ISS example, https://zenodo.org/records/10887810
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, get_args

from spatialdata import SpatialData

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.experimental.iss._layout import LABELS, Element, SegmentedField, discover_layout
from spatialdata_io.experimental.iss._rasters import read_rasters
from spatialdata_io.experimental.iss._tables import read_table
from spatialdata_io.readers._utils.elements import select_elements
from spatialdata_io.readers._utils.errors import warn_user
from spatialdata_io.readers._utils.image.axes import validate_data_axes
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.provenance import set_reader_provenance

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


def _selection(
    elements: Sequence[Element] | Literal["all"] | None,
    *,
    label_id_column: str | None,
    make_var_names_unique: bool,
    data_axes: str | None,
) -> frozenset[Element] | Literal["all"]:
    """Resolve required products and reject options that would have no effect.

    Table rows refer to segmentation labels. An explicit table selection
    must therefore include the mask, even when intensities are omitted.
    """
    selection = select_elements(elements, get_args(Element))
    selected = selection if isinstance(selection, frozenset) else frozenset[Element](get_args(Element))
    if "table" in selected and LABELS not in selected:
        message = "table requires cell_labels in elements."
        raise ValueError(message)

    if not isinstance(make_var_names_unique, bool):
        message = "make_var_names_unique must be a boolean."
        raise TypeError(message)
    if label_id_column is not None and not isinstance(label_id_column, str):
        message = "label_id_column must be a string or None."
        raise TypeError(message)
    if label_id_column in ("", "region"):
        message = "label_id_column must be nonempty and cannot be 'region'."
        raise ValueError(message)
    if "table" not in selected and (label_id_column is not None or not make_var_names_unique):
        message = "label_id_column and disabling make_var_names_unique require table in elements."
        raise ValueError(message)
    if data_axes is not None and "fullres_image" not in selected:
        message = "data_axes requires fullres_image in elements."
        raise ValueError(message)
    return "all" if selection == "all" else selected


def iss(  # noqa: PLR0913, RUF100
    path: str | Path,
    *,
    elements: Sequence[Element] | Literal["all"] | None = None,
    fullres_image_file: str | Path | None = None,
    cell_labels_file: str | Path | None = None,
    table_file: str | Path | None = None,
    make_var_names_unique: bool = True,
    label_id_column: str | None = None,
    data_axes: str | None = None,
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] = DEFAULT_CHUNKS,
    path_policy: Literal["strict", "relaxed"] = "strict",
) -> SpatialData:
    """Read an experimental 2D in situ sequencing field.

    Supply registered rasters and verify that the table IDs correspond
    to the intended cells. The mask can contain extra cells. See the
    :doc:`ISS guide </readers/iss>` for field layout and label identifiers.

    Parameters
    ----------
    path
        Dataset directory. Relative file options resolve here. Absolute
        overrides can point elsewhere.
    elements
        Discover available files with ``"all"``. An image or mask can stand
        alone. A table always requires its mask.
        By default require all three products. A nonempty sequence replaces
        the default and requires exactly those keys. Choose ``fullres_image``,
        ``cell_labels`` or ``table``. Include ``cell_labels`` with ``table``.
    fullres_image_file
        Intensity TIFF. Defaults to ``raw.ome.tif``.
    cell_labels_file
        Integer segmentation TIFF. Defaults to ``label.ome.tif``. Zero is
        background. Both TIFF options accept .tif, .tiff or .btf.
    table_file
        AnnData ``.h5ad`` containing expression ``X``. Defaults to ``iss.h5ad``.
    make_var_names_unique
        By default suffix repeated feature names in order. False keeps
        duplicates and AnnData's warning.
    label_id_column
        Exact source obs column of non-null integer label values, before
        name repair. By default parse ASCII decimal observation names
        (leading zeros allowed). IDs must be unique, positive and fit the
        mask dtype. Pixel membership is a caller assertion.
    data_axes
        Override the image's declared axes, for example ``"CYX"`` to assert
        that a stack contains channels. C and S both mean channels. Moving X
        or Y requires image-only selection and discards physical calibration.
    scale_factors
        Integer factors of at least two for generated levels, empty for
        native resolution only. The default ``"auto"`` uses output chunks.
        With 64-bit masks only automatic single scale or empty factors work.
    chunks
        Positive integer or CYX tuple, default ``(1, 1024, 1024)``.
        Labels use YX. A small crop may require a full-width strip.
    path_policy
        Strict confines relative artifacts to the dataset root. Relaxed
        permits staged symlinks to external files. Neither permits relative
        parent traversal outside the root.

    Returns
    -------
    SpatialData
        Selected elements in source order within each product.

        - ``images["fullres_image"]`` holds lazy CYX intensities with declared
          RGB(A), OME or positional channel names.
        - ``labels["cell_labels"]`` holds lazy integer YX values.
        - ``tables["table"]`` holds eager expression linked by categorical
          ``region`` and unsigned ``label_id`` (mask width, minimum 16 bits).
          ``X`` and optional ``layers["counts"]`` become canonical CSR arrays. Imported
          ``obsm["spatial"]`` moves unchanged to ``spatial_source`` without
          inferred units. Other layers and annotations retain source values.

        A complete selected OME XY spacing maps both rasters from the local
        pixel edge origin to ``global`` in micrometres. Otherwise they use
        identity to ``image_pixels``. Reader and package version are recorded.

    Raises
    ------
    TypeError, ValueError
        Invalid options or incompatible selections.
    ReaderFormatError, RasterFormatError
        Malformed input, including incompatible grids, unsupported mask
        encoding, conflicting storage keys and invalid IDs.
    FileNotFoundError, NotADirectoryError, IsADirectoryError
        A required path is missing or of the wrong kind.

    Warns
    -----
    UserWarning
        If selected rasters lack a usable OME XY calibration.
        Invalid obs, var or top-level uns names are repaired. Duplicate
        sparse entries are summed with one summary after successful assembly.

    Notes
    -----
    Each TIFF must have one series with top-left orientation. Only level
    zero supplies pixels. Keep sources available until computation or
    writing finishes.

    References
    ----------
    Tong Li, Cartana ISS example, https://zenodo.org/records/10887810

    Examples
    --------
    Inspect the mask labels linked to the two annotated cells in this field.

    >>> from spatialdata_io.experimental import iss
    >>> sdata = iss("field", elements=("cell_labels", "table"))
    >>> sdata.tables["table"].obs[["region", "label_id"]].head(2).to_dict("list")
    {'region': ['cell_labels', 'cell_labels'], 'label_id': [7, 2]}

    To inspect the raw channels without loading the annotations, select the
    image alone at native resolution. This image has no XY calibration, so
    the reader warns that its coordinates remain in pixels.

    >>> raw = iss("field", elements=("fullres_image",), scale_factors=())
    >>> raw.images["fullres_image"].c.values.tolist()
    ['DAPI', 'CD3', 'CD4']
    """
    selected = _selection(
        elements, label_id_column=label_id_column, make_var_names_unique=make_var_names_unique, data_axes=data_axes
    )
    axes = validate_data_axes(data_axes)
    raster = make_raster_options(scale_factors, chunks)

    layout = discover_layout(
        path,
        elements=selected,
        fullres_image_file=fullres_image_file,
        cell_labels_file=cell_labels_file,
        table_file=table_file,
        path_policy=path_policy,
    )
    if layout.image is None and data_axes is not None:
        message = "data_axes requires fullres_image."
        raise ValueError(message)
    if (label_id_column is not None or not make_var_names_unique) and (
        not isinstance(layout, SegmentedField) or layout.table is None
    ):
        message = "label_id_column and disabling make_var_names_unique require table."
        raise ValueError(message)
    image, mask = read_rasters(
        layout.image, layout.labels if isinstance(layout, SegmentedField) else None, data_axes=axes, raster=raster
    )

    tables = {}
    warning = None
    if isinstance(layout, SegmentedField) and layout.table is not None:
        if mask is None:
            message = "ISS table cannot be linked without its selected mask."
            raise RuntimeError(message)
        tables["table"], duplicates = read_table(
            layout.table,
            region=LABELS,
            label_id_column=label_id_column,
            label_dtype=mask.dtype,
            make_var_names_unique=make_var_names_unique,
        )
        if duplicates:
            warning = f"iss {layout.table.name}: " + "; ".join(map(str, duplicates))

    result = SpatialData(
        images={"fullres_image": image} if image is not None else {},
        labels={LABELS: mask.model} if mask is not None else {},
        tables=tables,
    )
    set_reader_provenance(result.attrs, reader="iss")
    # Only report merged sparse entries after the linked result is complete.
    if warning:
        warn_user(warning)
    return result
