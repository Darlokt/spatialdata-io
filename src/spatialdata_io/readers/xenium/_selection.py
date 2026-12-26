"""Read selection polygons exported by Xenium Explorer.

CSV coordinates are in micrometres in the morphology image frame. GeoJSON
coordinates are pixels in the morphology or post-instrument image chosen
at export. The caller supplies the corresponding image transformation.
Read the file eagerly and close it before returning shapes indexed by
selection name.

References
----------
- `10x Genomics, Selecting multiple regions of interest
  <https://www.10xgenomics.com/support/software/xenium-explorer/latest/tutorials/xe-selecting-multiple-regions-of-interest>`_
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import shapely
from spatialdata.models import ShapesModel
from spatialdata.transformations import Affine, BaseTransformation, Identity

from spatialdata_io.readers._explorer.transforms import invertible_xy
from spatialdata_io.readers._utils.csv.header import csv_header
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.geometry.geojson import geojson_polygons
from spatialdata_io.readers._utils.geometry.policy import (
    invalid_geometry_mask,
    raise_invalid_geometries,
    validate_invalid_geometry_policy,
)
from spatialdata_io.readers._utils.metadata.json import read_json_object
from spatialdata_io.readers._utils.paths.artifacts import require_file
from spatialdata_io.readers.xenium._schemas import SELECTION_TYPES, STRING_DTYPE

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.geometry.policy import InvalidGeometryPolicy
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_NAME_PREFIX = "#Selection name:"
_MIN_VERTICES = 3
_COMMENT_LINES = 2
_CONTEXT = SourceIdentity("xenium", "Explorer selection")
_ANNOTATED_CSV = ("Selection", "X", "Y", "Class", "Color")
_EXPECTED_CSV = "two '#' comment lines, then 'Selection,X,Y,Class,Color', 'Selection,X,Y' or 'X,Y' records"
_EXPECTED_GEOJSON = "a Xenium Explorer FeatureCollection of named, colored Polygon annotations with finite XY rings"
_XY_AXES = ("x", "y")
_RGB_CHANNELS = 3
_MAX_COLOR_CHANNEL = 255


def _selection_name(header: tuple[str, ...], comment: str) -> str | None:
    """Resolve the single-selection and named-selection header conventions."""
    if header in (("Selection", "X", "Y"), _ANNOTATED_CSV):
        return None
    if header != ("X", "Y"):
        message = f"Expected {_EXPECTED_CSV}. Found header {list(header)!r}."
        raise ReaderFormatError(message)
    name = comment.removeprefix(_NAME_PREFIX).strip()
    if not comment.startswith(_NAME_PREFIX) or not name:
        message = f"Expected {_EXPECTED_CSV}. Found comment {comment!r} without a selection name."
        raise ReaderFormatError(message)
    return name


def _csv_annotations(frame: gpd.GeoDataFrame, table: pa.Table, starts: list[int]) -> None:
    """Keep the constant class and color fields of each selection."""
    rows = pa.array(starts, type=pa.int64())
    ends = [*starts[1:], table.num_rows]
    for source, column in (("Class", "annotation_class"), ("Color", "color")):
        values = table[source]
        selected = values.take(rows)
        for row, (start, end, value) in enumerate(zip(starts, ends, selected, strict=True)):
            equal = pc.call_function("equal", [values.slice(start, end - start), value])
            if not pc.call_function("all", [equal]).as_py():
                message = f"Expected {_EXPECTED_CSV}. Found selection {frame.index[row]!r} with inconsistent {source}."
                raise ReaderFormatError(message)
        frame[column] = pd.Series(selected, index=frame.index, dtype=STRING_DTYPE)


def _read_csv(path: ArtifactFile) -> gpd.GeoDataFrame:
    """Read typed records, grouping contiguous vertices and annotations by name.

    Read the name from the leading comment or the Selection field,
    depending on the header. Each selection needs at least three distinct
    vertices in morphology micrometres and a single contiguous run.
    """
    with reading(_CONTEXT, path):
        with open_csv_stream(path) as handle:
            comments = [handle.readline().decode("utf-8-sig").rstrip("\r\n") for _ in range(_COMMENT_LINES)]
            if not all(comment.startswith("#") for comment in comments):
                message = f"Expected {_EXPECTED_CSV}. Found records without two leading comment lines."
                raise ReaderFormatError(message)
            header = csv_header(handle)
            single_name = _selection_name(header, comments[0])
            # Arrow reads the header again, so a header-only file is an empty table.
            handle.seek(0)
            table = pacsv.read_csv(
                handle,
                read_options=pacsv.ReadOptions(skip_rows=_COMMENT_LINES),
                convert_options=pacsv.ConvertOptions(
                    column_types=SELECTION_TYPES,
                    include_columns=list(header),
                    null_values=[],
                    strings_can_be_null=False,
                ),
            )

        if not table.num_rows:
            message = f"Expected {_EXPECTED_CSV}. Found a header without records."
            raise ReaderFormatError(message)
        names = [single_name] if single_name is not None else table["Selection"].to_pylist()
        vertices = np.column_stack([table["X"].to_numpy(), table["Y"].to_numpy()])
        if "" in names or not np.isfinite(vertices).all():
            message = f"Expected {_EXPECTED_CSV}. Found unnamed selections or nonfinite coordinates."
            raise ReaderFormatError(message)

        starts = [index for index, name in enumerate(names) if index == 0 or names[index - 1] != name]
        index = pd.Index([names[start] for start in starts], dtype="str", name="selection")
        if not index.is_unique:
            message = "Expected contiguous rows per selection. Found a selection name in several runs."
            raise ReaderFormatError(message)

        ends = [*starts[1:], table.num_rows]
        polygons = []
        for name, start, end in zip(index, starts, ends, strict=True):
            ring = vertices[start:end]
            if len(np.unique(ring, axis=0)) < _MIN_VERTICES:
                message = (
                    f"Expected polygonal selections. Found selection {name!r} with fewer than three distinct vertices."
                )
                raise ReaderFormatError(message)
            polygons.append(shapely.Polygon(ring))

    frame = gpd.GeoDataFrame(geometry=gpd.GeoSeries(polygons, index=index))
    if header == _ANNOTATED_CSV:
        _csv_annotations(frame, table, starts)
    return frame


def _geojson_object(value: object, *, member: str) -> dict[str, object]:
    """Require a named object from the decoded Explorer feature collection."""
    if type(value) is not dict:
        message = f"Expected {_EXPECTED_GEOJSON}. Found {member} without an object."
        raise ReaderFormatError(message)
    # read_json_object decodes all objects as dictionaries with text keys.
    return cast("dict[str, object]", value)


def _hex_color(color: object, *, member: str) -> str:
    """Represent an RGB triplet without losing any of its channel values."""
    if (
        type(color) is not list
        or len(color) != _RGB_CHANNELS
        or any(type(value) is not int or not 0 <= value <= _MAX_COLOR_CHANNEL for value in color)
    ):
        message = f"Expected {_EXPECTED_GEOJSON}. Found invalid {member} RGB color."
        raise ReaderFormatError(message)
    return "#" + "".join(f"{value:02x}" for value in color)


def _z_plane(geometry: dict[str, object], *, feature: int) -> int | None:
    """Read an optional uint32 z-plane index from the polygon geometry."""
    if "plane" not in geometry:
        return None
    plane = _geojson_object(geometry["plane"], member=f"feature {feature} plane")
    z = plane.get("z")
    if plane.keys() != {"z"} or type(z) is not int or not 0 <= z < 2**32:
        message = (
            f"Expected a geometry plane containing one uint32 z value. "
            f"Found feature {feature} with unsupported geometry plane {plane!r}."
        )
        raise ReaderFormatError(message)
    return z


def _annotation_class(properties: dict[str, object], *, feature: int) -> tuple[str | None, str | None]:
    """Read the optional Explorer class name and its RGB color."""
    if "classification" not in properties:
        return None, None
    label = _geojson_object(properties["classification"], member=f"feature {feature} classification")
    name = label.get("name")
    if not isinstance(name, str) or not name:
        message = f"Expected {_EXPECTED_GEOJSON}. Found feature {feature} without a class name."
        raise ReaderFormatError(message)
    return name, _hex_color(label.get("color"), member=f"feature {feature} class")


def _read_geojson(path: ArtifactFile) -> gpd.GeoDataFrame:
    """Read Explorer's exported polygon and top-level annotation properties.

    Require one exterior ring per uniquely named annotation. Keep XY
    vertices in export-image pixels and preserve any Z plane as metadata.
    The caller applies the validity policy after checking the entire file.
    """
    with reading(_CONTEXT, path):
        document = read_json_object(path)
        features = document.get("features")
        if document.get("type") != "FeatureCollection" or type(features) is not list or not features:
            message = f"Expected {_EXPECTED_GEOJSON}. Found no nonempty FeatureCollection."
            raise ReaderFormatError(message)

        names: list[str] = []
        colors: list[str] = []
        classes: list[str | None] = []
        class_colors: list[str | None] = []
        planes: list[int | None] = []
        geometries: list[dict[str, object]] = []

        for index, item in enumerate(features):
            feature = _geojson_object(item, member=f"feature {index}")
            geometry = _geojson_object(feature.get("geometry"), member=f"feature {index} geometry")
            properties = _geojson_object(feature.get("properties"), member=f"feature {index} properties")
            name = properties.get("name")
            if (
                feature.get("type") != "Feature"
                or geometry.get("type") != "Polygon"
                or properties.get("objectType") != "annotation"
                or not isinstance(name, str)
                or not name
            ):
                message = f"Expected {_EXPECTED_GEOJSON}. Found malformed feature {index}."
                raise ReaderFormatError(message)

            names.append(name)
            colors.append(_hex_color(properties.get("color"), member=f"feature {index}"))

            coordinates = geometry.get("coordinates")
            if type(coordinates) is list and len(coordinates) > 1:
                message = (
                    f"Expected one closed 2D ring per Explorer annotation. "
                    f"Found selection {name!r} with interior rings."
                )
                raise ReaderFormatError(message)
            geometries.append(geometry)
            planes.append(_z_plane(geometry, feature=index))
            class_name, class_color = _annotation_class(properties, feature=index)
            classes.append(class_name)
            class_colors.append(class_color)

        try:
            index = pd.Index(names, dtype="str", name="selection")
            columns = {"color": pd.Series(colors, index=index, dtype=STRING_DTYPE)}
            if any(name is not None for name in classes):
                columns["annotation_class"] = pd.Series(classes, index=index, dtype=STRING_DTYPE)
                columns["annotation_class_color"] = pd.Series(class_colors, index=index, dtype=STRING_DTYPE)
        except UnicodeEncodeError as error:
            message = "Expected UTF-8 selection and class names. Found an invalid Unicode name."
            raise ReaderFormatError(message) from error

        if not index.is_unique:
            duplicate = index[index.duplicated()][0]
            message = f"Expected unique selection names. Found duplicate selection name {duplicate!r}."
            raise ReaderFormatError(message)

        if any(plane is not None for plane in planes):
            columns["z_plane"] = pd.Series(planes, index=index, dtype=pd.ArrowDtype(pa.uint32()))
        polygons = geojson_polygons(geometries)
    return gpd.GeoDataFrame(columns, geometry=gpd.GeoSeries(polygons, index=index))


def _image_registration(transformation: BaseTransformation | None) -> Affine:
    """Normalize the export image's XY registration to a finite, invertible affine."""
    if transformation is None:
        message = (
            "image_to_global is required for Explorer GeoJSON. Use the global transform of the image chosen at export."
        )
        raise ValueError(message)
    if not isinstance(transformation, BaseTransformation):
        message = "image_to_global must be a SpatialData transformation."
        raise TypeError(message)

    matrix = np.asarray(transformation.to_affine_matrix(input_axes=_XY_AXES, output_axes=_XY_AXES), dtype=np.float64)
    if (
        matrix.shape != (3, 3)
        or not np.isfinite(matrix).all()
        or not np.array_equal(matrix[2], [0.0, 0.0, 1.0])
        or not invertible_xy(matrix)
    ):
        message = "image_to_global must be a finite, invertible XY affine transform."
        raise ValueError(message)
    return Affine(matrix, input_axes=_XY_AXES, output_axes=_XY_AXES)


def xenium_explorer_selection(
    path: str | Path,
    *,
    image_to_global: BaseTransformation | None = None,
    invalid_geometries: InvalidGeometryPolicy = "keep",
) -> gpd.GeoDataFrame:
    """Read Xenium Explorer CSV or GeoJSON selections as registered polygons.

    Parameters
    ----------
    path
        Coordinates CSV or ``.geojson`` file exported by Xenium Explorer.
    image_to_global
        Required for GeoJSON. The transformation from full-resolution XY
        pixels of the morphology or post-instrument image chosen at export to
        the Xenium ``global`` coordinate system in micrometres. Use the transform
        of the matching image already read by :func:`spatialdata_io.xenium`
        or :func:`spatialdata_io.xenium_aligned_image`. Omit for CSV.
    invalid_geometries
        ``"keep"`` returns hand-drawn polygons as exported even when they
        self-intersect; ``"drop"`` removes invalid selections; ``"raise"``
        rejects them. Validity means ``shapely.is_valid``.

    Returns
    -------
    geopandas.GeoDataFrame
        Eager polygons indexed by selection name in file order. CSV vertices
        are in micrometres with ``Identity()`` into ``global``. GeoJSON vertices
        stay in source image pixels with ``image_to_global`` into ``global``.
        GeoJSON colors are stored as hexadecimal RGB strings in ``color``.
        Classified GeoJSON annotations also have ``annotation_class`` and
        ``annotation_class_color``. A GeoJSON plane tag is kept in ``z_plane``
        as an integer annotation on the 2D geometry.
        CSVs with ``Class`` and ``Color`` add ``annotation_class`` and ``color``.

    Raises
    ------
    TypeError, ValueError
        If ``invalid_geometries`` or ``image_to_global`` is invalid.
    FileNotFoundError, IsADirectoryError
        If the file is missing or a directory.
    ReaderFormatError
        If the file is malformed, a CSV selection's rows are not contiguous or have fewer than three
        distinct vertices, invalid geometry is rejected, or no selection remains.

    Notes
    -----
    The result contains selection polygons. See the :doc:`Xenium alignment guide
    </readers/xenium_alignment>` for a query that finds cells fully inside a selection.

    References
    ----------
    - `10x Genomics, Selecting multiple regions of interest
      <https://www.10xgenomics.com/support/software/xenium-explorer/latest/tutorials/xe-selecting-multiple-regions-of-interest>`_

    Examples
    --------
    Read selections exported in Xenium morphology coordinates.

    >>> from spatialdata_io import xenium_explorer_selection
    >>> regions = xenium_explorer_selection("selections.csv")
    >>> regions.index[:3].tolist()
    ['Selection 1']
    """
    policy = validate_invalid_geometry_policy(invalid_geometries)
    geojson = Path(path).suffix.lower() == ".geojson"
    if not geojson and image_to_global is not None:
        message = "image_to_global is only supported for GeoJSON. Explorer CSV coordinates are already in micrometres."
        raise ValueError(message)

    with reading(_CONTEXT):
        file = require_file(path)
    transformation = _image_registration(image_to_global) if geojson else Identity()
    frame = _read_geojson(file) if geojson else _read_csv(file)

    if policy != "keep":
        invalid = invalid_geometry_mask(frame.geometry.to_numpy())
        if policy == "raise":
            with reading(_CONTEXT, file):
                raise_invalid_geometries(invalid, frame.index)
        elif invalid.any():
            kept = ~invalid
            if not kept.any():
                message = "Expected at least one valid selection. Found no valid selection."
                failure = ReaderFormatError(message)
                add_source_note(failure, _CONTEXT, file)
                raise failure
            frame = frame.iloc[kept]
    return ShapesModel.parse(frame, transformations={"global": transformation})
