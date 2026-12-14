"""Read the Space Ranger scale factors and the identity attributes of a 10x HDF5 count matrix.

``spatial/scalefactors_json.json`` relates the full-resolution tissue image to
its two downsampled PNGs and gives display diameters in full-resolution
pixels, for example::

    {
        "tissue_hires_scalef": 0.17011142,  # full-resolution px -> hires px
        "tissue_lowres_scalef": 0.051033426,  # full-resolution px -> lowres px
        "spot_diameter_fullres": 89.43834961,  # display diameter of a spot
        "fiducial_diameter_fullres": 144.48502629,
    }

The two preview scales and spot diameter must be positive. The inverse preview scales
and the derived display radius must be representable. Neither the radius nor
the nominal spot diameter establishes a physical calibration. The complete
flat scalar mapping goes into the spatial library entry. A 64 KiB read limit
leaves room for vendor extensions to the four-field document while bounding
allocation. Nested structures cannot be round-tripped reliably through Zarr.

A 10x HDF5 count matrix carries the run's identity as root attributes::

    library_ids = [b"V1_Adult_Mouse_Brain"]  # exactly one; optional
    chemistry_description = b"Spatial 3' v1"  # optional
    software_version = b"spaceranger-2.1.0"  # optional
    version = 2  # optional; matrix format version

Text may be stored as fixed- or variable-length strings and must be nonempty
UTF-8. Only a declared ``spaceranger-<release>`` supplies a producer
version. Retain the literal label alongside the chemistry in the table.
The matrix schema version is independent of the producer release.

References
----------
- `10x Genomics, Space Ranger spatial outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
- `10x Genomics, Space Ranger feature-barcode matrices
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/space-ranger-feature-barcode-matrices>`_
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import h5py
import numpy as np

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError, add_reader_context
from spatialdata_io.readers._utils.metadata.hdf5 import decode_hdf5_text
from spatialdata_io.readers._utils.metadata.json import parse_json_object

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

MAX_SCALE_BYTES = 64 * 1024
HIRES_SCALE = "tissue_hires_scalef"
LOWRES_SCALE = "tissue_lowres_scalef"
SPOT_DIAMETER = "spot_diameter_fullres"


@dataclass(frozen=True, slots=True)
class ScaleFactors:
    """Validated scale factors plus the complete owned vendor mapping."""

    hires: float
    lowres: float
    radius: float
    values: dict[str, object]


@dataclass(frozen=True, slots=True)
class CountMetadata:
    """Library and version declarations retained after closing the HDF5 file."""

    library_id: str | None
    chemistry_description: str | None
    software_version: str | None
    matrix_format_version: int | None = None
    spaceranger_version: str | None = None

    def table_metadata(self) -> dict[str, str]:
        """Retain the literal 10x annotations in the spatial library entry."""
        return {
            key: value
            for key, value in (
                ("chemistry_description", self.chemistry_description),
                ("software_version", self.software_version),
            )
            if value is not None
        }


def dataset_metadata(dataset_id: str | None, counts: CountMetadata | None) -> dict[str, JsonValue]:
    """Publish only declared or resolved identity fields."""
    values: dict[str, JsonValue] = {}
    if dataset_id is not None:
        values["dataset_id"] = dataset_id
    if counts is not None:
        if counts.spaceranger_version is not None:
            values["spaceranger_version"] = counts.spaceranger_version
        if counts.matrix_format_version is not None:
            values["count_matrix_format_version"] = counts.matrix_format_version
    return values


def _scale_document(path: ArtifactFile, context: ReaderErrorContext) -> dict[str, object]:
    """Read a bounded JSON object whose scalar entries can be stored without coercion."""
    try:
        with path.open("rb") as stream:
            data = stream.read(MAX_SCALE_BYTES + 1)
    except OSError as error:
        add_reader_context(error, context=context, path=path)
        raise
    if len(data) > MAX_SCALE_BYTES:
        raise ReaderFormatError(
            context=context, path=path, found="oversized scale document", expected=f"at most {MAX_SCALE_BYTES} bytes"
        )
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ReaderFormatError(context=context, path=path, found="invalid encoding", expected="UTF-8 JSON") from error

    values = parse_json_object(text, context=context, path=path)
    for key, value in values.items():
        if (
            not key
            or "/" in key
            or "\x00" in key
            or key in {".", ".."}
            or not isinstance(value, str | int | float)
            or (isinstance(value, str) and "\x00" in value)
            or (isinstance(value, int) and not -(2**63) <= value < 2**63)
        ):
            raise ReaderFormatError(
                context=context,
                path=path,
                found=f"unsupported scale entry {key!r}",
                expected="flat scalar scale metadata with finite numbers, positive required scales and valid keys",
            )
    return values


def _positive_number(values: dict[str, object], key: str, *, path: ArtifactFile, context: ReaderErrorContext) -> float:
    """Return one required positive JSON number as float."""
    value = values.get(key)
    # Strict JSON numbers are finite and within the float range.
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        raise ReaderFormatError(
            context=context, found=f"{key!r}={value!r}", expected=f"a positive numeric {key!r}", path=path
        )
    return float(value)


def read_scale_factors(path: ArtifactFile, *, version: str | None) -> ScaleFactors:
    """Read the two preview scales and derive a representable full-resolution spot radius."""
    context = ReaderErrorContext("visium", "scale factors", version)
    values = _scale_document(path, context)
    hires = _positive_number(values, HIRES_SCALE, path=path, context=context)
    lowres = _positive_number(values, LOWRES_SCALE, path=path, context=context)
    spot_diameter = _positive_number(values, SPOT_DIAMETER, path=path, context=context)

    for key, factor in ((HIRES_SCALE, hires), (LOWRES_SCALE, lowres)):
        if not isfinite(1 / factor):
            raise ReaderFormatError(
                context=context, path=path, found=f"{key}={factor}", expected="finite inverse scale"
            )

    radius = spot_diameter / 2
    if radius == 0:
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"{SPOT_DIAMETER}={spot_diameter}",
            expected="a positive representable radius",
        )
    return ScaleFactors(hires, lowres, radius, values)


def _library_id(attributes: h5py.AttributeManager, *, path: ArtifactFile, context: ReaderErrorContext) -> str | None:
    """Return the single library ID of single-library ``spaceranger count`` output."""
    if "library_ids" not in attributes:
        return None

    raw: object = attributes["library_ids"]
    if isinstance(raw, np.ndarray):
        if raw.size != 1:
            raise ReaderFormatError(
                context=context,
                found=f"{raw.size} library IDs",
                expected="exactly one library ID from single-library spaceranger count output",
                path=path,
            )
        raw = raw.reshape(-1)[0]
    return decode_hdf5_text(raw, attribute="library_ids", context=context, path=path)


def read_count_metadata(path: ArtifactFile) -> CountMetadata:
    """Copy the identity attributes of a 10x HDF5 count matrix and close it.

    The integer matrix schema version and Space Ranger release are
    independent. Only a software label starting with ``spaceranger-``
    supplies a release for diagnostics.
    """
    context = ReaderErrorContext("visium", "count metadata")
    try:
        with h5py.File(path, mode="r") as source:
            attributes = source.attrs
            chemistry, software = (
                None
                if name not in attributes
                else decode_hdf5_text(attributes[name], attribute=name, context=context, path=path)
                for name in ("chemistry_description", "software_version")
            )

            matrix_version: object = attributes.get("version")
            if matrix_version is not None and (
                isinstance(matrix_version, bool)
                or not isinstance(matrix_version, int | np.integer)
                or matrix_version <= 0
            ):
                raise ReaderFormatError(
                    context=context,
                    path=path,
                    found=f"version={matrix_version!r}",
                    expected="a positive integer matrix format version",
                )

            release = (
                software.removeprefix("spaceranger-") if software and software.startswith("spaceranger-") else None
            )
            return CountMetadata(
                _library_id(attributes, path=path, context=context),
                chemistry,
                software,
                None if matrix_version is None else int(matrix_version),
                release if release and release.strip() else None,
            )
    except OSError as error:
        add_reader_context(error, context=context, path=path)
        raise
