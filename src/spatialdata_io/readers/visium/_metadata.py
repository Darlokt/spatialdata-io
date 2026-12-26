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
UTF-8. Only a declared ``spaceranger-<release>`` with a nonblank release
supplies a producer version. Retain the literal label alongside the chemistry in the table.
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
from pathlib import PureWindowsPath
from typing import TYPE_CHECKING

import h5py
import numpy as np

from spatialdata_io.readers._utils.counts.h5 import decode_matrix_version
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note
from spatialdata_io.readers._utils.metadata.hdf5 import decode_hdf5_text
from spatialdata_io.readers._utils.metadata.json import read_json_object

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

    @property
    def spaceranger_version(self) -> str | None:
        """Keep the entire release suffix, including any build or prerelease identifiers."""
        return _spaceranger_release(self.software_version)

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


def _spaceranger_release(software: str | None) -> str | None:
    """Only Space Ranger labels identify the producer release."""
    if software is None:
        return None

    producer, _, release = software.partition("-")
    return release if producer == "spaceranger" and release.strip() else None


def dataset_metadata(dataset_id: str | None, counts: CountMetadata | None) -> dict[str, JsonValue]:
    """Keep the resolved library name separate from the selected HDF5 declarations."""
    dataset: dict[str, JsonValue] = {}
    if dataset_id is not None:
        dataset["dataset_id"] = dataset_id
    if counts is None:
        return dataset

    if counts.library_id is not None and counts.library_id != dataset_id:
        dataset["library_id"] = counts.library_id

    source: dict[str, JsonValue] = {}
    if (release := counts.spaceranger_version) is not None:
        source["spaceranger_version"] = release
    if counts.matrix_format_version is not None:
        source["count_matrix"] = {"format_version": counts.matrix_format_version}
    if source:
        dataset["source"] = source
    return dataset


def _scale_document(path: ArtifactFile) -> dict[str, object]:
    """Read a bounded JSON object whose scalar entries can be stored without coercion."""
    values = read_json_object(path, max_bytes=MAX_SCALE_BYTES)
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
            message = (
                f"Expected flat scalar scale metadata with finite numbers, positive required scales and valid keys. "
                f"Found unsupported scale entry {key!r}."
            )
            raise ReaderFormatError(message)
    return values


def _positive_number(values: dict[str, object], key: str) -> float:
    """Return one required positive JSON number as float."""
    value = values.get(key)
    # Strict JSON numbers are finite and within the float range.
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        message = f"Expected a positive numeric {key!r}. Found {key!r}={value!r}."
        raise ReaderFormatError(message)
    return float(value)


def read_scale_factors(path: ArtifactFile) -> ScaleFactors:
    """Read the two preview scales and derive a representable full-resolution spot radius."""
    values = _scale_document(path)
    hires = _positive_number(values, HIRES_SCALE)
    lowres = _positive_number(values, LOWRES_SCALE)
    spot_diameter = _positive_number(values, SPOT_DIAMETER)

    for key, factor in ((HIRES_SCALE, hires), (LOWRES_SCALE, lowres)):
        if not isfinite(1 / factor):
            message = f"Expected finite inverse scale. Found {key}={factor}."
            raise ReaderFormatError(message)

    radius = spot_diameter / 2
    if radius == 0:
        message = f"Expected a positive representable radius. Found {SPOT_DIAMETER}={spot_diameter}."
        raise ReaderFormatError(message)
    return ScaleFactors(hires, lowres, radius, values)


def _text_attribute(attributes: h5py.AttributeManager, name: str) -> str | None:
    """Decode optional scalar text, accepting a single-library array only for ``library_ids``."""
    raw: object = attributes.get(name)
    if raw is None:
        return None

    if name == "library_ids" and isinstance(raw, np.ndarray):
        if raw.size != 1:
            message = (
                f"Expected exactly one library ID from single-library spaceranger count output. "
                f"Found {raw.size} library IDs."
            )
            raise ReaderFormatError(message)
        raw = raw.reshape(-1)[0]
    return decode_hdf5_text(raw, attribute=name)


def read_count_metadata(path: ArtifactFile) -> CountMetadata:
    """Copy the identity attributes of a 10x HDF5 count matrix and close it.

    The integer matrix schema version and Space Ranger release are
    independent. Only a software label starting with ``spaceranger-``
    supplies a release for diagnostics.
    """
    software = None
    try:
        with h5py.File(path, mode="r") as source:
            attributes = source.attrs
            chemistry = _text_attribute(attributes, "chemistry_description")
            software = _text_attribute(attributes, "software_version")

            # A URI can have a single slash after its scheme, as in file:/path.
            library = _text_attribute(attributes, "library_ids")
            if library is not None and (":/" in library or PureWindowsPath(library.lstrip()).root):
                library = None

            matrix_version: object = attributes.get("version")
            schema = None if matrix_version is None else decode_matrix_version(matrix_version)
            return CountMetadata(
                library_id=library,
                chemistry_description=chemistry,
                software_version=software,
                matrix_format_version=schema,
            )
    except Exception as error:
        add_source_note(error, SourceIdentity("visium", "count metadata", _spaceranger_release(software)), path)
        raise
