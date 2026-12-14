"""Read Space Ranger HD identity, calibration and feature-slice metadata.

Count matrices and the feature slice can identify the run through HDF5
root attributes::

    software_version = "spaceranger-4.0.1"  # optional; "4.0.1" also accepted
    library_ids = [b"<library ID>"]  # optional; exactly one when present

Text may be stored as fixed- or variable-length strings and must be nonempty
UTF-8. Keep the literal producer label and a normalized form with the
``spaceranger-`` prefix removed when present. The
layout is recognized from the artifacts and their fields, including the
feature-slice filename, segmentation directory and centroid properties.

Consumed sources must come from one run. Known producer labels and known
library IDs must agree across selected artifacts. The optional root
``version`` attribute declares the individual HDF5 schema. Count matrix
versions are positive integers and feature-slice versions are text. These
declarations are scoped by artifact type.

Each bin directory has ``spatial/scalefactors_json.json``; at 8 µm in the
public 4.0.1 tiny mouse brain example::

    {
        "spot_diameter_fullres": 7.975055448344061,  # bin side in full-resolution pixels
        "bin_size_um": 8.0,
        "microns_per_pixel": 1.003127821720803,  # full-resolution pixel size
        "tissue_lowres_scalef": 0.1,  # full-resolution px -> lowres px
        "fiducial_diameter_fullres": 328.9710372441925,
        "tissue_hires_scalef": 1.0,  # full-resolution px -> hires px
        "regist_target_img_scalef": 1.0,
    }

Five fields must be finite and positive. The two preview factors
``tissue_hires_scalef`` and ``tissue_lowres_scalef`` must have finite
inverses. The declared ``bin_size_um`` must match its directory, and
``bin_size_um / spot_diameter_fullres`` must agree with ``microns_per_pixel``
to relative tolerance 1e-12. Preserve that nominal microscope pitch in
metadata. The manufactured 2 µm grid calibrates the slide frame.

``feature_slice.h5`` (``hd_feature_slice.h5`` in 3.0) holds a JSON
``metadata_json`` attribute, of which the reader consumes::

    {
        "nrows": 3350,
        "ncols": 3350,  # 2 µm grid dimensions
        "spot_pitch": 2.0,  # µm, must be 2
        "transform_matrices": {  # 3 x 3 row-major, each pair nullable
            "spot_colrow_to_microscope_colrow": [...],
            "microscope_colrow_to_spot_colrow": [...],
            "spot_colrow_to_cytassist_colrow": [...],
            "cytassist_colrow_to_spot_colrow": [...],
        },
    }

Each matrix pair is two finite invertible mutual inverses or two nulls. The
forward microscope matrix is checked against the native positions and the
forward CytAssist matrix places that image. Other keys
(``sample_id``, ``hd_layout_json``, ...) are ignored.

References
----------
- `10x Genomics, Space Ranger spatial outputs
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/spatial-outputs>`_
- `10x Genomics, Space Ranger feature-barcode matrices
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/space-ranger-feature-barcode-matrices>`_
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import h5py
import numpy as np

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError, add_reader_context
from spatialdata_io.readers._utils.metadata.hdf5 import decode_hdf5_text
from spatialdata_io.readers._utils.metadata.json import parse_json_object, read_json_object
from spatialdata_io.readers.visium_hd._transforms import SPOT_PITCH_UM

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.visium_hd._layout import DepositedBins


@dataclass(frozen=True, slots=True)
class Identity:
    """Optional run identity and separately scoped HDF5 schema declarations."""

    spaceranger_version: str | None
    library_id: str | None
    source_software_versions: tuple[str, ...] = ()
    count_matrix_format_versions: tuple[int, ...] = ()
    feature_slice_format_version: str | None = None


@dataclass(frozen=True, slots=True)
class ScaleFactors:
    """Validated raster and bin calibration."""

    hires: float
    lowres: float
    microns_per_pixel: float


@dataclass(frozen=True, slots=True)
class SourceMetadata:
    """Grid dimensions and forward maps retained after closing the feature slice."""

    nrows: int
    ncols: int
    microscope: NDArray[np.float64] | None
    cytassist: NDArray[np.float64] | None


def _positive(values: dict[str, object], name: str, *, path: ArtifactFile, context: ReaderErrorContext) -> float:
    """Read a positive numeric calibration value from strict JSON metadata."""
    value = values.get(name)
    # Strict JSON numbers are finite; booleans are ints in Python but never a size.
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        raise ReaderFormatError(context=context, path=path, found=f"{name}={value!r}", expected="a positive number")
    return float(value)


def read_bin_scale_factors(path: ArtifactFile, size_um: int, *, version: str | None) -> ScaleFactors:
    """Read raster scales and validate the expected bin's nominal calibration."""
    context = ReaderErrorContext("visium_hd", "scale factors", version)
    values = read_json_object(path, context=context)
    factors = ScaleFactors(
        hires=_positive(values, "tissue_hires_scalef", path=path, context=context),
        lowres=_positive(values, "tissue_lowres_scalef", path=path, context=context),
        microns_per_pixel=_positive(values, "microns_per_pixel", path=path, context=context),
    )
    if not all(math.isfinite(1 / factor) for factor in (factors.hires, factors.lowres)):
        raise ReaderFormatError(
            context=context, path=path, found="unrepresentable preview scale", expected="finite inverse preview scales"
        )

    diameter = _positive(values, "spot_diameter_fullres", path=path, context=context)
    bin_size = _positive(values, "bin_size_um", path=path, context=context)
    if bin_size != size_um:
        raise ReaderFormatError(
            context=context, path=path, found=f"bin_size_um={bin_size!r}", expected=f"bin_size_um={size_um}"
        )
    if not math.isclose(size_um / diameter, factors.microns_per_pixel, rel_tol=1e-12):
        raise ReaderFormatError(
            context=context,
            path=path,
            found="inconsistent bin pitch, diameter and microns_per_pixel",
            expected="bin_size_um / spot_diameter_fullres = microns_per_pixel",
        )

    return factors


def read_identity(path: ArtifactFile, *, feature_slice: bool = False) -> Identity:
    """Read the selected HDF5 artifact's run identity and format declaration.

    Keep the original software label alongside the normalized release.
    Accept at most one library ID. The optional schema version is text
    for feature slices and a positive integer for count matrices.
    Return these values independently of the open file.
    """
    artifact = "feature slice identity" if feature_slice else "count identity"
    context = ReaderErrorContext("visium_hd", artifact)
    try:
        with h5py.File(path, "r") as source:
            software: tuple[str, ...] = ()
            version: str | None = None
            if "software_version" in source.attrs:
                text = decode_hdf5_text(
                    source.attrs["software_version"], attribute="software_version", context=context, path=path
                )
                version = text.removeprefix("spaceranger-") or text
                software = (text,)
                context = ReaderErrorContext("visium_hd", artifact, version)

            raw: object = source.attrs.get("library_ids")
            if isinstance(raw, np.ndarray) and raw.ndim:
                if raw.size != 1:
                    raise ReaderFormatError(
                        context=context, path=path, found=f"{raw.size} library IDs", expected="exactly one library ID"
                    )
                raw = raw.reshape(-1)[0]
            library_id = (
                None if raw is None else decode_hdf5_text(raw, attribute="library_ids", context=context, path=path)
            )

            declared: object = source.attrs.get("version")
            if declared is None:
                return Identity(version, library_id, software)

            if feature_slice:
                return Identity(
                    version,
                    library_id,
                    software,
                    feature_slice_format_version=decode_hdf5_text(
                        declared, attribute="version", context=context, path=path
                    ),
                )

            if isinstance(declared, bool) or not isinstance(declared, int | np.integer) or declared <= 0:
                raise ReaderFormatError(
                    context=context,
                    path=path,
                    found=f"version={declared!r}",
                    expected="a positive integer matrix format version",
                )
            return Identity(version, library_id, software, (int(declared),))
    except OSError as error:
        add_reader_context(error, context=context, path=path)
        raise


def reconcile_identities(counts: Sequence[ArtifactFile], *, feature_slice: ArtifactFile | None = None) -> Identity:
    """Reconcile declared run identities across the selected HDF5 artifacts.

    Read a shared matrix once, even when it supplies both bins and
    nucleus counts. Known library IDs and normalized producer versions
    must agree. Keep the two artifact types' schema versions separate.
    """
    paths = dict.fromkeys(counts)
    if feature_slice is not None:
        paths[feature_slice] = None
    if not paths:
        raise ReaderFormatError(
            context=ReaderErrorContext("visium_hd", "count identity"),
            found="no selected identity source",
            expected="at least one selected identity-bearing artifact",
        )

    version: str | None = None
    library_id: str | None = None
    software_versions: set[str] = set()
    matrix_versions: set[int] = set()
    feature_version: str | None = None
    for path in paths:
        is_feature_slice = path == feature_slice
        candidate = read_identity(path, feature_slice=is_feature_slice)
        artifact = "feature slice identity" if is_feature_slice else "count identity"
        context = ReaderErrorContext("visium_hd", artifact, candidate.spaceranger_version or version)

        if candidate.spaceranger_version is not None:
            if version is not None and candidate.spaceranger_version != version:
                raise ReaderFormatError(
                    context=context,
                    path=path,
                    found=f"software_version={candidate.spaceranger_version!r}",
                    expected=f"software_version={version!r} shared by all consumed sources",
                )
            version = candidate.spaceranger_version
            software_versions.update(candidate.source_software_versions)

        if candidate.library_id is not None:
            if library_id is not None and candidate.library_id != library_id:
                raise ReaderFormatError(
                    context=context,
                    path=path,
                    found=f"library_id={candidate.library_id!r}",
                    expected=f"library_id={library_id!r} shared by all known library IDs",
                )
            library_id = candidate.library_id

        matrix_versions.update(candidate.count_matrix_format_versions)
        if is_feature_slice:
            feature_version = candidate.feature_slice_format_version

    return Identity(
        version, library_id, tuple(sorted(software_versions)), tuple(sorted(matrix_versions)), feature_version
    )


def _matrix(value: object, *, path: ArtifactFile, name: str, context: ReaderErrorContext) -> NDArray[np.float64] | None:
    """Return a read-only 3-by-3 registration matrix or preserve a null declaration."""
    if value is None:
        return None

    numeric = np.asarray(value, dtype=object)
    if numeric.shape not in {(9,), (3, 3)} or any(
        isinstance(element, bool) or not isinstance(element, int | float) for element in numeric.flat
    ):
        raise ReaderFormatError(
            context=context, path=path, found=f"malformed {name}", expected="a numeric 3 by 3 matrix or null"
        )

    # Strict JSON numbers are finite, so only singularity needs checking.
    matrix = numeric.astype(np.float64).reshape(3, 3)
    if np.linalg.slogdet(matrix)[0] == 0:
        raise ReaderFormatError(context=context, path=path, found=f"singular {name}", expected="an invertible matrix")

    matrix.flags.writeable = False
    return matrix


def _dimension(values: dict[str, object], name: str, *, path: ArtifactFile, context: ReaderErrorContext) -> int:
    """Read one strictly positive integer grid dimension."""
    value = values.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ReaderFormatError(
            context=context, path=path, found=f"{name}={value!r}", expected="a positive integer grid dimension"
        )

    return value


def _matrix_pair(
    values: dict[str, object], frame: str, *, path: ArtifactFile, context: ReaderErrorContext
) -> NDArray[np.float64] | None:
    """Validate both directions of a registration and retain the spot-to-image matrix."""
    forward = f"spot_colrow_to_{frame}_colrow"
    inverse = f"{frame}_colrow_to_spot_colrow"
    if forward not in values or inverse not in values:
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"incomplete {frame} matrix pair",
            expected="both forward and inverse keys",
        )

    first = _matrix(values[forward], path=path, name=forward, context=context)
    second = _matrix(values[inverse], path=path, name=inverse, context=context)

    if (first is None) != (second is None):
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"partly null {frame} matrix pair",
            expected="two matrices or two null values",
        )

    if first is not None and second is not None:
        # Homographies describe the same map up to a nonzero scalar factor.
        # Normalize the projective representatives before multiplying to
        # avoid overflow when both producers use large homogeneous scales.
        product = (first / np.abs(first).max()) @ (second / np.abs(second).max())
        if product[2, 2] == 0 or not np.allclose(product / product[2, 2], np.eye(3), rtol=1e-6, atol=1e-6):
            raise ReaderFormatError(
                context=context, path=path, found=f"inconsistent {frame} matrix pair", expected="mutual inverses"
            )

    return first


def read_source_metadata(path: ArtifactFile, *, version: str | None) -> SourceMetadata:
    """Validate feature metadata, retaining dimensions and the forward registration maps.

    Require the manufactured 2 µm pitch. For each camera, check that
    both transform keys are present and hold two nulls or mutual inverses.
    Keep the grid-to-pixel maps for image placement.
    """
    context = ReaderErrorContext("visium_hd", "feature slice metadata", version)
    try:
        with h5py.File(path, "r") as source:
            text = decode_hdf5_text(
                source.attrs.get("metadata_json"), attribute="metadata_json", context=context, path=path
            )
    except OSError as error:
        add_reader_context(error, context=context, path=path)
        raise

    values = parse_json_object(text, context=context, path=path)

    matrices = values.get("transform_matrices")
    if not isinstance(matrices, dict):
        raise ReaderFormatError(
            context=context,
            path=path,
            found="missing transform_matrices object",
            expected="nullable forward/inverse matrix pairs",
        )

    microscope = _matrix_pair(matrices, "microscope", path=path, context=context)
    cytassist = _matrix_pair(matrices, "cytassist", path=path, context=context)

    pitch = _positive(values, "spot_pitch", path=path, context=context)
    if pitch != SPOT_PITCH_UM:
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"spot_pitch={pitch!r}",
            expected="the supported 2 micrometre HD grid pitch",
        )

    return SourceMetadata(
        _dimension(values, "nrows", path=path, context=context),
        _dimension(values, "ncols", path=path, context=context),
        microscope,
        cytassist,
    )


def deposited_metadata(layout: DepositedBins) -> dict[str, JsonValue]:
    """Require one pixel scale across grids before combining their stored positions."""
    version = layout.identity.spaceranger_version
    bins: dict[str, JsonValue] = {}
    pixel_size = None

    for source in layout.bins:
        scales = read_bin_scale_factors(source.scale_factors, source.size_um, version=version)
        if pixel_size is None:
            pixel_size = scales.microns_per_pixel
        elif not math.isclose(scales.microns_per_pixel, pixel_size, rel_tol=1e-12):
            raise ReaderFormatError(
                context=ReaderErrorContext("visium_hd", "scale factors", version),
                path=source.scale_factors,
                found=f"microns_per_pixel={scales.microns_per_pixel}",
                expected=f"the same microns_per_pixel={pixel_size} across selected grids",
            )

        bins[f"square_{source.size_um:03d}um"] = {
            "bin_size_um": source.size_um,
            "tissue_hires_scalef": scales.hires,
            "tissue_lowres_scalef": scales.lowres,
        }

    return {
        "bin_counts": layout.bins[0].matrix.role,
        "microns_per_pixel": pixel_size,
        "bins": bins,
    }


def dataset_metadata(identity: Identity) -> dict[str, JsonValue]:
    """Publish reconciled producer information for the selected artifacts."""
    source_attrs: dict[str, JsonValue] = {"library_id": identity.library_id}

    if (version := identity.spaceranger_version) is not None:
        source_attrs["spaceranger_version"] = version
        source_attrs["source_software_versions"] = list(identity.source_software_versions)
    if identity.count_matrix_format_versions:
        source_attrs["count_matrix_format_versions"] = list(identity.count_matrix_format_versions)
    if identity.feature_slice_format_version is not None:
        source_attrs["feature_slice_format_version"] = identity.feature_slice_format_version
    return source_attrs
