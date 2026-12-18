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
Space Ranger scales the bin size and full-resolution diameter by the
same binning factor. The reader therefore requires each selected grid
to match the nominal pixel size of the 2 µm calibration grid within the
same relative tolerance. For deposits, including explicit source points,
the finest selected grid supplies the reference. The reader also publishes
the preview scales for each deposited grid.
All declarations are read eagerly and their files closed before grid scans.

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
- `10x Genomics, Space Ranger bin scale-factor calculation
  <https://github.com/10XGenomics/spaceranger/blob/0bc95c49e1c4db6247a97ed57998f7fe3719e2fa/lib/rust/spatial/src/stages/bin_count_matrix.rs#L308-L319>`_
- `10x Genomics, Space Ranger feature-barcode matrices
  <https://www.10xgenomics.com/support/software/space-ranger/latest/analysis/outputs/space-ranger-feature-barcode-matrices>`_
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import h5py
import numpy as np

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.metadata.hdf5 import decode_hdf5_text
from spatialdata_io.readers._utils.metadata.json import parse_json_object, read_json_object
from spatialdata_io.readers.visium_hd._bins import bin_name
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
    """Grid shape in row, column order and forward maps retained after closing the feature slice."""

    shape: tuple[int, int]
    microscope: NDArray[np.float64] | None
    cytassist: NDArray[np.float64] | None


def _positive(values: dict[str, object], name: str) -> float:
    """Read a positive numeric calibration value from strict JSON metadata."""
    value = values.get(name)
    # Strict JSON numbers are finite; booleans are ints in Python but never a size.
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        message = f"Expected a positive number. Found {name}={value!r}."
        raise ReaderFormatError(message)
    return float(value)


def read_bin_scale_factors(
    path: ArtifactFile, size_um: int, *, reference_pixel_size: float | None = None
) -> ScaleFactors:
    """Read raster scales and validate the expected bin's nominal calibration."""
    values = read_json_object(path)
    factors = ScaleFactors(
        hires=_positive(values, "tissue_hires_scalef"),
        lowres=_positive(values, "tissue_lowres_scalef"),
        microns_per_pixel=_positive(values, "microns_per_pixel"),
    )
    if not all(math.isfinite(1 / factor) for factor in (factors.hires, factors.lowres)):
        message = "Expected finite inverse preview scales. Found unrepresentable preview scale."
        raise ReaderFormatError(message)

    diameter = _positive(values, "spot_diameter_fullres")
    bin_size = _positive(values, "bin_size_um")
    if bin_size != size_um:
        message = f"Expected bin_size_um={size_um}. Found bin_size_um={bin_size!r}."
        raise ReaderFormatError(message)
    if not math.isclose(size_um / diameter, factors.microns_per_pixel, rel_tol=1e-12):
        message = (
            "Expected bin_size_um / spot_diameter_fullres = microns_per_pixel. "
            "Found inconsistent bin pitch, diameter and microns_per_pixel."
        )
        raise ReaderFormatError(message)

    if reference_pixel_size is not None and not math.isclose(
        factors.microns_per_pixel, reference_pixel_size, rel_tol=1e-12
    ):
        message = (
            f"Expected the same microns_per_pixel={reference_pixel_size} across selected grids. "
            f"Found microns_per_pixel={factors.microns_per_pixel}."
        )
        raise ReaderFormatError(message)
    return factors


def read_identity(path: ArtifactFile, *, feature_slice: bool = False) -> Identity:
    """Read the selected HDF5 artifact's run identity and format declaration.

    Keep the original software label alongside the normalized release.
    Accept at most one library ID. The optional schema version is text
    for feature slices and a positive integer for count matrices.
    Return these values independently of the open file.
    """
    artifact = "feature slice identity" if feature_slice else "count identity"
    context = SourceIdentity("visium_hd", artifact)
    try:
        with h5py.File(path, "r") as source:
            software: tuple[str, ...] = ()
            version: str | None = None
            if "software_version" in source.attrs:
                with reading(context, path):
                    text = decode_hdf5_text(
                        source.attrs["software_version"],
                        attribute="software_version",
                    )
                version = text.removeprefix("spaceranger-") or text
                software = (text,)
                context = SourceIdentity("visium_hd", artifact, version)

            raw: object = source.attrs.get("library_ids")
            if isinstance(raw, np.ndarray) and raw.ndim:
                if raw.size != 1:
                    message = f"Expected exactly one library ID. Found {raw.size} library IDs."
                    failure = ReaderFormatError(message)
                    add_source_note(failure, context, path)
                    raise failure
                raw = raw.reshape(-1)[0]
            with reading(context, path):
                library_id = None if raw is None else decode_hdf5_text(raw, attribute="library_ids")

            declared: object = source.attrs.get("version")
            if declared is None:
                return Identity(version, library_id, software)

            if feature_slice:
                with reading(context, path):
                    return Identity(
                        version,
                        library_id,
                        software,
                        feature_slice_format_version=decode_hdf5_text(
                            declared,
                            attribute="version",
                        ),
                    )

            if isinstance(declared, bool) or not isinstance(declared, int | np.integer) or declared <= 0:
                message = f"Expected a positive integer matrix format version. Found version={declared!r}."
                failure = ReaderFormatError(message)
                add_source_note(failure, context, path)
                raise failure
            return Identity(version, library_id, software, (int(declared),))
    except OSError as error:
        add_source_note(error, context, path)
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
        message = "Expected at least one selected identity-bearing artifact. Found no selected identity source."
        failure = ReaderFormatError(message)
        add_source_note(failure, SourceIdentity("visium_hd", "count identity"))
        raise failure

    version: str | None = None
    library_id: str | None = None
    software_versions: set[str] = set()
    matrix_versions: set[int] = set()
    feature_version: str | None = None
    for path in paths:
        is_feature_slice = path == feature_slice
        candidate = read_identity(path, feature_slice=is_feature_slice)
        artifact = "feature slice identity" if is_feature_slice else "count identity"
        context = SourceIdentity("visium_hd", artifact, candidate.spaceranger_version or version)

        if candidate.spaceranger_version is not None:
            if version is not None and candidate.spaceranger_version != version:
                message = (
                    f"Expected software_version={version!r} shared by all consumed sources. "
                    f"Found software_version={candidate.spaceranger_version!r}."
                )
                failure = ReaderFormatError(message)
                add_source_note(failure, context, path)
                raise failure
            version = candidate.spaceranger_version
            software_versions.update(candidate.source_software_versions)

        if candidate.library_id is not None:
            if library_id is not None and candidate.library_id != library_id:
                message = (
                    f"Expected library_id={library_id!r} shared by all known library IDs. "
                    f"Found library_id={candidate.library_id!r}."
                )
                failure = ReaderFormatError(message)
                add_source_note(failure, context, path)
                raise failure
            library_id = candidate.library_id

        matrix_versions.update(candidate.count_matrix_format_versions)
        if is_feature_slice:
            feature_version = candidate.feature_slice_format_version

    return Identity(
        version, library_id, tuple(sorted(software_versions)), tuple(sorted(matrix_versions)), feature_version
    )


def _matrix(value: object, *, name: str) -> NDArray[np.float64] | None:
    """Return a read-only 3-by-3 registration matrix or preserve a null declaration."""
    if value is None:
        return None

    numeric = np.asarray(value, dtype=object)
    if numeric.shape not in {(9,), (3, 3)} or any(
        isinstance(element, bool) or not isinstance(element, int | float) for element in numeric.flat
    ):
        message = f"Expected a numeric 3 by 3 matrix or null. Found malformed {name}."
        raise ReaderFormatError(message)

    # Strict JSON numbers are finite, so only singularity needs checking.
    matrix = numeric.astype(np.float64).reshape(3, 3)
    if np.linalg.slogdet(matrix)[0] == 0:
        message = f"Expected an invertible matrix. Found singular {name}."
        raise ReaderFormatError(message)

    matrix.flags.writeable = False
    return matrix


def _dimension(values: dict[str, object], name: str) -> int:
    """Read one strictly positive integer grid dimension."""
    value = values.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        message = f"Expected a positive integer grid dimension. Found {name}={value!r}."
        raise ReaderFormatError(message)

    return value


def _matrix_pair(values: dict[str, object], frame: str) -> NDArray[np.float64] | None:
    """Validate both directions of a registration and retain the spot-to-image matrix."""
    forward = f"spot_colrow_to_{frame}_colrow"
    inverse = f"{frame}_colrow_to_spot_colrow"
    if forward not in values or inverse not in values:
        message = f"Expected both forward and inverse keys. Found incomplete {frame} matrix pair."
        raise ReaderFormatError(message)

    first = _matrix(values[forward], name=forward)
    second = _matrix(values[inverse], name=inverse)

    if (first is None) != (second is None):
        message = f"Expected two matrices or two null values. Found partly null {frame} matrix pair."
        raise ReaderFormatError(message)

    if first is not None and second is not None:
        # Homographies describe the same map up to a nonzero scalar factor.
        # Normalize the projective representatives before multiplying to
        # avoid overflow when both producers use large homogeneous scales.
        product = (first / np.abs(first).max()) @ (second / np.abs(second).max())
        if product[2, 2] == 0 or not np.allclose(product / product[2, 2], np.eye(3), rtol=1e-6, atol=1e-6):
            message = f"Expected mutual inverses. Found inconsistent {frame} matrix pair."
            raise ReaderFormatError(message)

    return first


def read_source_metadata(path: ArtifactFile) -> SourceMetadata:
    """Validate feature metadata, retaining dimensions and the forward registration maps.

    Require the manufactured 2 µm pitch. For each camera, check that
    both transform keys are present and hold two nulls or mutual inverses.
    Keep the grid-to-pixel maps for image placement.
    """
    with h5py.File(path, "r") as source:
        text = decode_hdf5_text(source.attrs.get("metadata_json"), attribute="metadata_json")
    values = parse_json_object(text)

    matrices = values.get("transform_matrices")
    if not isinstance(matrices, dict):
        message = "Expected nullable forward/inverse matrix pairs. Found missing transform_matrices object."
        raise ReaderFormatError(message)

    microscope = _matrix_pair(matrices, "microscope")
    cytassist = _matrix_pair(matrices, "cytassist")

    pitch = _positive(values, "spot_pitch")
    if pitch != SPOT_PITCH_UM:
        message = f"Expected the supported 2 micrometre HD grid pitch. Found spot_pitch={pitch!r}."
        raise ReaderFormatError(message)

    rows = _dimension(values, "nrows")
    cols = _dimension(values, "ncols")
    return SourceMetadata((rows, cols), microscope, cytassist)


def deposited_metadata(layout: DepositedBins) -> dict[str, JsonValue]:
    """Publish preview scales for grids that share the finest grid's nominal pixel size."""
    version = layout.identity.spaceranger_version
    bins: dict[str, JsonValue] = {}
    pixel_size = None
    for source in layout.bins:
        with reading(SourceIdentity("visium_hd", "scale factors", version), source.scale_factors):
            scales = read_bin_scale_factors(source.scale_factors, source.size_um, reference_pixel_size=pixel_size)
        if pixel_size is None:
            pixel_size = scales.microns_per_pixel
        bins[bin_name(source.size_um)] = {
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
