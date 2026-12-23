"""Resolve the CODEX table pixel size and validate the explicit image registration.

A cell table records positions in native region pixels. The caller selects
its calibration to locate those positions in micrometres.

- ``pixel_size_um`` gives micrometres per native acquisition/table pixel.
- ``experiment_file`` selects an Akoya ``experiment.json`` declaring
  ``xyResolution`` in nm/pixel. The HuBMAP acquisition schemas share
  ``zPitch``, ``tileWidth`` and ``tileHeight`` with ``xyResolution``. These
  fields identify the native layout. An optional experiment version is
  retained as provenance.

If both calibrations are given they must agree exactly. The caller's
``image_to_table`` affine relates the stitched image grid to table pixels.

The table scale applies after registration. Without registration, images
retain their own spatial calibration even when cell positions are calibrated.

References
----------
- `HuBMAP, CODEX acquisition units
  <https://github.com/hubmapconsortium/codex-pipeline/blob/23ee6afac99c5b22caf17da03b0018da67f5ed34/README.md#L61-L71>`_
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from spatialdata.transformations import Affine, Identity, Scale

from spatialdata_io.readers._akoya._transforms import Placement, has_finite_inverse, validate_xy_affine
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.metadata.json import read_json_object

if TYPE_CHECKING:
    from spatialdata_io.readers._akoya._images import QpiScan
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.codex._images import TiffImage

_CALLER_SOURCE = "Caller-declared micrometres per native acquisition/table pixel."
_EXPERIMENT_SOURCE = "Caller-associated Akoya experiment xyResolution in nm/pixel, divided by 1000."
_XY_AXES = ("x", "y")


@dataclass(frozen=True, slots=True)
class Calibration:
    """Positive finite micrometres per table pixel and where the value came from.

    Attributes
    ----------
    pixel_size_um
        Micrometres per native table pixel.
    source
        Human-readable origin, recorded in the positions metadata.
    experiment_version
        Literal ``version`` from the experiment file when supplied.
    """

    pixel_size_um: float
    source: str
    experiment_version: str | None


def validate_calibration(pixel_size_um: float | None, image_to_table: Affine | None) -> None:
    """Validate the public scale and affine before any I/O."""
    if pixel_size_um is not None:
        if isinstance(pixel_size_um, bool) or not isinstance(pixel_size_um, (int, float)):
            msg = "pixel_size_um must be a positive finite number or None."
            raise TypeError(msg)
        try:
            valid = pixel_size_um > 0 and math.isfinite(pixel_size_um)
        except OverflowError:
            # Python integers are unbounded, but the transformation uses float64.
            valid = False
        if not valid:
            msg = "pixel_size_um must be a positive finite number representable as float64 or None."
            raise ValueError(msg)
    if image_to_table is not None:
        validate_xy_affine(image_to_table, option="image_to_table")


def read_experiment(path: ArtifactFile) -> Calibration:
    """Read native pixel spacing and the optional experiment version.

    Require the acquisition fields that identify an Akoya experiment and
    convert its positive finite XY resolution from nanometres to micrometres.
    """
    context = SourceIdentity("codex", "experiment calibration")
    with reading(context, path):
        metadata = read_json_object(path)

    experiment_version = metadata.get("version")
    if experiment_version is not None and (
        not isinstance(experiment_version, str)
        or not experiment_version.strip()
        or not re.fullmatch(r"[\w.+ ()-]+", experiment_version)
    ):
        message = f"Expected a nonblank experiment version string. Found {experiment_version!r}."
        failure = ReaderFormatError(message)
        add_source_note(failure, context, path)
        raise failure
    context = SourceIdentity("codex", "experiment calibration", version=experiment_version)

    # Both HuBMAP Akoya acquisition schemas require these fields with the same types.
    # They identify the layout carrying the nanometre convention, independent of the experiment version.
    pitch = metadata.get("zPitch")
    width = metadata.get("tileWidth")
    height = metadata.get("tileHeight")
    if (
        isinstance(pitch, bool)
        or not isinstance(pitch, (int, float))
        or any(type(size) is not int or size <= 0 for size in (width, height))
    ):
        message = (
            f"Expected Akoya acquisition metadata with numeric zPitch and positive integer tileWidth and tileHeight. "
            f"Found zPitch={pitch!r}, tileWidth={width!r}, tileHeight={height!r}."
        )
        failure = ReaderFormatError(message)
        add_source_note(failure, context, path)
        raise failure

    # Strict JSON numbers are finite; booleans are ints in Python but never a size.
    value = metadata.get("xyResolution")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        message = f"Expected positive xyResolution in nm/pixel. Found {value!r}."
        failure = ReaderFormatError(message)
        add_source_note(failure, context, path)
        raise failure
    size_um = value / 1000
    if size_um == 0:
        message = f"Expected representable positive micrometre scale. Found {value!r}."
        failure = ReaderFormatError(message)
        add_source_note(failure, context, path)
        raise failure
    return Calibration(size_um, _EXPERIMENT_SOURCE, experiment_version)


def resolve_calibration(pixel_size_um: float | None, experiment: ArtifactFile | None) -> Calibration | None:
    """Return the table calibration, requiring an exact match when both sources are given."""
    if experiment is None:
        return None if pixel_size_um is None else Calibration(pixel_size_um, _CALLER_SOURCE, None)

    declared = read_experiment(experiment)
    if pixel_size_um is not None and pixel_size_um != declared.pixel_size_um:
        msg = (
            f"pixel_size_um {pixel_size_um!r} conflicts with the experiment xyResolution / 1000 "
            f"({declared.pixel_size_um!r})."
        )
        raise ValueError(msg)
    return declared


def _image_transformation(image_to_table: Affine, calibration: Calibration | None) -> Affine:
    """Return the image transform in its selected frame, with checked float64 composition."""
    if calibration is None:
        return Affine(image_to_table.matrix.copy(), input_axes=_XY_AXES, output_axes=_XY_AXES)

    matrix = image_to_table.matrix.copy()
    with np.errstate(over="ignore", under="ignore"):
        matrix[:2] *= calibration.pixel_size_um
    if not np.isfinite(matrix).all() or not has_finite_inverse(matrix):
        message = "image_to_table and the pixel size must produce a finite and invertible physical image transform."
        raise ValueError(message)
    return Affine(matrix, input_axes=_XY_AXES, output_axes=_XY_AXES)


def table_frame(name: str, *, multiple: bool, calibrated: bool) -> str:
    """Keep distinct acquisitions in separate frames even after calibration."""
    if multiple:
        return f"{name}_table_um" if calibrated else f"{name}_table_pixels"
    return "global" if calibrated else "table_pixels"


def image_placement(  # noqa: PLR0913 - Distinguish local frames, scan placement and registration.
    image: TiffImage | QpiScan,
    scan: Placement | None,
    *,
    prefix: str,
    has_cells: bool,
    frame: str,
    registration: Affine | None,
    calibration: Calibration | None,
) -> Placement:
    """Map reference pixels into the registered table frame or the image's own frame."""
    if registration is not None:
        return Placement(
            image.shape,
            frame,
            "micrometer" if calibration else "pixel",
            _image_transformation(registration, calibration),
        )
    if scan is not None:
        return scan
    if image.pixel_size_um is None:
        return Placement(image.shape, f"{prefix}image_pixels", "pixel", Identity())
    name = f"{prefix}image_um" if prefix or has_cells else "global"
    return Placement(image.shape, name, "micrometer", Scale(list(image.pixel_size_um), axes=_XY_AXES))
