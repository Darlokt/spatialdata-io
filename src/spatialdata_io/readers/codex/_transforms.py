"""Calibrate CODEX cell positions and place reference grids.

A cell table records positions in native region pixels. The caller selects
its calibration to locate those positions in micrometres.

- ``table_pixel_size_um`` gives micrometres per native acquisition/table pixel.
- ``experiment_file`` selects an Akoya ``experiment.json`` declaring
  ``xyResolution`` in nm/pixel. The HuBMAP acquisition schemas share
  ``zPitch``, ``tileWidth`` and ``tileHeight`` with ``xyResolution``. These
  fields identify the native layout. An optional experiment version is
  retained as provenance.

If both calibrations are given they must agree exactly. The caller's
``image_to_table`` affine relates the stitched image grid to table pixels.

The table scale applies after registration. Without registration, images
retain their own spatial calibration. QPI scans can share a slide frame
when their slide identity, stage coordinates and sampling establish it.

References
----------
- `HuBMAP, CODEX acquisition units
  <https://github.com/hubmapconsortium/codex-pipeline/blob/23ee6afac99c5b22caf17da03b0018da67f5ed34/README.md#L61-L71>`_
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from spatialdata.transformations import Affine, Identity, Scale

from spatialdata_io.readers._akoya._transforms import (
    Placement,
    has_finite_inverse,
    scan_placements,
    validate_grid_extent,
    validate_xy_affine,
)
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, reading
from spatialdata_io.readers._utils.metadata.json import read_json_object
from spatialdata_io.readers.codex._layout import CellRegion, ScanReference

if TYPE_CHECKING:
    import numpy.typing as npt

    from spatialdata_io.readers._akoya._images import QpiScan
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.codex._layout import ImageRegion

_CALLER_SOURCE = "Caller-declared micrometres per native acquisition/table pixel."
_EXPERIMENT_SOURCE = "Caller-associated Akoya experiment xyResolution in nm/pixel, divided by 1000."
_XY_AXES = ("x", "y")


@dataclass(frozen=True, slots=True)
class Calibration:
    """Invertible scale in micrometres per table pixel and its origin.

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

    def check_extent(self, coordinates: npt.NDArray[np.number]) -> None:
        """Reject physical XY overflow without allocating scaled circle coordinates."""
        # Scaling down cannot overflow. For larger scales both signs matter.
        if self.pixel_size_um <= 1:
            return

        extent = max(-float(coordinates.min()), float(coordinates.max()))
        if not math.isfinite(extent * self.pixel_size_um):
            message = "The table pixel size produces nonfinite physical cell coordinates."
            raise ValueError(message)


def _valid_scale(size_um: float) -> bool:
    """Require a positive float64 scale and a finite inverse for spatial queries."""
    # Check the range before converting an unbounded Python integer.
    return 0 < size_um <= sys.float_info.max and math.isfinite(1.0 / float(size_um))


def validate_calibration(table_pixel_size_um: float | None, image_to_table: Affine | None) -> None:
    """Validate the public scale and affine before any I/O."""
    if table_pixel_size_um is not None:
        if isinstance(table_pixel_size_um, bool) or not isinstance(table_pixel_size_um, (int, float)):
            msg = "table_pixel_size_um must be a positive finite number or None."
            raise TypeError(msg)
        if not _valid_scale(table_pixel_size_um):
            msg = "table_pixel_size_um must be a positive finite float64 scale with a finite inverse."
            raise ValueError(msg)

    if image_to_table is not None:
        validate_xy_affine(image_to_table, option="image_to_table")


def read_experiment(path: ArtifactFile) -> Calibration:
    """Read native pixel spacing and the optional experiment version.

    Require the acquisition fields that identify an Akoya experiment and
    convert its positive finite XY resolution from nanometres to micrometres.
    """
    with reading(SourceIdentity("codex", "experiment calibration"), path):
        metadata = read_json_object(path)
        version = metadata.get("version")
        if version is not None and (
            not isinstance(version, str) or not re.fullmatch(r"[\w.+ ()-]+", version) or not version.strip()
        ):
            message = f"Expected a nonblank experiment version string. Found {version!r}."
            raise ReaderFormatError(message)

    with reading(SourceIdentity("codex", "experiment calibration", version), path):
        # Both HuBMAP acquisition schemas use these fields regardless of release.
        pitch = metadata.get("zPitch")
        width = metadata.get("tileWidth")
        height = metadata.get("tileHeight")
        if (
            isinstance(pitch, bool)
            or not isinstance(pitch, (int, float))
            or any(type(size) is not int or size <= 0 for size in (width, height))
        ):
            message = (
                "Expected Akoya acquisition metadata with numeric zPitch and positive integers "
                "for tileWidth and tileHeight. "
                f"Found zPitch={pitch!r}, tileWidth={width!r}, tileHeight={height!r}."
            )
            raise ReaderFormatError(message)

        resolution = metadata.get("xyResolution")
        if isinstance(resolution, bool) or not isinstance(resolution, (int, float)):
            message = f"Expected positive xyResolution in nm/pixel. Found {resolution!r}."
            raise ReaderFormatError(message)
        size_um = resolution / 1000
        if not _valid_scale(size_um):
            message = (
                "Expected xyResolution to give a representable positive micrometre scale and inverse. "
                f"Found {resolution!r}."
            )
            raise ReaderFormatError(message)

    return Calibration(size_um, _EXPERIMENT_SOURCE, version)


def resolve_calibration(table_pixel_size_um: float | None, experiment: ArtifactFile | None) -> Calibration | None:
    """Return the table calibration, requiring an exact match when both sources are given."""
    if experiment is None:
        return None if table_pixel_size_um is None else Calibration(float(table_pixel_size_um), _CALLER_SOURCE, None)

    declared = read_experiment(experiment)
    if table_pixel_size_um is not None and table_pixel_size_um != declared.pixel_size_um:
        msg = (
            f"table_pixel_size_um {table_pixel_size_um!r} conflicts with the experiment xyResolution / 1000 "
            f"({declared.pixel_size_um!r})."
        )
        raise ValueError(msg)
    return declared


def registered_placement(
    shape: tuple[int, int], frame: str, image_to_table: Affine, calibration: Calibration | None
) -> Placement:
    """Own the registration coefficients and scale both XY rows, including translation."""
    matrix = image_to_table.matrix.copy()
    if calibration is not None:
        with np.errstate(over="ignore", under="ignore"):
            matrix[:2] *= calibration.pixel_size_um
        if not np.isfinite(matrix).all() or not has_finite_inverse(matrix):
            message = "image_to_table and the table scale must produce a finite and invertible image transform."
            raise ValueError(message)

    validate_grid_extent(matrix, shape, option="image_to_table")
    transform = Affine(matrix, input_axes=_XY_AXES, output_axes=_XY_AXES)
    return Placement(shape, frame, "micrometer" if calibration else "pixel", transform)


def table_frame(name: str, *, multiple: bool, calibrated: bool) -> str:
    """Keep distinct acquisitions in separate frames even after calibration."""
    if multiple:
        return f"{name}_table_um" if calibrated else f"{name}_table_pixels"
    return "global" if calibrated else "table_pixels"


def independent_placements(regions: tuple[CellRegion | ImageRegion, ...]) -> dict[str, Placement]:
    """Place unregistered references on their own grids, grouping scans that share a slide."""
    multiple = len(regions) > 1
    placements: dict[str, Placement] = {}
    scans: dict[str, QpiScan] = {}
    scan_frames: dict[str, str] = {}

    for entry in regions:
        if entry.raster is None:
            continue
        image = entry.raster.reference
        base = f"{entry.name}_image" if multiple else "image"
        independent = multiple or isinstance(entry, CellRegion)
        if isinstance(image, ScanReference):
            scans[entry.name] = image.image
            if independent:
                scan_frames[entry.name] = base
            continue

        if image.pixel_size_um is None:
            placements[entry.name] = Placement(image.shape, f"{base}_pixels", "pixel", Identity())
        else:
            frame = f"{base}_um" if independent else "global"
            transform = Scale(list(image.pixel_size_um), axes=_XY_AXES)
            placements[entry.name] = Placement(image.shape, frame, "micrometer", transform)

    if scans:
        placements.update(scan_placements(scans, reader="codex", independent_frames=scan_frames))
    return placements
