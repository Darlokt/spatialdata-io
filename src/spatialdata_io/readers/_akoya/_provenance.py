"""Describe the Akoya grids and measurements used to build SpatialData.

Both readers retain measured spacing independently of the final placement.
The reference encoding owns its XML and software declarations, even when
only a mask or companion is emitted. Channel records follow measured page
and sample order, keeping optical bands separate from biological targets.
Cycle and channel IDs use decimal strings because the reader accepts
XML indices beyond the exact integer range of binary64.

These projections use closed TIFF metadata and the selected C coordinates.
They allocate fresh JSON records without opening a source or reading pixels.

References
----------
- `Akoya, Phenochart 2.2.0, Appendix B, QPTIFF specification
  <https://www.quanterix.com/wp-content/uploads/2026/01/Phenochart-User-Guide-for-version-2.2.0.pdf#page=54>`_
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from spatialdata_io.readers._akoya._images import QpiChannel, QpiScan
    from spatialdata_io.readers._akoya._labels import MaskSource
    from spatialdata_io.readers._akoya._transforms import Placement
    from spatialdata_io.readers._utils.metadata.json import JsonValue


def acquisition_record(
    grid: Placement,
    spacing: tuple[float, float] | None,
    *,
    source: dict[str, JsonValue] | None = None,
    slide_id: str | None = None,
) -> dict[str, JsonValue]:
    """Attach the native shape to the owned declarations and keep the final frame separate."""
    if source is None:
        source = {}
    source["shape_yx"] = list(grid.shape)
    record: dict[str, JsonValue] = {"frame": grid.frame, "units": grid.unit, "source": source}
    if slide_id is not None:
        record["slide_id"] = slide_id
    if spacing is not None:
        record["spacing_xy_um"] = list(spacing)
    return record


def mask_record(acquisition_id: str, mask: MaskSource) -> dict[str, JsonValue]:
    """Record the native mask-to-image mapping, including coincident grids."""
    matrix = mask.to_image or ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    return {"acquisition_id": acquisition_id, "labels_to_image": [list(row) for row in matrix]}


def _scan_source(scan: QpiScan) -> dict[str, JsonValue]:
    """Keep XML versions, producer and nominal pitch with the encoding that declares them."""
    source: dict[str, JsonValue] = {"generation": scan.generation}
    if scan.description_version is not None:
        source["description_version"] = scan.description_version
    elif scan.page_versions:
        source["page_versions"] = list(scan.page_versions)
    if scan.software is not None:
        source["acquisition_software"] = scan.software
    if scan.nominal_pixel_size_um is not None:
        source["nominal_pixel_size_um"] = scan.nominal_pixel_size_um
    return source


def reference_source(scan: QpiScan, stem: str, encoding: str, *, reference_only: bool) -> dict[str, JsonValue]:
    """Retain the selected encoding's declarations here only if its image is absent."""
    source: dict[str, JsonValue] = {"scan_stem": stem, "reference_encoding": encoding}
    if scan.stage_position_um is not None:
        source["stage_position_um"] = list(scan.stage_position_um)
    if reference_only:
        source["reference"] = _scan_source(scan)
    return source


def _channel_record(channel: QpiChannel, name: str) -> dict[str, JsonValue]:
    """Keep the original measurement independent of suffixes and display overrides."""
    source: dict[str, JsonValue] = {k: list(v) if isinstance(v, tuple) else v for k, v in channel.quantities}
    source["page_index"] = channel.page_index
    if channel.sample is not None:
        source["sample"] = channel.sample
    if channel.band is not None:
        source["band_name"] = channel.band
    if channel.page_cycle is not None:
        source["imaging_cycle_zero_based"] = str(channel.page_cycle)

    record: dict[str, JsonValue] = {"name": name, "channel_id": channel.channel_id, "source": source}
    if label := channel.matching_name:
        record["source_name"] = label
    if channel.biomarker is not None:
        record["marker"] = channel.biomarker

    if profile := channel.profile:
        if channel.biomarker is None:
            record["marker"] = profile.marker
        elif channel.biomarker != profile.marker:
            source["profile_marker"] = profile.marker
        if profile.clone is not None:
            record["clone"] = profile.clone
        fields: dict[str, JsonValue] = {
            "profile_cycle": str(profile.cycle) if profile.cycle is not None else None,
            "profile_channel": str(profile.channel) if profile.channel is not None else None,
            "profile_exposure_ms": profile.exposure_ms,
            "profile_wavelength_nm": profile.wavelength_nm,
            "profile_reporter": profile.reporter,
            "profile_reagent_barcode": profile.reagent_barcode,
            "profile_dye": profile.dye,
            "profile_marker_class": profile.marker_class,
        }
        source.update((key, value) for key, value in fields.items() if value is not None)
    return record


def scan_record(scan: QpiScan, acquisition_id: str, names: tuple[str, ...]) -> dict[str, JsonValue]:
    """Keep annotated channels in C order. RGB sample roles alone carry no measurement annotations."""
    record: dict[str, JsonValue] = {"acquisition_id": acquisition_id, "source": _scan_source(scan)}
    first = scan.channels[0]
    if first.sample is None or first.matching_name or first.quantities or first.page_cycle is not None:
        record["channels"] = [_channel_record(ch, name) for ch, name in zip(scan.channels, names, strict=True)]
    return record
