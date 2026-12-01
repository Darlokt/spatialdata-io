"""Small native Atera 1.2 ROI manifest and stored OME pyramids."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING
from uuid import NAMESPACE_URL, uuid5

import numpy as np
import tifffile

if TYPE_CHECKING:
    from pathlib import Path

CHANNELS = ("DAPI", "ATP1A1/CD45/E-Cadherin", "18S", "alphaSMA/Vimentin")
IMAGE_ENTRY = "morphology_2d/ch0000_dapi.ome.tif"
VOLUME_ENTRY = "morphology_3d/ch0000_dapi_3d.ome.tif"


def write_manifest(root: Path, *, stained: bool = True) -> Path:
    manifest = {
        "major_version": 1,
        "minor_version": 2,
        "chemistry_version": "Atera v1",
        "analysis_sw_version": "atera-1.0.0.0",
        "segmentation_stain": "atera_cell_segmentation_stains_v1" if stained else "atera_dapi_18s_only_v1",
        "pixel_size": 0.25,
        "z_step_size": 3.0,
        "images": {"morphology_2d_filepath": IMAGE_ENTRY, "morphology_3d_filepath": VOLUME_ENTRY},
        "explorer_files": {
            "transcripts_zarr_filepath": "transcripts.zarr.zip",
            "cell_feature_zarr_filepath": "cell_feature_matrix.zarr.zip",
            "cell_feature_viz_zarr_filepath": "csc_cell_feature_matrix.zarr.zip",
            "cells_zarr_filepath": "cells.zarr.zip",
        },
    }
    path = root / "experiment.spatial"
    path.write_text(json.dumps(manifest))
    return path


def write_images(
    root: Path,
    *,
    stained: bool = True,
    channel_names: tuple[str, ...] | None = None,
    focus_levels: tuple[tuple[int, int], ...] | None = None,
    even_grid: bool = False,
) -> None:
    channels = channel_names or (CHANNELS if stained else ("DAPI", "18S"))
    height, width, depth = (32, 64, 4) if even_grid else (33, 35, 3)
    native_level = (height // 2, width // 2)
    if focus_levels is None:
        focus_levels = (native_level,)
    directory = (root / IMAGE_ENTRY).parent
    directory.mkdir()
    # FirstC in TiffData orders the planes even when the peer filenames sort in reverse.
    names = ("ch0000_dapi.ome.tif", *(f"ch{i:04d}.ome.tif" for i in reversed(range(1, len(channels)))))
    uuids = [f"urn:uuid:{uuid5(NAMESPACE_URL, name)}" for name in names]
    channel_xml = "".join(f'<Channel ID="Channel:{i}" Name="{c}" SamplesPerPixel="1"/>' for i, c in enumerate(channels))
    mapping = "".join(
        f'<TiffData FirstC="{i}" FirstZ="0" FirstT="0" IFD="0" PlaneCount="1">'
        f'<UUID FileName="{name}">{uuids[i]}</UUID></TiffData>'
        for i, name in enumerate(names)
    )
    for i, name in enumerate(names):
        xml = (
            f'<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06" UUID="{uuids[i]}">'
            f'<Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" '
            f'SizeX="{width}" SizeY="{height}" SizeZ="1" SizeC="{len(channels)}" SizeT="1" '
            f'PhysicalSizeX="0.25" PhysicalSizeY="0.25">{channel_xml}{mapping}</Pixels></Image></OME>'
        )
        with tifffile.TiffWriter(directory / name, ome=False) as tiff:
            tiff.write(
                np.full((height, width), i + 10, np.uint16),
                tile=(16, 16),
                metadata=None,
                description=xml,
                subifds=len(focus_levels),
            )
            for level, shape in enumerate(focus_levels, start=1):
                tiff.write(np.full(shape, i + 100 * level, np.uint16), tile=(16, 16), metadata=None, subfiletype=1)

    volume = root / VOLUME_ENTRY
    volume.parent.mkdir()
    with tifffile.TiffWriter(volume, ome=True) as tiff:
        planes = np.arange(depth, dtype=np.uint16) * (2 if even_grid else 1)
        base = np.broadcast_to(planes[:, None, None], (depth, height, width))
        tiff.write(
            base,
            photometric="minisblack",
            subifds=1,
            tile=(16, 16),
            metadata={
                "axes": "ZYX",
                "PhysicalSizeX": 0.25,
                "PhysicalSizeY": 0.25,
                "PhysicalSizeZ": 3.0,
                "Channel": {"Name": ["DAPI"]},
            },
        )
        reduced_height, reduced_width = native_level
        tiff.write(
            base[:, :reduced_height, :reduced_width] + 30, photometric="minisblack", tile=(16, 16), subfiletype=1
        )
