"""Deterministic raster and polygon writers for Generic workflows."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import tifffile
from shapely.geometry import mapping

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from numpy.typing import NDArray
    from shapely.geometry.base import BaseGeometry


def write_geojson(
    path: Path,
    geometries: Sequence[BaseGeometry | None],
    *,
    collection: bool = False,
    feature_ids: Sequence[object] | None = None,
) -> Path:
    values = [mapping(geometry) if geometry is not None else None for geometry in geometries]
    document = (
        {"type": "GeometryCollection", "geometries": values}
        if collection
        else {
            "type": "FeatureCollection",
            "crs": {"type": "name", "properties": {"name": "EPSG:4326"}},
            "features": [
                {"type": "Feature", "id": identifier, "properties": {"note": "discarded"}, "geometry": value}
                for identifier, value in zip(
                    feature_ids if feature_ids is not None else [f"vendor-{index}" for index in range(len(values))],
                    values,
                    strict=True,
                )
            ],
        }
    )
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def write_tiff(
    path: Path,
    data: np.ndarray,
    axes: str,
    *,
    compression: str | None = None,
) -> None:
    tifffile.imwrite(
        path,
        data,
        compression=compression,
        photometric="minisblack",
        metadata={"axes": axes},
        tile=(16, 16),
    )


def write_series(path: Path) -> None:
    with tifffile.TiffWriter(path, ome=True) as writer:
        for index, size in enumerate((0.5, 2.0)):
            writer.write(
                np.full((16 + index, 24), 31 + index, dtype=np.uint16),
                photometric="minisblack",
                metadata={"axes": "YX", "PhysicalSizeX": size, "PhysicalSizeY": size},
            )


def write_markers(path: Path) -> NDArray[np.uint16]:
    values = np.arange(3 * 16 * 24, dtype=np.uint16).reshape(3, 16, 24)
    tifffile.imwrite(
        path,
        values,
        photometric="minisblack",
        metadata={
            "axes": "CYX",
            "Channel": {"Name": ["Zn", "A", "F"]},
            "PhysicalSizeX": 500,
            "PhysicalSizeXUnit": "nm",
            "PhysicalSizeY": 0.0002,
            "PhysicalSizeYUnit": "cm",
        },
    )
    return values


def write_linked_markers(path: Path, *, incompatible: bool) -> NDArray[np.uint16]:
    """Map two physical files in reverse channel order with a partial metadata peer."""
    first = "urn:uuid:11111111-1111-4111-8111-111111111111"
    second = "urn:uuid:22222222-2222-4222-8222-222222222222"
    namespace = "http://www.openmicroscopy.org/Schemas/OME/2016-06"
    xml = f"""<OME xmlns="{namespace}" UUID="{first}"><Image ID="Image:0">
    <Pixels ID="Pixels:0" Type="uint16" DimensionOrder="XYZCT" SizeX="64" SizeY="64" SizeC="3" SizeT="1" SizeZ="1">
    <Channel ID="Channel:0" Name="Zn" SamplesPerPixel="1"/>
    <Channel ID="Channel:1" Name="A" SamplesPerPixel="1"/>
    <Channel ID="Channel:2" Name="F" SamplesPerPixel="1"/>
    <TiffData IFD="0" FirstC="2" PlaneCount="1"><UUID FileName="{path.name}">{first}</UUID></TiffData>
    <TiffData IFD="0" FirstC="1" PlaneCount="1"><UUID FileName="peer.ome.tif">{second}</UUID></TiffData>
    <TiffData IFD="1" FirstC="0" PlaneCount="1"><UUID FileName="peer.ome.tif">{second}</UUID></TiffData>
    </Pixels></Image></OME>"""
    partial = f'<OME xmlns="{namespace}" UUID="{second}"><BinaryOnly MetadataFile="{path.name}" UUID="{first}"/></OME>'
    ramp = np.arange(4096, dtype=np.uint16).reshape(64, 64)
    tifffile.imwrite(path, ramp + 31, description=xml, metadata=None, tile=(32, 32))
    with tifffile.TiffWriter(path.with_name("peer.ome.tif"), byteorder=">") as writer:
        writer.write(ramp + 57, description=partial, metadata=None, tile=(32, 32), compression="deflate", predictor=2)
        writer.write(
            ramp + 84, metadata=None, tile=(16, 64) if incompatible else (32, 32), compression="deflate", predictor=2
        )
    return np.stack((ramp + 84, ramp + 57, ramp + 31))


def write_rounded_ome(path: Path) -> NDArray[np.uint16]:
    source = np.arange(35 * 49, dtype=np.uint16).reshape(35, 49)
    reduced = source[1::2, 1::2]
    with tifffile.TiffWriter(path, ome=True) as writer:
        writer.write(
            source,
            subifds=1,
            tile=(16, 16),
            photometric="minisblack",
            metadata={"axes": "YX", "PhysicalSizeX": 0.5, "PhysicalSizeY": 2.0},
        )
        writer.write(reduced, tile=(16, 16), subfiletype=1, photometric="minisblack")
    return reduced


def write_bigtiff(path: Path) -> NDArray[np.uint16]:
    base = np.arange(32 * 32, dtype=np.uint16).reshape(32, 32)
    reduced = base[::2, ::2]
    with tifffile.TiffWriter(path, bigtiff=True) as writer:
        writer.write(
            base,
            tile=(16, 16),
            subifds=1,
            photometric="minisblack",
            metadata={"axes": "YX"},
        )
        writer.write(reduced, tile=(16, 16), subfiletype=1, photometric="minisblack")
    return reduced
