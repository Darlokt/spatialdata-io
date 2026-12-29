"""Small independent Pyxa v1 exports, including two registered native mosaic levels."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
import zarr

from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_IDS = ["cell_007", "cell_2", "cell_10"]


def write_export(root: Path, *, split: bool = False, complete: bool = True) -> Path:
    """Write equivalent instrument and flat exports with deliberately unsorted cell IDs."""
    tables = root / "ag_output" if split else root
    tables.mkdir(parents=True, exist_ok=True)
    (tables / "cell_by_gene_v1.csv").write_text(
        "cell_id,GeneB,Blank1,GeneA\ncell_007,2,0,1\ncell_2,0,0,0\ncell_10,0,1,0\n"
    )
    (tables / "cell_metadata_v1.csv").write_text(
        "cell_id,FOV,X_pixels,Y_pixels,Z_pixels,Volume_um3,X_um,Y_um,Z_um,ROI\n"
        "cell_10,01,6,2,3,7,3,1,3,R\ncell_007,01,2,2,-1,12,1,1,-1,R\ncell_2,02,2,4,1,5,1,2,1,R\n"
    )
    if complete:
        (tables / "cell_assigned_gene_v1.csv").write_text(
            "FOV,Gene,Z_pixels,Y_pixels,X_pixels,cell_id,Z_um,Y_um,X_um,ROI\n"
            "01,GeneB,-1,1,2,cell_007,-1,0.5,1,R\n01,GeneB,0,1,1,cell_007,0,0.5,0.5,R\n"
            "02,GeneA,-1,2,2,cell_007,-1,1,1,R\n02,Blank1,3,2,6,cell_10,3,1,3,R\n"
            "01,GeneA,1,0,0,Region_-1,1,0,0,R\n"
        )
        (tables / "pyxa_studio_v1.csv").write_text(
            "cell_id,FOV,Volume_um3,Z_pixels,Y_pixels,X_pixels,Cluster,X_UMAP,Y_UMAP,Z_UMAP\n"
            "cell_10,01,7,3,2,6,007,1,2,3\ncell_007,01,12,-1,2,2,7,4,5,6\n"
        )
        _write_planes(tables / "segmentation_geometries_v1.parquet")
        if split:
            write_mosaic(root / "Region" / "mosaic" / "mosaic_3d.ome.zarr")
        else:
            with TemporaryDirectory() as work:
                source = Path(work) / "mosaic_3d.ome.zarr"
                write_mosaic(source)
                with ZipFile(root / "mosaic_3d.ome.zarr.zip", "w", ZIP_STORED) as archive:
                    for member in sorted(source.rglob("*")):
                        if member.is_file():
                            archive.write(member, member.relative_to(source.parent))
    return root


def _write_planes(path: Path) -> None:
    ring = shapely.Polygon([(0, 0), (4, 0), (4, 4), (0, 4)], holes=[[(1, 1), (2, 1), (2, 2), (1, 2)]])
    shapes = [
        shapely.MultiPolygon([ring, shapely.box(5, 0, 6, 1)]),
        shapely.box(0, 0, 4, 4),
        shapely.box(5, 0, 7, 3),
        shapely.box(1, 0, 3, 4),
    ]
    write_planes(
        path,
        list(zip([_IDS[0], _IDS[1], _IDS[2], _IDS[0]], [-1, 1, 3, 1], shapes, strict=True)),
        fov=["01", "02", "01", "01"],
        border=[False, True, False, False],
    )


def write_planes(
    path: Path,
    rows: list[tuple[str, int, shapely.Geometry | bytes | None]],
    *,
    row_group_size: int = 1,
    fov: list[str] | None = None,
    border: list[bool] | None = None,
) -> ArtifactFile:
    geodata = {
        "version": "1.0.0",
        "primary_column": "geometry",
        "columns": {"geometry": {"encoding": "WKB", "crs": None, "geometry_types": list[str]()}},
    }
    identifiers, planes, geometries = zip(*rows, strict=True)
    frame = pa.table(
        {
            "ROI": ["R"] * len(rows),
            "FOV": fov if fov is not None else ["001"] * len(rows),
            "ZIndex": planes,
            "Border": border if border is not None else [i % 2 == 0 for i in range(len(rows))],
            "cell_id": identifiers,
            "geometry": pa.array(
                [
                    shapely.to_wkb(geometry) if isinstance(geometry, shapely.Geometry) else geometry
                    for geometry in geometries
                ],
                type=pa.binary(),
            ),
        }
    ).replace_schema_metadata({b"geo": json.dumps(geodata).encode()})
    pq.write_table(frame, path, row_group_size=row_group_size)
    return ArtifactFile(path)


def write_mosaic(
    path: Path,
    *,
    channels: tuple[str, ...] = ("DAPI",),
    dtype: type[np.generic] = np.uint8,
    finest_shape: tuple[int, int, int] = (5, 5, 7),
) -> None:
    """Store sharded TCZYX arrays with independent voxel-zero centres."""
    path.parent.mkdir(parents=True, exist_ok=True)
    group = zarr.open_group(path, mode="w", zarr_format=3)
    datasets = []
    for i, (zyx, spacing, centre) in enumerate(
        [
            (finest_shape, (1, 0.5, 0.5), (-1, 0, 0)),
            ((3, 3, 4), (2, 1, 1), (-0.25, 0.25, 0.75)),
        ]
    ):
        key = f"scale{i}/image"
        shape = (1, len(channels), *zyx)
        group.create_array(
            key,
            data=(np.arange(np.prod(shape), dtype=dtype).reshape(shape) + i * 41),
            chunks=(1, 1, 2, 2, 2),
            shards=(1, 1, 4, 4, 4),
            dimension_names=tuple("tczyx"),
        )
        datasets.append(
            {
                "path": key,
                "coordinateTransformations": [
                    {"type": "scale", "scale": [1, 1, *spacing]},
                    {"type": "translation", "translation": [0, 0, *centre]},
                ],
            }
        )
    group.attrs["ome"] = {
        "version": "0.5",
        "multiscales": [
            {
                "axes": [
                    {"name": a, "type": t}
                    for a, t in zip("tczyx", ["time", "channel", "space", "space", "space"], strict=True)
                ],
                "datasets": datasets,
            }
        ],
        "omero": {"channels": [{"label": name} for name in channels]},
    }


def set_mixed_mosaic_units(path: Path) -> None:
    """Express both native grids in nm along Z, implicit µm along Y and Å along X."""
    header = path / "zarr.json"
    group = json.loads(header.read_text())
    mosaic = group["attributes"]["ome"]["multiscales"][0]
    mosaic["axes"][2]["unit"] = "nanometer"
    mosaic["axes"][4]["unit"] = "angstrom"
    for level in mosaic["datasets"]:
        scale, translation = level["coordinateTransformations"]
        for vector in (scale["scale"], translation["translation"]):
            vector[2] *= 1000
            vector[4] *= 10_000
    header.write_text(json.dumps(group))


def append_invalid_plane(path: Path, *, row: int = 0) -> None:
    """Append a self-intersecting slice beyond the sampled grid."""
    table = pq.read_table(path)
    last = table.slice(row, 1)
    polygon = shapely.Polygon([(0, 0), (1, 1), (0, 1), (1, 0), (0, 0)])
    last = last.set_column(last.schema.get_field_index("ZIndex"), "ZIndex", pa.array([100]))
    last = last.set_column(last.schema.get_field_index("geometry"), "geometry", pa.array([shapely.to_wkb(polygon)]))
    pq.write_table(pa.concat_tables([table, last]), path, row_group_size=1)
