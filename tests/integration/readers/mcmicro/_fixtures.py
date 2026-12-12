"""Deterministic MCMICRO WSI/TMA artifacts with explicit scientific oracles."""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import tifffile
from skimage.measure import regionprops_table

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class McmicroFixture:
    """Identify one format-faithful input tree and its intended pairing state."""

    root: Path
    mode: Literal["wsi", "tma"]
    samples: tuple[str, ...]


def _write_image(path: Path, shape: tuple[int, int, int], offset: int, *, compressed: bool = False) -> None:
    """Write independent CYX integer pixel values and native strip metadata."""
    image = np.arange(prod(shape), dtype=np.uint16).reshape(shape) + offset
    tifffile.imwrite(
        path,
        image,
        metadata={"axes": "CYX"},
        photometric="minisblack",
        rowsperstrip=5,
        compression="deflate" if compressed else None,
    )


def _write_sample(
    root: Path,
    sample: str,
    shape: tuple[int, int, int],
    *,
    methods: tuple[str, ...],
    marker_names: tuple[str, ...],
) -> None:
    """Write each segmentation and its independently identified quantification table."""
    for index, method in enumerate(methods):
        directory = root / "segmentation" / f"{method}-{sample}"
        directory.mkdir(parents=True)
        labels = np.zeros((1, shape[1], shape[2]), dtype=np.uint32)
        labels[:, 2:5, 2:6] = 1 + index * 10
        labels[:, -5:-2, -6:-2] = 2 + index * 10
        tifffile.imwrite(
            directory / "cell.ome.tif",
            labels,
            metadata={"axes": "CYX"},
            photometric="minisblack",
            rowsperstrip=5,
            compression="deflate" if index else None,
        )
        canonical = tuple(
            f"{name}_{marker_names[:i].count(name) + 1}" if marker_names.count(name) > 1 else name
            for i, name in enumerate(marker_names)
        )
        data = {name: [10.125 + i * 20 + index, 20.5 + i * 20 + index] for i, name in enumerate(canonical)}
        frame = pd.DataFrame(
            {
                "CellID": [1 + index * 10, 2 + index * 10],
                **data,
                "X_centroid": [3.5, shape[2] - 4.5],
                "Y_centroid": [3.0, shape[1] - 4.0],
                "area": [12.0, 12.0],
                "custom_note": ["first", "second"],
                f"{canonical[0]}_intensity_max": [100.0, 200.0],
            }
        )
        frame.to_csv(root / "quantification" / f"{sample}--{method}_cell.csv", index=False)


def write_mcmicro_dataset(
    path: Path,
    *,
    mode: Literal["wsi", "tma"] = "wsi",
    multiple_methods: bool = False,
    duplicate_markers: bool = False,
) -> McmicroFixture:
    """Write registered fluorescence and the corresponding masks and measurements."""
    path.mkdir(parents=True, exist_ok=True)
    (path / "qc").mkdir()
    (path / "qc" / "params.yml").write_text(
        f"workflow:\n  tma: {str(mode == 'tma').lower()}\n  background: false\n", encoding="utf-8"
    )
    markers = ("DAPI", "CD3", "DAPI") if duplicate_markers else ("CD3", "DAPI")
    marker_frame = pd.DataFrame({"marker_name": markers, "cycle": [1] * len(markers)})
    marker_frame["channel_number"] = np.arange(1, len(markers) + 1)
    marker_frame.to_csv(path / "markers.csv", index=False)
    (path / "registration").mkdir()
    (path / "quantification").mkdir()
    _write_image(path / "registration" / "sample_part_7.ome.tif", (len(markers), 64, 80), 0)
    methods = ("mccellpose", "unmicst") if multiple_methods else ("mccellpose",)
    if mode == "wsi":
        _write_sample(
            path,
            "sample_part_7",
            (len(markers), 64, 80),
            methods=methods,
            marker_names=markers,
        )
        return McmicroFixture(path, mode, ("sample_part_7",))
    cores = path / "dearray"
    (cores / "masks").mkdir(parents=True)
    qc = path / "qc" / "coreograph"
    qc.mkdir()
    (qc / "centroidsY-X.txt").write_text("50 60\n2 4\n", encoding="utf-8")
    # This QC thumbnail intentionally differs from registered fluorescence.
    tifffile.imwrite(qc / "TMA_MAP.tif", np.full((6, 8, 3), 255, dtype=np.uint8), photometric="rgb")
    for sample, height, width in (("1", 30, 40), ("2", 21, 31)):
        shape = (len(markers), height, width)
        _write_image(cores / f"{sample}.ome.tif", shape, int(sample) * 1000, compressed=sample == "2")
        _write_sample(
            path,
            sample,
            shape,
            methods=methods,
            marker_names=markers,
        )
        mask = np.ones((height // 10, width // 10), dtype=np.uint8)
        mask[0, 0] = 0
        tifffile.imwrite(
            cores / "masks" / f"{sample}_mask.tif", mask, metadata={"axes": "YX"}, photometric="minisblack"
        )
    return McmicroFixture(path, mode, ("1", "2"))


def _write_large_ids(fixture: McmicroFixture, identifiers: tuple[int, int]) -> None:
    """Write exact source IDs to uint64 TIFF labels and their matching textual quantification."""
    for sample in fixture.samples:
        height, width = (64, 80) if fixture.mode == "wsi" else ((30, 40) if sample == "1" else (21, 31))
        labels = np.zeros((height, width), dtype=np.uint64)
        labels[2, 2], labels[3, 3] = identifiers
        tifffile.imwrite(
            fixture.root / "segmentation" / f"mccellpose-{sample}" / "cell.ome.tif",
            labels,
            ome=False,
            metadata={"axes": "YX"},
            photometric="minisblack",
        )
        source = fixture.root / "quantification" / f"{sample}--mccellpose_cell.csv"
        source.write_text(
            f"CellID,CD3,DAPI,X_centroid,Y_centroid\n{identifiers[0]},1,0,2,2\n{identifiers[1]},0,2,3,3\n",
            encoding="utf-8",
        )


def _analytic_dataset(root: Path) -> np.ndarray:
    """Write MCQuant's direct centroid-1/0 mapping for three exact mask shapes."""
    write_mcmicro_dataset(root)
    image = np.zeros((2, 64, 80), dtype=np.uint16)
    tifffile.imwrite(
        root / "registration" / "sample_part_7.ome.tif",
        image,
        ome=True,
        photometric="minisblack",
        metadata={
            "axes": "CYX",
            "PhysicalSizeX": 2,
            "PhysicalSizeY": 3,
            "PhysicalSizeXUnit": "µm",
            "PhysicalSizeYUnit": "µm",
        },
    )
    labels = np.zeros((64, 80), dtype=np.uint32)
    labels[1, 2] = 2
    labels[3:5, 4:7] = 7
    labels[5, 8] = labels[6, 8] = labels[6, 9] = 11
    tifffile.imwrite(
        root / "segmentation" / "mccellpose-sample_part_7" / "cell.ome.tif",
        labels,
        metadata={"axes": "YX"},
        photometric="minisblack",
    )
    measured = pd.DataFrame(regionprops_table(labels, properties=("label", "centroid", "area"))).set_index("label")
    measured = measured.loc[[11, 2, 7]]
    frame = pd.DataFrame(
        {
            "CellID": [11, 2, 7],
            "CD3": [1, 2, 3],
            "DAPI": [0, 4, 5],
            "X_centroid": measured["centroid-1"].to_numpy(),
            "Y_centroid": measured["centroid-0"].to_numpy(),
            "Area": measured["area"].to_numpy(),
            "Orientation": [0.125, -0.25, np.nan],
            "MajorAxisLength": [2.0, 0.0, 4.0],
            "Eccentricity": [0.0, 0.5, 1.0],
        }
    )
    frame.to_csv(root / "quantification" / "sample_part_7--mccellpose_cell.csv", index=False)
    return np.asarray([[25 / 3, 17 / 3], [2, 1], [5, 3.5]])


def _calibrate(path: Path, spacing: tuple[float, float | None]) -> None:
    pixels = tifffile.imread(path)
    metadata: dict[str, str | float] = {
        "axes": "CYX" if pixels.ndim == 3 else "YX",
        "PhysicalSizeX": spacing[0],
        "PhysicalSizeXUnit": "µm",
    }
    if spacing[1] is not None:
        metadata.update(PhysicalSizeY=spacing[1], PhysicalSizeYUnit="µm")
    tifffile.imwrite(path, pixels, ome=True, photometric="minisblack", metadata=metadata)


def write_pipeline(
    root: Path,
    *,
    nf: bool = True,
    corrected: bool = False,
    tma: bool = False,
    spacing: tuple[float, str] | None = (0.4, "µm"),
) -> None:
    """Write a three-plane source, optional Backsub and a measured asymmetric rectangle."""
    sample = "patient-2"
    for name in ("registration/ashlar", "pipeline_info", "prelude") if nf else ("registration", "qc"):
        (root / name).mkdir(parents=True)
    wide = "marker_name,channel_number,cycle_number,remove\nA,1,1,false\nB,2,1,true\nC,3,1,false\n"
    if nf:
        (root / "pipeline_info/params_1.json").write_text(
            json.dumps({"tma_dearray": tma, "backsub": corrected, "segmentation": "mesmer"})
        )
        report = "row_id\tvariable_name\tvalue\tcheck\n"
        for index in (3, 1, 2):
            for name, value in zip(wide.splitlines()[0].split(","), wide.splitlines()[index].split(","), strict=True):
                report += f"{index}\t{name}\t{value}\t❌\n"
        (root / "prelude/markers_markersheet_mqc.tsv").write_text(report)
    else:
        (root / "qc/params.yml").write_text(
            f"workflow: {{tma: {str(tma).lower()}, background: {str(corrected).lower()}, background-method: backsub}}\n"
            f"modules: {{watershed: {{name: s3seg, version: 1.5.6}}}}\n"
        )
        (root / "markers.csv").write_text(wide)
    registration = root / ("registration/ashlar" if nf else "registration")
    data = np.arange(3 * 12 * 20, dtype=np.uint16).reshape(3, 12, 20)
    metadata: dict[str, str | float] = {"axes": "CYX"}
    if spacing:
        metadata.update(
            PhysicalSizeX=spacing[0], PhysicalSizeXUnit=spacing[1], PhysicalSizeY=0.8, PhysicalSizeYUnit="µm"
        )
    tifffile.imwrite(registration / f"{sample}.ome.tif", data, photometric="minisblack", metadata=metadata)
    names = ["A", "B", "C"]
    owner = sample
    if corrected:
        data = data[[0, 2]]
        names = ["A", "C"]
        owner += "_backsub"
        directory = root / ("backsub" if nf else "background")
        directory.mkdir()
        (directory / (f"{owner}.csv" if nf else "markers_bs.csv")).write_text(
            "marker_name,channel_number,cycle_number\nA,1,1\nC," + ("3" if nf else "2") + ",1\n"
        )
        x = spacing[0] if spacing else 1.0
        tifffile.imwrite(
            directory / f"{owner}.ome.tif",
            data,
            photometric="minisblack",
            metadata={"axes": "CYX", "Channel": {"Name": names}, "PhysicalSizeX": x, "PhysicalSizeY": x},
        )
    if tma:
        crop = root / ("tma_dearray" if nf else "dearray")
        (crop / "masks").mkdir(parents=True)
        data = data[:, 2:10, 1:11]
        tifffile.imwrite(
            crop / ("1.tif" if nf else "1.ome.tif"), data, imagej=nf, photometric="minisblack", metadata={"axes": "CYX"}
        )
        tifffile.imwrite(crop / "masks/1_mask.tif", np.ones((4, 5), dtype="uint8"))
        owner = "1"
    masks = root / "segmentation" / ("deepcell_mesmer" if nf else f"unmicst-{owner}")
    masks.mkdir(parents=True)
    mask = np.zeros(data.shape[1:], dtype="int32")
    mask[1:3, 2:6] = 7
    maskname = ("patient-2_1_mask.tif" if tma else "patient-2_mask.tif") if nf else "cell.ome.tif"
    tifffile.imwrite(masks / maskname, mask)
    quant = root / ("quantification/mcquant/mesmer" if nf else "quantification")
    quant.mkdir(parents=True)
    filename = ("1_patient-2_1_mask.csv" if tma else "patient-2.csv") if nf else f"{owner}--unmicst_cell.csv"
    means = ",".join(str(plane[mask > 0].mean()) for plane in data)
    (quant / filename).write_text("CellID,X_centroid,Y_centroid,Area," + ",".join(names) + f"\n7,3.5,1.5,8,{means}\n")
