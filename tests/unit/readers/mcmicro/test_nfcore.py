"""Check exact nf-core pre-publication and published identities."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.mcmicro._layout import Microarray, Selection, WholeSlide, discover_layout

if TYPE_CHECKING:
    from pathlib import Path


def _run(root: Path, *files: str, tma: bool = False, corrected: bool = False) -> Path:
    (root / "pipeline_info").mkdir()
    (root / "pipeline_info/params_1.json").write_text(
        json.dumps({"tma_dearray": tma, "backsub": corrected, "segmentation": "mccellpose,mesmer,cellpose"})
    )
    for relative in ("registration/ashlar/patient-2.ome.tif", "prelude/markers_markersheet_mqc.tsv", *files):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return root


def test_three_methods_and_multiple_owners(tmp_path: Path) -> None:
    root = _run(
        tmp_path,
        "registration/ashlar/patient-21.ome.tif",
        "segmentation/mccellpose/patient-2_mask.ome.tif",
        "segmentation/deepcell_mesmer/patient-2_mask.tif",
        "segmentation/cellpose/patient-2_mask.tif",
        "segmentation/cellpose/patient-2_flows.tif",
        "quantification/mcquant/mccellpose/patient-2.csv",
        "quantification/mcquant/mesmer/patient-2.csv",
        "quantification/mcquant/cellpose/patient-2.csv",
        "quantification/mcquant/cellpose/patient-21.csv",
    )
    layout = discover_layout(root, selection=Selection(dataset_id="patient-2"))
    assert isinstance(layout.sources, WholeSlide)
    assert [s.key for s in layout.sources.masks if s.csv] == [
        "cellpose_instance_labels",
        "mccellpose_cell_labels",
        "mesmer_nucleus_labels",
    ]
    with pytest.raises(ReaderFormatError, match="orphan"):
        discover_layout(root, selection=Selection(dataset_id="patient-21"))


def test_cellpose_core_names_and_numeric_distractors(tmp_path: Path) -> None:
    root = _run(
        tmp_path,
        "tma_dearray/1.tif",
        "segmentation/cellpose/1_cp_masks.tif",
        "quantification/mcquant/cellpose/1_1_cp_masks.csv",
        "segmentation/deepcell_mesmer/patient-2_1_mask.tif",
        "quantification/mcquant/mesmer/1_patient-2_1_mask.csv",
        tma=True,
    )
    layout = discover_layout(root, selection=Selection(frozenset({"table"})))
    assert isinstance(layout.sources, Microarray)
    assert [mask.key for mask in layout.sources.masks] == [
        "core_1_cellpose_instance_labels",
        "core_1_mesmer_nucleus_labels",
    ]

    (root / "quantification/mcquant/mesmer/1_patient-2_2_mask.csv").touch()
    with pytest.raises(ReaderFormatError, match="image core 1 and mask core 2"):
        discover_layout(root, selection=Selection(frozenset({"table"})))


def test_composite_is_another_registered_sample(tmp_path: Path) -> None:
    root = _run(
        tmp_path,
        "registration/ashlar/patient-2_patient-2.ome.tif",
        "segmentation/cellpose/patient-2_mask.tif",
        "quantification/mcquant/cellpose/patient-2_patient-2.csv",
    )
    with pytest.raises(ReaderFormatError, match="unique sample"):
        discover_layout(root, selection=Selection(dataset_id="patient-2"))


def test_backsub_composite_and_duplicate_publications(tmp_path: Path) -> None:
    root = _run(
        tmp_path,
        "backsub/patient-2_backsub.ome.tif",
        "backsub/patient-2_backsub.csv",
        "segmentation/cellpose/patient-2_backsub.ome_cp_masks.tif",
        "quantification/mcquant/cellpose/patient-2_backsub_patient-2_backsub.csv",
        corrected=True,
    )
    correction = discover_layout(root).corrected
    assert correction is not None
    assert correction.image == root / "backsub/patient-2_backsub.ome.tif"
    (root / "quantification/mcquant/cellpose/patient-2.csv").touch()
    with pytest.raises(ReaderFormatError, match="2 candidates"):
        discover_layout(root)
    correction = discover_layout(root, selection=Selection(frozenset({"segmentations"}))).corrected
    assert correction is not None
    assert correction.panel is None


def test_competing_parameters_require_one_coherent_family(tmp_path: Path) -> None:
    root = _run(tmp_path, "qc/params.yml")
    with pytest.raises(ReaderFormatError, match="params") as caught:
        discover_layout(root)
    assert sum("mcmicro" in note and str(root) in note for note in caught.value.__notes__) == 1
    registration = discover_layout(root, pipeline="nf_core").registration
    assert registration is not None
    assert registration.panel_format == "prelude"
    (root / "pipeline_info/params_2.json").touch()
    with pytest.raises(ReaderFormatError, match="params_2"):
        discover_layout(root, pipeline="nf_core")


def test_mcquant_uses_first_dot_of_mask_name_for_all_methods(tmp_path: Path) -> None:
    root = _run(
        tmp_path,
        "registration/ashlar/S.2.ome.tif",
        "segmentation/deepcell_mesmer/S.2_mask.tif",
        "quantification/mcquant/mesmer/S.2_S.csv",
    )
    selection = Selection(frozenset({"table"}), dataset_id="S.2")
    layout = discover_layout(root, selection=selection)
    assert isinstance(layout.sources, WholeSlide)
    (mask,) = layout.sources.masks
    assert mask.csv == root / "quantification/mcquant/mesmer/S.2_S.csv"
    assert mask.key == "mesmer_nucleus_labels"
    retained = root / "quantification/mcquant/mesmer/S.2_S.2_mask.csv"
    retained.touch()
    with pytest.raises(ReaderFormatError, match="2 candidates") as caught:
        discover_layout(root, selection=selection)
    assert retained.name in str(caught.value)
    mask.csv.unlink()
    assert discover_layout(root, selection=selection).sources.masks[0].csv == retained
