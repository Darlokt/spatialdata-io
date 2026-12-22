"""Deterministic MCMICRO discovery, pairing, and element-name collision rules."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.mcmicro._layout import Microarray, Selection, WholeSlide, discover_layout

if TYPE_CHECKING:
    from pathlib import Path


def _touch(root: Path, *relative: str) -> None:
    for name in relative:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")


def _wsi(root: Path, *extra: str) -> Path:
    (root / "qc").mkdir(parents=True)
    (root / "qc" / "params.yml").write_text("workflow:\n  tma: false\n", encoding="utf-8")
    _touch(root, "markers.csv", "registration/slide_1.ome.tif", *extra)
    return root


def _tma(root: Path, *extra: str) -> Path:
    (root / "qc").mkdir(parents=True)
    (root / "qc" / "params.yml").write_text("workflow:\n  tma: true\n", encoding="utf-8")
    _touch(
        root,
        "markers.csv",
        "registration/map.ome.tif",
        "dearray/10.ome.tif",
        "dearray/2.ome.tif",
        "dearray/masks/10_mask.tif",
        "dearray/masks/2_mask.tif",
        *extra,
    )
    return root


class TestWsiDiscovery:
    @pytest.mark.parametrize("directory", ["segmentation", "quantification"])
    def test_optional_directory_cannot_escape_when_empty(self, tmp_path: Path, directory: str) -> None:
        root = _wsi(tmp_path / "run")
        external = tmp_path / "external"
        external.mkdir()
        (root / directory).symlink_to(external, target_is_directory=True)
        with pytest.raises(ReaderFormatError) as caught:
            discover_layout(root)
        assert sum("mcmicro layout" in note for note in caught.value.__notes__) == 1
        assert any(str(root / directory) in note for note in caught.value.__notes__)

    @pytest.mark.parametrize("directory", ["segmentation", "quantification"])
    def test_in_root_optional_directory_symlink(self, tmp_path: Path, directory: str) -> None:
        root = _wsi(tmp_path)
        target = root / "output"
        target.mkdir()
        (root / directory).symlink_to(target, target_is_directory=True)
        layout = discover_layout(root)
        assert layout.sources == WholeSlide(())

    @pytest.mark.parametrize("directory", ["segmentation", "quantification"])
    def test_optional_directory_wrong_kind(self, tmp_path: Path, directory: str) -> None:
        root = _wsi(tmp_path)
        selected = root / directory
        selected.write_text("not a directory", encoding="utf-8")
        with pytest.raises(NotADirectoryError) as caught:
            discover_layout(root)
        assert caught.value.filename == str(selected)

    @pytest.mark.parametrize("directory", ["segmentation", "quantification"])
    def test_optional_dangling_symlink_is_not_absence(self, tmp_path: Path, directory: str) -> None:
        root = _wsi(tmp_path)
        selected = root / directory
        selected.symlink_to(root / "missing", target_is_directory=True)
        with pytest.raises(FileNotFoundError) as caught:
            discover_layout(root)
        assert caught.value.filename == str(selected)

    @pytest.mark.parametrize(
        "artifact", ["segmentation/unmicst-slide_1/cell.ome.tif", "quantification/slide_1--unmicst_cell.csv"]
    )
    def test_selected_artifact_cannot_escape(self, tmp_path: Path, artifact: str) -> None:
        root = _wsi(
            tmp_path / "run", "segmentation/unmicst-slide_1/cell.ome.tif", "quantification/slide_1--unmicst_cell.csv"
        )
        external = tmp_path / "external"
        external.write_bytes(b"")
        selected = root / artifact
        selected.unlink()
        selected.symlink_to(external)
        with pytest.raises(ReaderFormatError) as caught:
            discover_layout(root)
        assert "contain" in str(caught.value)

    @pytest.mark.parametrize("name", ["slide.ome.tiff", "slide.tif", "slide.btf"])
    def test_registered_image_id_strips_ome_suffix(self, tmp_path: Path, name: str) -> None:
        root = _wsi(tmp_path)
        (root / "registration" / "slide_1.ome.tif").rename(root / "registration" / name)
        layout = discover_layout(root)
        assert isinstance(layout.sources, WholeSlide)
        assert layout.sample == "slide"

    def test_selected_owner_preserves_id_and_ignores_diagnostics(self, tmp_path: Path) -> None:
        sample = "S.2-a_1"
        root = _wsi(
            tmp_path,
            f"registration/{sample}.ome.tif",
            f"segmentation/unmicst-{sample}/cell.ome.tif",
            f"segmentation/unmicst-{sample}/spots.ome.tif",
            f"segmentation/unmicst-{sample}/punctaChan1Outlines.ome.tif",
            f"segmentation/unmicst-{sample}/puncta.csv",
            f"segmentation/cellpose-{sample}/{sample}.ome_cp_masks.tif",
            f"quantification/{sample}--unmicst_cell.csv",
            f"quantification/{sample}--cellpose_S.csv",
            "segmentation/unmicst-slide_1/unknown.tif",
            "quantification/slide_1--abc.csv",
        )
        with pytest.raises(ReaderFormatError, match="dataset_id"):
            discover_layout(root)
        layout = discover_layout(root, selection=Selection(dataset_id=sample))
        assert layout.sample == sample
        assert isinstance(layout.sources, WholeSlide)
        assert [(mask.key, mask.csv.name if mask.csv else None) for mask in layout.sources.masks] == [
            ("cellpose_instance_labels", f"{sample}--cellpose_S.csv"),
            ("unmicst_cell_labels", f"{sample}--unmicst_cell.csv"),
        ]

    @pytest.mark.parametrize(
        ("extra", "match"),
        [
            (("segmentation/slide_1/cell.ome.tif",), "<method>"),
            (("segmentation/a-other/cell.tif",), "registered image"),
            (("segmentation/a-slide_1/wrong.tif",), "instance mask"),
            (("segmentation/mccellpose-slide_1/nucleusRing.tif",), "instance mask"),
            (("segmentation/a-slide_1/cell.tif", "segmentation/A-slide_1/cell.tif"), "colliding keys"),
            (("quantification/slide_1--seg_nuclei.csv",), "orphan"),
            (("registration/slide_1.tiff",), "registered IDs"),
        ],
    )
    def test_ambiguous_or_unpaired(self, tmp_path: Path, extra: tuple[str, ...], match: str) -> None:
        with pytest.raises(ReaderFormatError, match=match):
            discover_layout(_wsi(tmp_path, *extra))

    def test_mccellpose_nucleus_is_a_distinct_product(self, tmp_path: Path) -> None:
        root = _wsi(tmp_path, "segmentation/mccellpose-slide_1/nucleus.ome.tif")
        (mask,) = discover_layout(root).sources.masks
        assert (mask.key, mask.compartment) == ("mccellpose_nucleus_labels", "nucleus")

    def test_unselected_outputs_never_resolved(self, tmp_path: Path) -> None:
        root = _wsi(tmp_path / "run")
        (root / "segmentation").symlink_to(tmp_path, target_is_directory=True)
        (root / "quantification").touch()
        panel = tmp_path / "panel.csv"
        panel.touch()
        layout = discover_layout(root, selection=Selection(frozenset({"registered_image"})), markers_file=panel)
        assert layout.registration is not None
        assert layout.registration.panel == panel
        assert layout.sources == WholeSlide(())

    def test_unsupported_correction_is_local(self, tmp_path: Path) -> None:
        root = _wsi(tmp_path)
        (root / "qc/params.yml").write_text("workflow: {tma: false, background: true, background-method: rolling-ball}")
        with pytest.raises(ReaderFormatError, match="rolling-ball"):
            discover_layout(root)
        assert discover_layout(root, selection=Selection(frozenset({"registered_image"}))).corrected is None


class TestTmaDiscovery:
    def test_numbered_owners_and_filter_matrix(self, tmp_path: Path) -> None:
        root = _tma(
            tmp_path,
            "dearray/TMA_MAP.tif",
            "dearray/Coremask.tif",
            "dearray/centroidsY-X.txt",
            "segmentation/a-2/cell.tif",
            "segmentation/a-10/cell.tif",
            "segmentation/b-10/cell.tif",
            "quantification/10--a_cell.csv",
            "quantification/2--a_cell.csv",
        )
        sources = discover_layout(root).sources
        assert isinstance(sources, Microarray)
        assert [number for number, _ in sources.cores] == [2, 10]
        assert [mask.key for mask in sources.masks] == [
            "core_2_a_cell_labels",
            "core_10_a_cell_labels",
            "core_10_b_cell_labels",
        ]
        selected = Selection(frozenset({"segmentations"}), cores=(10, 2), methods=("a", "b"))
        with pytest.raises(ReaderFormatError, match="2, 'b'"):
            discover_layout(root, selection=selected)
        selected = Selection(frozenset({"table"}), methods=("a",))
        sources = discover_layout(root, selection=selected).sources
        assert isinstance(sources, Microarray)
        assert [(mask.core, mask.method) for mask in sources.masks] == [(2, "a"), (10, "a")]
        assert not sources.tissue

    def test_independent_tissue_masks(self, tmp_path: Path) -> None:
        root = _tma(tmp_path)
        (root / "dearray/2.ome.tif").unlink()
        (root / "markers.csv").unlink()
        with pytest.raises(ReaderFormatError, match="matching"):
            discover_layout(root)
        layout = discover_layout(root, selection=Selection(frozenset({"tissue_masks"}), cores=(2,)))
        assert isinstance(layout.sources, Microarray)
        assert not layout.sources.cores
        assert layout.registration is None
        assert layout.sources.tissue[0][0] == 2

    def test_ambiguous_multi_sample_core_ownership(self, tmp_path: Path) -> None:
        root = _tma(tmp_path, "registration/map2.tif")
        with pytest.raises(ReaderFormatError, match="ownership"):
            discover_layout(root, selection=Selection(dataset_id="map"))

    @pytest.mark.parametrize("name", ["01.ome.tif", "0.ome.tif", "-1.ome.tif", "3.tif", "masks/2.ome.tif"])
    def test_bad_number_or_suffix(self, tmp_path: Path, name: str) -> None:
        root = _tma(tmp_path, f"dearray/{name}")
        with pytest.raises(ReaderFormatError, match="numbered") as error:
            discover_layout(root)
        assert (root / "dearray" / name).name in str(error.value)

    def test_absent_core(self, tmp_path: Path) -> None:
        root = _tma(tmp_path)
        with pytest.raises(ReaderFormatError, match="including"):
            discover_layout(root, selection=Selection(cores=(3,)))


def test_table_only_refuses_duplicate_tokens(tmp_path: Path) -> None:
    root = _wsi(
        tmp_path,
        "segmentation/unmicst-slide_1/cell.tif",
        "segmentation/unmicst-slide_1/cell.ome.tif",
        "quantification/slide_1--unmicst_cell.csv",
    )
    with pytest.raises(ReaderFormatError, match="multiple matching"):
        discover_layout(root, selection=Selection(frozenset({"table"})))


def test_unsupported_core_request(tmp_path: Path) -> None:
    with pytest.raises(ReaderFormatError, match="whole-slide"):
        discover_layout(_wsi(tmp_path), selection=Selection(frozenset({"core_images"})))


def test_outline_diagnostic_does_not_hide_cellpose_mask(tmp_path: Path) -> None:
    root = _wsi(
        tmp_path,
        "registration/SlideOutlines.ome.tif",
        "segmentation/cellpose-SlideOutlines/SlideOutlines.ome_cp_masks.tif",
        "quantification/SlideOutlines--cellpose_SlideOutlines.csv",
    )
    sources = discover_layout(root, selection=Selection(dataset_id="SlideOutlines")).sources
    assert isinstance(sources, WholeSlide)
    assert [mask.key for mask in sources.masks] == ["cellpose_instance_labels"]
