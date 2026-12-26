"""SAW logical names, product ownership and selected discovery boundaries."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.stereoseq._layout import discover_layout
from tests.integration.readers.stereoseq._fixtures import write_cell_gef, write_dataset, write_square_gef

if TYPE_CHECKING:
    from pytest_mock import MockerFixture

    from spatialdata_io.readers._utils.paths.artifacts import PathPolicy
    from spatialdata_io.readers.stereoseq._layout import CountRole, Element, StereoseqLayout
    from tests.integration.readers.stereoseq._fixtures import Family


def _discover(
    root: Path,
    *elements: Element,
    dataset_id: str | None = None,
    files: tuple[Path, ...] = (),
    overrides: dict[CountRole, Path] | None = None,
    policy: PathPolicy = "strict",
) -> StereoseqLayout:
    return discover_layout(
        root,
        elements=frozenset(elements),
        dataset_id=dataset_id,
        bins=(1,) if "bins" in elements else (),
        overrides=overrides or {},
        analysis_files=files,
        borders=False,
        path_policy=policy,
    )


class TestDiscoverLayout:
    """Resolve logical names before following paths, including staged aliases."""

    @pytest.mark.parametrize("family", ["compact_numbered", "numbered", "outs", "flat"])
    def test_stain_order_preserves_chip_serial(self, tmp_path: Path, family: Family) -> None:
        fixture = write_dataset(tmp_path, family=family, products=("registered",), sample_id="chip_2.v1")
        image = next(fixture.image_directory.iterdir())
        target = image.rename(tmp_path / "storage.tif")
        image.symlink_to(target)
        layout = _discover(tmp_path, "registered_images")
        assert layout.dataset_id == "chip_2.v1"
        assert layout.images[0].file == target
        with pytest.raises(ReaderFormatError, match="registered_images"):
            _discover(tmp_path, "registered_images", dataset_id="chip")
        assert layout.images[0].name == ("registered_image" if family == "compact_numbered" else "HE_registered_image")

    def test_task_and_direct_outs_and_qualified_modalities(self, tmp_path: Path) -> None:
        f = write_dataset(tmp_path, family="outs", products=("cells", "square"))
        (f.square.parent / "chip.protein.cellbin.gef").touch()
        (f.square.parent / "sample.protein.tissue.gef").touch()
        (f.square.parent / "chip.raw.gef").touch()
        for root in (tmp_path, tmp_path / "outs"):
            layout = _discover(root, "bins", "cells")
            assert layout.square is not None
            assert layout.square.file == f.square
            assert layout.cells[0].file == f.cells
        (tmp_path / "051.cellcut").mkdir()
        with pytest.raises(ReaderFormatError, match="families"):
            _discover(tmp_path, "cells")

    def test_aliased_producer_directory_retains_its_role(self, tmp_path: Path) -> None:
        fixture = write_dataset(tmp_path, family="numbered", products=("square",))
        directory = fixture.square.parent
        target = directory.rename(tmp_path / "payload")
        directory.symlink_to(target, target_is_directory=True)
        layout = _discover(tmp_path, "bins")
        assert layout.square is not None
        assert layout.square.file == target / fixture.square.name

    def test_chip_and_count_ambiguity(self, tmp_path: Path) -> None:
        f = write_dataset(tmp_path, family="numbered", products=("square",))
        write_square_gef(f.square.with_name("second.tissue.gef"))
        with pytest.raises(ReaderFormatError, match="dataset_id"):
            _discover(tmp_path, "bins")
        assert _discover(tmp_path, "bins", dataset_id="sample").dataset_id == "sample"
        (f.square.parent / "sample.gef").touch()
        with pytest.raises(ReaderFormatError, match=r"sample\.tissue\.gef"):
            _discover(tmp_path, "bins", dataset_id="sample")

    def test_flat_count_requires_an_explicit_file(self, tmp_path: Path) -> None:
        write_cell_gef(tmp_path / "chip.cellbin.gef")
        with pytest.raises(FileNotFoundError):
            _discover(tmp_path, "cells")
        directory = tmp_path / "wrong.cellbin.gef"
        directory.mkdir()
        with pytest.raises(IsADirectoryError) as error:
            _discover(tmp_path, "cells", overrides={"cells": Path(directory.name)})
        assert Path(error.value.filename) == directory

    def test_explicit_inputs_need_no_directory_listing(self, tmp_path: Path, mocker: MockerFixture) -> None:
        root = tmp_path / "task"
        root.mkdir()
        square = write_square_gef(tmp_path / "chip.raw.gef")
        cells = write_cell_gef(root / "chip.cellbin.gef")
        mocker.patch.object(Path, "iterdir", side_effect=AssertionError("unexpected discovery"))
        layout = _discover(root, "cells", "bins", overrides={"bins": square, "cells": Path(cells.name)})
        assert layout.square is not None
        assert layout.square.file == square
        assert layout.cells[0].file == cells

    def test_raw_roles_require_distinct_matching_products(self, tmp_path: Path) -> None:
        original = write_cell_gef(tmp_path / "chip.cellbin.gef")
        adjusted = tmp_path / "chip.adjusted.cellbin.gef"
        adjusted.hardlink_to(original)
        with pytest.raises(ReaderFormatError, match="duplicate source"):
            _discover(tmp_path, "cells", "adjusted_cells", overrides={"cells": original, "adjusted_cells": adjusted})
        with pytest.raises(ReaderFormatError, match="suffix"):
            _discover(tmp_path, "cells", overrides={"cells": adjusted})
        with pytest.raises(ReaderFormatError, match="serial disagreement"):
            _discover(tmp_path, "cells", overrides={"cells": original}, dataset_id="other")

    def test_raster_calibration_requires_distinct_gefs(self, tmp_path: Path) -> None:
        fixture = write_dataset(tmp_path, family="outs", products=("cells", "registered"))
        fixture.adjusted_cells.hardlink_to(fixture.cells)
        with pytest.raises(ReaderFormatError, match="duplicate source"):
            _discover(tmp_path, "registered_images")

    def test_logical_analysis_names_survive_symlinks(self, tmp_path: Path) -> None:
        stored = tmp_path / "data"
        stored.touch()
        linked = tmp_path / "chip.2.bin50_0.50.spatial.cluster.h5ad"
        linked.symlink_to(stored)
        layout = _discover(tmp_path, "analyses", files=(linked,))
        analysis = layout.analyses[0]
        assert analysis.file.samefile(stored)
        assert (layout.dataset_id, analysis.population, analysis.clustering_resolution) == ("chip.2", 50, "0_50")
        alias = tmp_path / "chip.2.bin50_0.5.h5ad"
        alias.symlink_to(stored)
        with pytest.raises(ReaderFormatError, match="duplicate source"):
            _discover(tmp_path, "analyses", files=(linked, alias))

    @pytest.mark.parametrize(
        "filename",
        [
            "chip.h5ad",
            "chip.cellbin_nan.h5ad",
            "chip.protein.cellbin_1.h5ad",
            "chip.protein.adjusted.cell.cluster.h5ad",
            "chip.protein.bin50_1.spatial.cluster.h5ad",
        ],
    )
    def test_rejects_non_rna_or_unknown_analysis_names(self, tmp_path: Path, filename: str) -> None:
        path = tmp_path / filename
        path.touch()
        with pytest.raises(ReaderFormatError, match="H5AD"):
            _discover(tmp_path, "analyses", files=(path,))

    def test_named_images_resolve_all_stains_and_detect_collisions(self, tmp_path: Path) -> None:
        for name in ("chip_b_regist.tif", "chip_A_regist.tif", "other_HE_regist.tif"):
            (tmp_path / name).touch()
        layout = _discover(tmp_path, "registered_images", dataset_id="chip")
        assert [x.name for x in layout.images] == ["A_registered_image", "b_registered_image"]
        (tmp_path / "chip_B_regist.tif").touch()
        with pytest.raises(ReaderFormatError, match="duplicate image") as caught:
            _discover(tmp_path, "registered_images", dataset_id="chip")
        assert "chip_B_regist.tif" in str(caught.value)
        assert any("chip_b_regist.tif" in note for note in caught.value.__notes__)

    def test_masks_have_independent_sources(self, tmp_path: Path) -> None:
        target = tmp_path / "pixels.tif"
        target.touch()
        (tmp_path / "bin1_img_tissue_cut.tif").symlink_to(target)
        for policy in ("strict", "relaxed"):
            layout = _discover(tmp_path, "expression_tissue_mask", policy=policy)
            assert layout.images[0].name == "expression_tissue_mask"
            assert layout.images[0].file.samefile(target)
        with pytest.raises(ReaderFormatError, match="tissue_masks"):
            _discover(tmp_path, "tissue_masks")
        (tmp_path / "chip_mask_edm_dis_5.tif").touch()
        with pytest.raises(ReaderFormatError, match="stain"):
            _discover(tmp_path, "distance_masks")

    def test_reconcile_selected_grids_before_count_reads(self, tmp_path: Path, mocker: MockerFixture) -> None:
        f = write_dataset(tmp_path, family="outs", products=("square", "cells", "registered"))
        with h5py.File(f.cells, "r+") as data:
            data.attrs["resolution"] = 715
        mocker.patch.object(h5py.Dataset, "__getitem__", side_effect=AssertionError("unexpected payload"))
        with pytest.raises(ReaderFormatError, match="pitch") as caught:
            _discover(tmp_path, "bins", "cells")
        assert f.square.name in str(caught.value)
        assert any(f.cells.name in note for note in caught.value.__notes__)
        with pytest.raises(ReaderFormatError, match="pitch"):
            _discover(tmp_path, "registered_images")

    def test_only_the_modality_next_to_the_analysis_suffix_is_reserved(self, tmp_path: Path) -> None:
        path = tmp_path / "chip.protein.cellbin_v2.cellbin_0.5.h5ad"
        path.touch()
        assert _discover(tmp_path, "analyses", files=(path,)).dataset_id == "chip.protein.cellbin_v2"

    @pytest.mark.parametrize("filename", ["chip__mask_edm_dis_5.tif", "_HE_mask_edm_dis_5.tif"])
    def test_distance_masks_need_both_serial_and_stain(self, tmp_path: Path, filename: str) -> None:
        (tmp_path / filename).touch()
        with pytest.raises(ReaderFormatError, match=r"stain|serial") as caught:
            _discover(tmp_path, "distance_masks")
        assert any(filename in note for note in caught.value.__notes__)

    def test_numbered_directories_contribute_only_their_own_products(self, tmp_path: Path) -> None:
        fixture = write_dataset(tmp_path, family="numbered", products=("cells", "registered"))
        (fixture.cells.parent / "HE_other_regist.tif").touch()
        (fixture.image_directory / "other.cellbin.gef").touch()
        layout = _discover(tmp_path, "cells", "registered_images")
        assert layout.dataset_id == "sample"
        assert [image.name for image in layout.images] == ["HE_registered_image"]

    def test_raw_counts_identify_unnamed_images_without_calibrating_them(self, tmp_path: Path) -> None:
        fixture = write_dataset(tmp_path, family="outs", products=("expression",))
        fixture.square.parent.mkdir()
        (fixture.square.parent / "sample.raw.gef").touch()
        layout = _discover(tmp_path, "expression_image")
        assert layout.dataset_id == "sample"
        assert layout.pitch is None
        (fixture.square.parent / "second.raw.gef").touch()
        with pytest.raises(ReaderFormatError, match="unnamed"):
            _discover(tmp_path, "expression_image", dataset_id="sample")

    def test_explicit_square_rejects_unknown_qualifiers(self, tmp_path: Path) -> None:
        path = write_square_gef(tmp_path / "chip.region.unknown.gef")
        with pytest.raises(ReaderFormatError, match="qualifier") as caught:
            _discover(tmp_path, "bins", overrides={"bins": path}, dataset_id="chip")
        assert any(path.name in note for note in caught.value.__notes__)
