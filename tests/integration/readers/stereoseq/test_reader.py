"""SAW products, calibration and source identities through the public reader."""

from __future__ import annotations

from typing import TYPE_CHECKING

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import tifffile
from dask.callbacks import Callback
from numpy.testing import assert_array_equal
from scipy.sparse import csr_array, csr_matrix, sparray, spmatrix
from spatialdata import SpatialData, concatenate, join_spatialelement_table
from spatialdata.transformations import Identity, Scale, get_transformation
from xarray import DataArray, DataTree

from spatialdata_io import __version__
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.stereoseq import stereoseq
from tests._assertions import json_object, numeric_array, require_csr
from tests.integration._coordinates import before_and_after, check_grid, check_mapping
from tests.integration._elements import check_all_products
from tests.integration.readers.stereoseq._fixtures import (
    Family,
    Profile,
    write_analysis,
    write_cell_gef,
    write_dataset,
    write_numeric_gef,
    write_square_gef,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal

    from pytest_mock import MockerFixture

    from tests.integration._docstrings import RunDocstring


def _counts(table: ad.AnnData, *, layer: str | None = None) -> csr_array:
    value = table.X if layer is None else table.layers[layer]
    return require_csr(value)


class TestStereoseq:
    """Check supported compositions against explicit source values and identities."""

    def test_selects_distinct_stored_resolutions(self, tmp_path: Path) -> None:
        f = write_dataset(tmp_path, family="outs", products=("square",))
        result = stereoseq(f.root, elements=("bins",), bin_sizes=(50, 1))
        assert list(result.tables) == ["bin_1_table", "bin_50_table"]
        for size, x, count, exon in [(1, 5, 6, 3), (50, 50, 15, 7)]:
            table = result.tables[f"bin_{size}_table"]
            assert isinstance(table.X, csr_array)
            assert_array_equal(table.X.data, [count, 3])
            assert_array_equal(_counts(table, layer="exon").data, [exon, 1])
            assert table.obsm["spatial_grid"][0, 0] == x
        with h5py.File(f.square, "r+") as data:
            del data["geneExp/bin50"]
            data["geneExp/bin50"] = data["geneExp/bin1"]
        with pytest.raises(ReaderFormatError, match="alias"):
            stereoseq(f.root, elements=("bins",), bin_sizes="all")

    def test_unnamed_raster_cannot_borrow_a_selected_pitch(self, tmp_path: Path) -> None:
        f = write_dataset(
            tmp_path, family="outs", sample_id="A", products=("cells", "expression", "expression_tissue_cut")
        )
        other = write_cell_gef(f.cells.with_name("B.cellbin.gef"))
        with h5py.File(other, "r+") as data:
            data.attrs["resolution"] = 715
        with pytest.raises(ReaderFormatError, match="unnamed"):
            stereoseq(tmp_path, dataset_id="B", elements=("cells", "expression_image", "expression_tissue_mask"))

    def test_dotted_serial_requires_evidence_to_shorten(self, tmp_path: Path) -> None:
        path = write_square_gef(tmp_path / "chip.v2.gef")
        with pytest.raises(ReaderFormatError, match="serial"):
            stereoseq(tmp_path, elements=("bins",), dataset_id="chip", bin_sizes=(1,), square_counts_file=path)

    def test_only_matched_centroids_must_be_unambiguous(self, tmp_path: Path) -> None:
        f = write_dataset(tmp_path, family="outs", products=("cells", "analysis"))
        with h5py.File(f.cells, "r+") as data:
            group = data["cellBin"]
            cells = group["cell"][:]
            extra = cells[1:].copy()
            extra["id"], extra["offset"], extra["geneCount"], extra["expCount"] = 300, 2, 0, 0
            del group["cell"], group["cellExon"]
            group["cell"] = np.concatenate((cells, extra))
            group["cellExon"] = np.array([5, 6, 0], dtype=np.uint32)
        table = ad.read_h5ad(f.analysis)[:1].copy()
        assert isinstance(table.obs, pd.DataFrame)
        del table.obs["id"]
        table.write_h5ad(f.analysis)
        result = stereoseq(tmp_path, elements=("cells", "analyses"), analysis_files=(f.analysis,))
        assert_array_equal(result.tables["cell_analysis_r0_5_table"].obsm["spatial_grid"], [[10, 20]])

    def test_bin1_counts_skip_unselected_image_directory(self, tmp_path: Path, mocker: MockerFixture) -> None:
        fixture = write_dataset(tmp_path, family="outs", products=("square",))
        fixture.image_directory.write_text("unselected artifact", encoding="utf-8")
        listing = mocker.spy(type(tmp_path), "iterdir")
        result = stereoseq(fixture.root, elements=("bins",), bin_sizes=(1,))
        visited = [call.args[0] for call in listing.call_args_list]
        assert fixture.image_directory not in visited
        assert visited.count(fixture.square.parent) == 1
        assert not result.images
        assert not result.labels
        table = result.tables["bin_1_table"]
        assert table.var_names.tolist() == ["z", "a"]
        assert_array_equal(_counts(table).data, [6, 3])
        assert_array_equal(table.obsm["spatial_grid"], [[5, 6], [1, 2]])

    def test_selected_count_population_ignores_other_samples_in_shared_directory(self, tmp_path: Path) -> None:
        fixture = write_dataset(tmp_path, family="outs", products=("square", "cells", "adjusted_cells"))
        fixture.cells.rename(fixture.cells.with_name("other.cellbin.gef"))
        fixture.adjusted_cells.rename(fixture.adjusted_cells.with_name("adjusted.adjusted.cellbin.gef"))
        (fixture.square.parent / "third.raw.gef").touch()

        result = stereoseq(fixture.root, elements=("bins",), bin_sizes=(1,))

        assert list(result.tables) == ["bin_1_table"]
        assert_array_equal(_counts(result.tables["bin_1_table"]).data, [6, 3])
        assert list(stereoseq(fixture.root).tables) == ["cell_table"]
        assert list(stereoseq(fixture.root, elements=("adjusted_cells",)).tables) == ["adjusted_cell_table"]
        with pytest.raises(ReaderFormatError, match="dataset_id"):
            stereoseq(fixture.root, elements=("bins", "cells"), bin_sizes=(1,))

    def test_square_bins_concatenate_with_signed_ids(self, tmp_path: Path) -> None:
        fixture = write_dataset(tmp_path, products=("square",))
        first = stereoseq(fixture.root, elements=("bins",), bin_sizes=(50,))
        second = stereoseq(fixture.root, elements=("bins",), bin_sizes=(50,))
        second_obs = second.tables["bin_50_table"].obs
        assert isinstance(second_obs, pd.DataFrame)
        second_obs["instance_id"] = second_obs["instance_id"].astype(np.int64)

        result = concatenate({"first": first, "second": second}, concatenate_tables=True)
        ids = result.tables["bin_50_table"].obs["instance_id"]
        assert ids.dtype == np.int64
        assert ids.tolist() == [0, 1, 0, 1]

    def test_gef_does_not_follow_external_group_links(self, tmp_path: Path) -> None:
        root = tmp_path / "dataset"
        fixture = write_dataset(root, products=("square",))
        other = fixture.square.rename(tmp_path / "other.gef")
        with h5py.File(fixture.square, "w") as handle:
            handle["geneExp"] = h5py.ExternalLink(other, "/geneExp")

        with pytest.raises(ReaderFormatError, match="local HDF5"):
            stereoseq(fixture.root, elements=("bins",), bin_sizes=(50,))

    def test_image_only_ambiguous_calibration_companion_fails(self, tmp_path: Path) -> None:
        fixture = write_dataset(tmp_path, family="outs", products=("square", "registered"))
        fixture.square.with_name("sample.gef").write_bytes(fixture.square.read_bytes())
        with pytest.raises(ReaderFormatError, match="image calibration"):
            stereoseq(fixture.root, elements=("registered_images",))

    def test_duplicate_numeric_bin_names_fail_for_counts_and_calibration(self, tmp_path: Path) -> None:
        fixture = write_dataset(tmp_path, family="outs", products=("square", "registered"))
        with h5py.File(fixture.square, "r+") as handle:
            handle["geneExp/bin01"] = handle["geneExp/bin1"]

        with pytest.raises(ReaderFormatError, match="unique numeric bin names"):
            stereoseq(fixture.root, elements=("bins",), bin_sizes=(1,))
        with pytest.raises(ReaderFormatError, match="unique numeric bin names"):
            stereoseq(fixture.root, elements=("registered_images",))

    def test_non_native_exact_counts_and_categories_roundtrip(self, tmp_path: Path) -> None:
        fixture = write_dataset(tmp_path / "source", family="outs", products=("square", "cells"))
        write_numeric_gef(fixture.square, kind="square", byteorder=">", wide=True)
        write_numeric_gef(fixture.cells, kind="cell", byteorder=">", wide=True)
        result = stereoseq(fixture.root, elements=("bins", "cells"), bin_sizes=(1,))
        destination = tmp_path / "result.zarr"
        result.write(destination)
        restored = SpatialData.read(destination)
        for name, expected in result.tables.items():
            actual = restored.tables[name]
            for slot in (None, "exon"):
                source = _counts(expected, layer=slot)
                # AnnData's disk reader currently restores CSR matrices.
                target = actual.X if slot is None else actual.layers[slot]
                assert isinstance(target, csr_array | csr_matrix)
                assert source.dtype == target.dtype == np.dtype(np.float64)
                for source_array, target_array in (
                    (source.data, target.data),
                    (source.indices, target.indices),
                    (source.indptr, target.indptr),
                ):
                    assert_array_equal(source_array, target_array)
            assert actual.obs["instance_id"].tolist() == expected.obs["instance_id"].tolist()
        assert restored.tables["cell_table"].obs["cellTypeID"].tolist() == [2**64 - 1, 0]

    def test_polygon_drop_retains_exact_float64_count_and_exon_extremes(self, tmp_path: Path) -> None:
        fixture = write_dataset(tmp_path, products=("cells",), invalid_cell_ids=(200,))
        maximum = 2**53
        with h5py.File(fixture.cells, "r+") as handle:
            group = handle["cellBin"]
            del group["cellExp"]
            group["cellExp"] = np.array([(0, 11), (1, maximum)], dtype=[("geneID", "u4"), ("count", "u8")])
            del group["cellExpExon"]
            group["cellExpExon"] = np.array([5, maximum - 2048], dtype=np.uint64)

        result = stereoseq(fixture.root, cell_geometry="polygon", invalid_geometries="drop")

        table = result.tables["cell_table"]
        assert_array_equal(_counts(table).data, np.array([maximum], dtype=np.uint64))
        assert_array_equal(_counts(table, layer="exon").data, np.array([maximum - 2048], dtype=np.uint64))
        assert table.obs_names.tolist() == ["100"]

    @pytest.mark.parametrize("with_exon", [False, True])
    @pytest.mark.parametrize("retain_wide", [False, True])
    def test_polygon_drop_selects_retained_count_family_dtype(
        self, tmp_path: Path, *, with_exon: bool, retain_wide: bool
    ) -> None:
        fixture = write_dataset(tmp_path, products=("cells",), invalid_cell_ids=(200,))
        first, second = (11, 2**24 + 1) if retain_wide else (2**24 + 1, 22)
        with h5py.File(fixture.cells, "r+") as handle:
            group = handle["cellBin"]
            del group["cellExp"]
            group["cellExp"] = np.array([(0, first), (1, second)], dtype=[("geneID", "u4"), ("count", "u4")])
            if not with_exon:
                del group["cellExpExon"]
        result = stereoseq(fixture.root, cell_geometry="polygon", invalid_geometries="drop")
        table = result.tables["cell_table"]
        assert _counts(table).dtype == np.dtype(np.float64 if retain_wide else np.float32)
        assert_array_equal(_counts(table).data, [second])
        assert table.obs_names.tolist() == ["100"]
        assert table.obs["instance_id"].tolist() == [100]
        if with_exon:
            assert _counts(table, layer="exon").dtype == _counts(table).dtype
            assert_array_equal(_counts(table, layer="exon").data, [6])

    @pytest.mark.parametrize("retain_wide", [False, True])
    def test_polygon_drop_selects_dtype_from_retained_exons(self, tmp_path: Path, *, retain_wide: bool) -> None:
        fixture = write_dataset(tmp_path, products=("cells",), invalid_cell_ids=(200,))
        first, second = (5, 2**24 + 1) if retain_wide else (2**24 + 1, 6)
        with h5py.File(fixture.cells, "r+") as handle:
            del handle["cellBin/cellExpExon"]
            handle["cellBin/cellExpExon"] = np.array([first, second], dtype=np.uint32)
        result = stereoseq(fixture.root, cell_geometry="polygon", invalid_geometries="drop")
        table = result.tables["cell_table"]
        assert (
            _counts(table).dtype
            == _counts(table, layer="exon").dtype
            == np.dtype(np.float64 if retain_wide else np.float32)
        )
        assert_array_equal(_counts(table).data, [22])
        assert_array_equal(_counts(table, layer="exon").data, [second])

    def test_polygon_drop_preserves_independent_populations_and_sparse_layers(self, tmp_path: Path) -> None:
        fixture = write_dataset(
            tmp_path,
            family="outs",
            products=("cells", "adjusted_cells"),
            invalid_cell_ids=(200,),
            invalid_adjusted_cell_ids=(100,),
        )

        result = stereoseq(
            fixture.root,
            elements=("cells", "adjusted_cells"),
            cell_geometry="polygon",
            invalid_geometries="drop",
        )

        for name, identifier, count, exon in (("cell", 100, 22, 6), ("adjusted_cell", 200, 11, 5)):
            table = result.tables[f"{name}_table"]
            shapes = result.shapes[f"{name}_boundaries"]
            assert table.obs_names.tolist() == [str(identifier)]
            assert shapes.index.tolist() == [identifier]
            assert_array_equal(_counts(table).data, [count])
            assert_array_equal(_counts(table, layer="exon").data, [exon])
            assert _counts(table).dtype == np.float32
            assert table.obs["instance_id"].tolist() == [identifier]

    def test_registered_image_and_mask_centres_match_square_sites(self, tmp_path: Path) -> None:
        fixture = write_dataset(tmp_path, family="outs", products=("square", "registered"))
        with h5py.File(fixture.square, "r+") as handle:
            handle["geneExp/bin1/expression"].attrs.update(minX=7, minY=9)
        mask = np.zeros((16, 24), dtype=np.uint8)
        mask[6, 5], mask[2, 1] = 11, 33
        tifffile.imwrite(fixture.image_directory / f"{fixture.sample_id}_HE_mask.tif", mask)

        result = stereoseq(
            fixture.root, elements=("bins", "registered_images", "cell_masks"), bin_sizes=(1,), scale_factors=()
        )
        image = result.images["HE_registered_image"]
        labels = result.labels["HE_cell_mask"]
        assert isinstance(image, DataArray)
        assert isinstance(labels, DataArray)
        table = result.tables["bin_1_table"]
        assert_array_equal(table.obsm["spatial_grid"], [[5, 6], [1, 2]])
        positions = numeric_array(table.obsm["spatial"])
        assert_array_equal(positions, [[2.5, 3], [0.5, 1]])
        points = result.points["bin_1_points"]
        assert get_transformation(points, get_all=True) == {"global": Scale([0.5, 0.5], axes=("x", "y"))}
        assert_array_equal(points.compute()[["x", "y"]], [[5, 6], [1, 2]])

        # GEF minX and minY identify the crop. Site (0, 0) remains the local first centre.
        for data in before_and_after(result, tmp_path / "sites.zarr"):
            np.testing.assert_equal(data.tables["bin_1_table"].uns["stereoseq"], {"origin": [7, 9], "resolution": 500})
            for raster in (data.images["HE_registered_image"], data.labels["HE_cell_mask"]):
                check_grid(raster, "global", first=(0, 0), spacing=(0.5, 0.5))
            assert_array_equal(data.tables["bin_1_table"].obsm["spatial"], positions)
        assert image.data[0, 6, 5].compute() == 149
        assert labels.data[6, 5].compute() == 11
        assert image.data[0, 2, 1].compute() == 49
        assert labels.data[2, 1].compute() == 33

    @pytest.mark.parametrize("family", ["compact_numbered", "numbered", "outs"])
    @pytest.mark.parametrize("companion", ["square", "cells"])
    def test_image_only_calibration_reads_only_associated_gef_metadata(
        self, tmp_path: Path, mocker: MockerFixture, family: Family, companion: Literal["square", "cells"]
    ) -> None:
        fixture = write_dataset(tmp_path, family=family, products=(companion, "registered"))
        read = mocker.spy(h5py.Dataset, "__getitem__")
        result = stereoseq(fixture.root, elements=("registered_images",))

        read.assert_not_called()
        # The companion GEF only calibrates the images; no GEF product is read.
        metadata = json_object(result.attrs, "spatialdata_io")
        assert "format_version" not in metadata
        role = "bins" if companion == "square" else "cells"
        assert metadata["dataset"] == {
            "dataset_id": "sample",
            "source": {"calibration_gefs": {"populations": [role], "resolution_nm": 500}},
        }
        image = next(iter(result.images.values()))
        transformations = get_transformation(image, get_all=True)
        assert isinstance(transformations, dict)
        assert set(transformations) == {"global"}
        transform = get_transformation(image, to_coordinate_system="global")
        assert not isinstance(transform, dict)
        assert_array_equal(
            transform.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")),
            [[0.5, 0, -0.25], [0, 0.5, -0.25], [0, 0, 1]],
        )

    @pytest.mark.parametrize("with_companion", [False, True])
    def test_named_image_ignores_gef_for_another_sample(self, tmp_path: Path, *, with_companion: bool) -> None:
        fixture = write_dataset(
            tmp_path, family="outs", products=("registered", "square") if with_companion else ("registered",)
        )
        fixture.cells.parent.mkdir(exist_ok=True)
        (fixture.cells.parent / "other.cellbin.gef").write_bytes(b"unselected sample")

        if with_companion:
            result = stereoseq(fixture.root, elements=("registered_images",))
        else:
            with pytest.warns(UserWarning, match="stereoseq.*no matching GEF.*image_pixels"):
                result = stereoseq(fixture.root, elements=("registered_images",))

        image = result.images["HE_registered_image"]
        assert image.data[0, 6, 5].compute() == 149
        assert not result.tables
        if with_companion:
            transform = get_transformation(image, to_coordinate_system="global")
            assert not isinstance(transform, dict)
            assert_array_equal(
                transform.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")),
                [[0.5, 0, -0.25], [0, 0.5, -0.25], [0, 0, 1]],
            )
        else:
            assert json_object(result.attrs, "spatialdata_io")["dataset"] == {"dataset_id": "sample"}
            assert get_transformation(image, get_all=True) == {"image_pixels": Identity()}

    def test_unnamed_expression_uses_companions_from_one_chip(self, tmp_path: Path) -> None:
        fixture = write_dataset(
            tmp_path, family="outs", products=("cells", "adjusted_cells", "expression", "expression_tissue_cut")
        )
        for path in (fixture.cells, fixture.adjusted_cells):
            with h5py.File(path, "r+") as handle:
                handle.attrs["resolution"] = 715

        result = stereoseq(fixture.root, elements=("expression_image", "expression_tissue_mask"))

        for data in before_and_after(result, tmp_path / "calibrated.zarr"):
            assert json_object(data.attrs, "spatialdata_io")["dataset"] == {
                "dataset_id": "sample",
                "source": {"calibration_gefs": {"populations": ["cells", "adjusted_cells"], "resolution_nm": 715}},
            }
            for raster in (data.images["expression_image"], data.labels["expression_tissue_mask"]):
                check_grid(raster, "global", first=(0, 0), spacing=(0.715, 0.715))

    def test_anonymous_expression_image_has_no_chip_metadata(self, tmp_path: Path) -> None:
        write_dataset(tmp_path, family="flat", products=("expression",))
        with pytest.warns(UserWarning, match="image_pixels"):
            result = stereoseq(tmp_path, elements=("expression_image",))
        assert result.attrs == {"spatialdata_io": {"reader": "stereoseq", "package_version": __version__}}
        check_grid(result.images["expression_image"], "image_pixels", first=(0.5, 0.5), spacing=(1, 1))

    def test_saw7_cell_correction_distance_mask(self, tmp_path: Path) -> None:
        # A8/A9 place this cellCorrect output in 051.cellcut, not 04.register.
        path = tmp_path / "051.cellcut" / "HE_sample_mask_edm_dis_10.tif"
        path.parent.mkdir()
        pixels = np.arange(12, dtype=np.uint8).reshape(3, 4)
        tifffile.imwrite(path, pixels, metadata={"axes": "YX"})

        result = stereoseq(tmp_path, elements=("distance_masks",))

        assert set(result.labels) == {"HE_distance_mask_10"}
        assert result.labels["HE_distance_mask_10"].dims == ("y", "x")
        assert_array_equal(result.labels["HE_distance_mask_10"].data.compute(), pixels)
        assert result.images == result.tables == result.points == result.shapes == {}

    @pytest.mark.parametrize(
        ("family", "profile"),
        [
            ("compact_numbered", "name_only"),
            ("numbered", "id_and_name"),
            ("outs", "id_and_name"),
            ("flat", "name_only"),
        ],
    )
    def test_raw_selected_products(self, tmp_path: Path, family: Family, profile: Profile) -> None:
        fixture = write_dataset(
            tmp_path, family=family, profile=profile, products=("square", "cells", "adjusted_cells")
        )

        result = stereoseq(
            fixture.root,
            elements=("bins", "cells", "adjusted_cells"),
            bin_sizes=(50,),
            square_counts_file=fixture.square if family == "flat" else None,
            cell_counts_file=fixture.cells if family == "flat" else None,
            adjusted_cell_counts_file=fixture.adjusted_cells if family == "flat" else None,
        )
        assert set(result.images) == set()
        assert set(result.shapes) == set()
        assert set(result.tables) == {"bin_50_table", "cell_table", "adjusted_cell_table"}
        assert set(result.points) == {"bin_50_points", "cell_centroids", "adjusted_cell_centroids"}
        features = ["z", "a"] if profile == "name_only" else ["g_z", "g_a"]
        square = result.tables["bin_50_table"]
        assert square.var_names.tolist() == features
        assert _counts(square).dtype == np.float32
        assert_array_equal(_counts(square).toarray(), [[15, 0], [0, 3]])
        assert_array_equal(_counts(square, layer="exon").toarray(), [[7, 0], [0, 1]])
        assert_array_equal(result.points["bin_50_points"].compute()[["x", "y"]], [[50, 0], [1, 2]])
        for name, offset in (("cell", 0), ("adjusted_cell", 1)):
            table = result.tables[f"{name}_table"]
            assert table.var_names.tolist() == features
            assert table.obs_names.tolist() == ["200", "100"]
            assert _counts(table).dtype == np.float32
            assert_array_equal(_counts(table).toarray(), [[11, 0], [0, 22]])
            assert_array_equal(_counts(table, layer="exon").toarray(), [[5, 0], [0, 6]])
            assert_array_equal(
                result.points[f"{name}_centroids"].compute()[["x", "y"]], [[10 + offset, 20], [30 + offset, 40]]
            )
        for table in result.tables.values():
            assert _counts(table).has_canonical_format
            assert isinstance(table.X, sparray)
            assert not isinstance(table.X, spmatrix)
        assert json_object(result.attrs, "spatialdata_io")["format_version"] == (
            "gef-2" if profile == "name_only" else "gef-4"
        )

    @pytest.mark.parametrize("reordered", [False, True])
    def test_analysis_preserves_order_and_checks_identity(self, tmp_path: Path, *, reordered: bool) -> None:
        fixture = write_dataset(tmp_path, family="outs", profile="id_and_name", products=("cells", "analysis"))
        write_analysis(fixture.analysis, profile="id_and_name", reordered=reordered)
        source = ad.read_h5ad(fixture.analysis)

        result = stereoseq(fixture.root, elements=("cells", "analyses"), analysis_files=(fixture.analysis,))
        table = result.tables["cell_analysis_r0_5_table"]
        assert table.obs_names.tolist() == source.obs_names.tolist()
        assert table.var_names.tolist() == source.var_names.tolist()
        assert isinstance(source.X, csr_array | csr_matrix)
        assert_array_equal(_counts(table).toarray(), source.X.toarray())
        assert_array_equal(table.obsm["spatial_grid"], source.obsm["spatial"])
        assert_array_equal(table.obsm["X_pca"], source.obsm["X_pca"])
        assert_array_equal(table.obs["id"], source.obs["id"])
        assert table.obs["id"].dtype == source.obs["id"].dtype == np.uint32
        assert table.obs["instance_id"].tolist() == source.obs_names.tolist()
        points = result.points["cell_analysis_r0_5_points"].compute()
        assert_array_equal(points[["x", "y"]], source.obsm["spatial"])
        assert set(table.obs["instance_id"]) == set(points.index)
        assert isinstance(table.X, sparray)

    def test_analysis_only_needs_no_gef(self, tmp_path: Path) -> None:
        fixture = write_dataset(tmp_path, family="outs", profile="id_and_name", products=("analysis",))

        result = stereoseq(fixture.root, elements=("analyses",), analysis_files=(fixture.analysis,))
        assert set(result.tables) == {"cell_analysis_r0_5_table"}
        assert set(result.points) == {"cell_analysis_r0_5_points"}
        for data in before_and_after(result, tmp_path / "analysis.zarr"):
            metadata = json_object(data.attrs, "spatialdata_io")
            assert "format_version" not in metadata
            assert metadata["dataset"] == {"dataset_id": "sample"}
            table = data.tables["cell_analysis_r0_5_table"]
            assert table.uns["sn"]["sn"].tolist() == ["sample"]
            assert table.uns["resolution"] == 500
            assert table.uns["spatialdata_io_positions"]["coordinates"]["spatial"]["calibration"] == {
                "global": "H5AD uns/resolution = 500 nm per grid unit"
            }
            points = data.points["cell_analysis_r0_5_points"]
            xy = points.compute()[["x", "y"]].to_numpy()
            assert_array_equal(xy, table.obsm["spatial_grid"])
            check_mapping(get_transformation(points, "global"), xy, [[5, 10], [15, 20]])
            assert_array_equal(table.obsm["spatial"], [[5, 10], [15, 20]])

    def test_filtered_analysis_retains_its_independent_target(self, tmp_path: Path) -> None:
        fixture = write_dataset(tmp_path, family="outs", profile="id_and_name", products=("cells", "analysis"))
        subset = ad.read_h5ad(fixture.analysis)[[1], [1]].copy()
        subset.write_h5ad(fixture.analysis)

        result = stereoseq(fixture.root, elements=("cells", "analyses"), analysis_files=(fixture.analysis,))
        analysis = result.tables["cell_analysis_r0_5_table"]
        assert analysis.shape == (1, 1)
        assert_array_equal(_counts(analysis).toarray(), [[5]])
        assert analysis.var_names.tolist() == ["g_a"]
        assert analysis.obs["id"].tolist() == [100]
        assert result.tables["cell_table"].shape == (2, 2)
        assert set(analysis.obs["instance_id"]) == set(result.points["cell_analysis_r0_5_points"].compute().index)

    def test_adjusted_analysis_is_a_separate_population(self, tmp_path: Path) -> None:
        fixture = write_dataset(
            tmp_path, family="outs", profile="id_and_name", products=("adjusted_cells", "adjusted_analysis")
        )

        result = stereoseq(
            fixture.root, elements=("adjusted_cells", "analyses"), analysis_files=(fixture.adjusted_analysis,)
        )
        assert set(result.tables) == {"adjusted_cell_table", "adjusted_cell_analysis_r0_5_table"}
        analysis = result.tables["adjusted_cell_analysis_r0_5_table"]
        assert_array_equal(analysis.obsm["spatial_grid"], [[11, 20], [31, 40]])
        assert_array_equal(_counts(analysis).toarray(), [[1.25, 2.5], [3.75, 5]])

    @pytest.mark.parametrize(("historical", "repeated"), [(False, False), (True, False), (False, True)])
    def test_square_analysis_uses_explicit_native_bin_identity(
        self, tmp_path: Path, *, historical: bool, repeated: bool
    ) -> None:
        family: Family = "numbered" if historical else "outs"
        fixture = write_dataset(tmp_path, family=family, profile="id_and_name", products=("square",))
        relative = (
            "06.spatialcluster/sample.spatial.cluster.h5ad" if historical else "outs/analysis/sample.bin50_0.5.h5ad"
        )
        path = tmp_path / relative
        write_analysis(path, profile="id_and_name")
        analysis = ad.read_h5ad(path)
        positions = np.array([[50, 0], [50, 0] if repeated else [1, 2]], dtype=np.uint32)
        observations = analysis.obs
        assert isinstance(observations, pd.DataFrame)
        analysis.obs = observations.drop(columns=["id"])
        analysis.obs["x"] = positions[:, 0]
        analysis.obs["y"] = positions[:, 1]
        analysis.obs_names = ["a:50_0", "b:50_0"] if repeated else [str((int(x) << 32) | int(y)) for x, y in positions]
        analysis.obsm["spatial"] = positions
        analysis.uns["bin_type"] = "bins"
        analysis.uns["bin_size"] = 50
        analysis.write_h5ad(path)

        if repeated:
            with pytest.raises(ReaderFormatError, match="repeated square coordinates"):
                stereoseq(fixture.root, elements=("bins", "analyses"), bin_sizes=(50,), analysis_files=(path,))
            with pytest.raises(ReaderFormatError, match="repeated square coordinates"):
                stereoseq(fixture.root, elements=("analyses",), analysis_files=(path,))
            return

        result = stereoseq(fixture.root, elements=("bins", "analyses"), bin_sizes=(50,), analysis_files=(path,))
        name = "bin_50_analysis_table" if historical else "bin_50_analysis_r0_5_table"
        assert set(result.tables) == {"bin_50_table", name}
        assert_array_equal(_counts(result.tables[name]).toarray(), [[1.25, 2.5], [3.75, 5]])
        assert result.tables[name].obs["instance_id"].tolist() == analysis.obs_names.tolist()
        target = str(result.tables[name].obs["region"].iloc[0])
        assert result.points[target].compute().index.tolist() == analysis.obs_names.tolist()

    def test_centroid_mode_does_not_read_unselected_borders(self, tmp_path: Path) -> None:
        fixture = write_dataset(tmp_path, products=("cells",))
        with h5py.File(fixture.cells, "r+") as handle:
            del handle["cellBin/cellBorder"]

        result = stereoseq(fixture.root)
        assert result.tables["cell_table"].n_obs == 2
        with pytest.raises(ReaderFormatError):
            stereoseq(fixture.root, cell_geometry="polygon")

    def test_polygons_and_linkage(self, tmp_path: Path) -> None:
        fixture = write_dataset(tmp_path, products=("cells",))

        result = stereoseq(fixture.root, cell_geometry="polygon")
        shape = result.shapes["cell_boundaries"]
        assert shape.geometry.iloc[0].bounds == (9, 19, 11, 21)
        assert shape.geometry.iloc[1].bounds == (29, 39, 31, 41)
        assert get_transformation(shape) == Scale([0.5, 0.5], axes=("x", "y"))
        assert set(result.tables["cell_table"].obs["instance_id"]) == set(shape.index)

    def test_selected_empty_population_fails_linkage(self, tmp_path: Path) -> None:
        fixture = write_dataset(tmp_path, products=("square",), bins=(1,))
        with h5py.File(fixture.square, "r+") as handle:
            group = handle["geneExp/bin1"]
            features = group["gene"][:]
            features["offset"] = 0
            features["count"] = 0
            group["gene"][:] = features
            records = group["expression"]
            attributes = dict(records.attrs)
            empty = records[:0]
            del group["expression"]
            dataset = group.create_dataset("expression", data=empty)
            for name, value in attributes.items():
                dataset.attrs[name] = value
            del group["exon"]
            group["exon"] = np.empty(0, dtype=np.uint8)

        with pytest.raises(ReaderFormatError):
            stereoseq(fixture.root, elements=("bins",), bin_sizes=(1,))

    def test_requested_missing_bin_fails(self, tmp_path: Path) -> None:
        fixture = write_dataset(tmp_path, products=("square",), bins=(1,))

        with pytest.raises(ReaderFormatError, match="50"):
            stereoseq(fixture.root, elements=("bins",), bin_sizes=(50,))

    def test_all_bins_is_explicit(self, tmp_path: Path) -> None:
        fixture = write_dataset(tmp_path, products=("square",))

        result = stereoseq(fixture.root, elements=("bins",), bin_sizes="all")
        assert set(result.tables) == {"bin_1_table", "bin_50_table"}

    def test_sparse_round_trip(self, tmp_path: Path) -> None:
        fixture = write_dataset(tmp_path / "source", family="outs", profile="id_and_name", products=("square", "cells"))

        result = stereoseq(fixture.root, elements=("bins", "cells"), bin_sizes="all")
        destination = tmp_path / "result.zarr"
        result.write(destination)
        restored = SpatialData.read(destination)
        for name in result.tables:
            restored_matrix = restored.tables[name].X
            assert isinstance(restored_matrix, csr_array | csr_matrix)
            assert_array_equal(restored_matrix.toarray(), _counts(result.tables[name]).toarray())
            assert restored.tables[name].obs_names.tolist() == result.tables[name].obs_names.tolist()
            assert restored.tables[name].var_names.tolist() == result.tables[name].var_names.tolist()
            assert_array_equal(restored.tables[name].obs["instance_id"], result.tables[name].obs["instance_id"])
            dtype = np.int64 if name.startswith("bin") else np.uint64
            assert restored.tables[name].obs["instance_id"].dtype == dtype
            target = str(result.tables[name].obs["region"].iloc[0])
            restored_index = restored.points[target].compute().index
            assert restored_index.dtype == dtype
            assert_array_equal(restored_index, restored.tables[name].obs["instance_id"])
            _, joined = join_spatialelement_table(
                sdata=restored, spatial_element_names=[target], table_name=name, how="left", match_rows="left"
            )
            assert joined is not None
            assert_array_equal(joined.obs["instance_id"], restored_index)
            table_path = tmp_path / f"{name}.h5ad"
            result.tables[name].write_h5ad(table_path)
            h5ad = ad.read_h5ad(table_path)
            assert h5ad.obs["instance_id"].dtype == dtype
            assert_array_equal(h5ad.obs["instance_id"], result.tables[name].obs["instance_id"])

    @pytest.mark.parametrize(
        ("family", "profile"), [("compact_numbered", "name_only"), ("numbered", "id_and_name"), ("outs", "id_and_name")]
    )
    def test_roles_and_lazy_pixels(self, tmp_path: Path, family: Family, profile: Profile) -> None:
        fixture = write_dataset(
            tmp_path,
            family=family,
            profile=profile,
            products=("registered", "mask", "tissue_cut", "expression", "expression_tissue_cut"),
        )

        executed: list[object] = []

        def record(key: object, *_: object) -> None:
            executed.append(key)

        with Callback(posttask=record):
            result = stereoseq(
                fixture.root,
                elements=(
                    "registered_images",
                    "cell_masks",
                    "tissue_masks",
                    "expression_tissue_mask",
                    "expression_image",
                ),
            )
        assert executed == []
        stain = "" if family == "compact_numbered" else "HE_"
        assert set(result.images) == {f"{stain}registered_image", "expression_image"}
        assert set(result.labels) == {f"{stain}cell_mask", f"{stain}tissue_mask", "expression_tissue_mask"}
        assert not result.tables
        assert not result.points
        assert not result.shapes
        source = np.arange(16 * 24, dtype=np.uint16).reshape(16, 24)
        binary = (source % 3 == 0).astype(np.uint8)
        for image in result.images.values():
            assert image.dims == ("c", "y", "x")
            assert image.shape == (1, 16, 24)
            # Without any GEF or H5AD pitch, rasters keep a pixel frame and no `global`.
            assert get_transformation(image, get_all=True) == {"image_pixels": Identity()}
            with Callback(posttask=record):
                computed = image.data[:, 2:4, 5:8].compute()
            assert_array_equal(computed, source[None, 2:4, 5:8])
        for name, labels in result.labels.items():
            assert labels.dims == ("y", "x")
            assert labels.shape == (16, 24)
            assert get_transformation(labels, get_all=True) == {"image_pixels": Identity()}
            expected = source if name == f"{stain}tissue_mask" else binary
            assert labels.dtype == expected.dtype
            with Callback(posttask=record):
                computed = labels.data[2:4, 5:8].compute()
            assert_array_equal(computed, expected[2:4, 5:8])
        assert executed

    def test_scale_factors_apply_to_images_and_masks(self, tmp_path: Path) -> None:
        fixture = write_dataset(tmp_path, family="outs", profile="name_only", products=("registered", "mask"))

        result = stereoseq(
            fixture.root, elements=("registered_images", "cell_masks"), scale_factors=(2,), chunks=(1, 8, 8)
        )

        assert set(result.images) == {"HE_registered_image"}
        assert set(result.labels) == {"HE_cell_mask"}
        source = np.arange(16 * 24, dtype=np.uint16).reshape(16, 24)
        image = result.images["HE_registered_image"]
        assert isinstance(image, DataTree)
        assert list(image.children) == ["scale0", "scale1"]
        assert image["scale0"]["image"].data.chunksize == (1, 8, 8)
        assert_array_equal(image["scale0"]["image"].data.compute(), source[None])
        assert image["scale1"]["image"].shape == (1, 8, 12)

        mask = result.labels["HE_cell_mask"]
        assert isinstance(mask, DataTree)
        assert list(mask.children) == ["scale0", "scale1"]
        assert mask["scale0"]["image"].data.chunksize == (8, 8)
        assert_array_equal(mask["scale0"]["image"].data.compute(), (source % 3 == 0).astype(np.uint8))
        downsampled = mask["scale1"]["image"].data.compute()
        assert downsampled.shape == (8, 12)
        assert downsampled.dtype == np.uint8
        assert set(np.unique(downsampled).tolist()) == {0, 1}

        destination = tmp_path / "result.zarr"
        result.write(destination)
        reopened = SpatialData.read(destination)
        for data in (result, reopened):
            for raster in (data.images["HE_registered_image"], data.labels["HE_cell_mask"]):
                check_grid(raster, "image_pixels", first=(0.5, 0.5), spacing=(1, 1))
        restored = reopened.labels["HE_cell_mask"]
        assert isinstance(restored, DataTree)
        assert list(restored.children) == ["scale0", "scale1"]
        assert_array_equal(restored["scale1"]["image"].data.compute(), downsampled)


def test_all_available_products(tmp_path: Path) -> None:
    root = tmp_path / "input"
    root.mkdir()
    write_dataset(root, family="outs", sample_id="001.02")
    expected = stereoseq(root, elements=("bins", "cells"), bin_sizes=(1, 50))
    stored = check_all_products("stereoseq", root, tmp_path / "available.zarr", expected, format_version="gef-2")
    # Square records use the stored upper-left site even at bin 50. Cell records use centroids.
    for data in (expected, stored):
        assert json_object(data.attrs, "spatialdata_io")["dataset"] == {"dataset_id": "001.02"}
        assert_array_equal(data.tables["cell_table"].uns["stereoseq"]["cell_type_names"], ["unknown", "cell"])
        for key, name, xy in (
            ("bin_50_points", "bin_50_table", [[50, 0], [1, 2]]),
            ("cell_centroids", "cell_table", [[10, 20], [30, 40]]),
        ):
            points = data.points[key]
            coords = points.compute()[["x", "y"]].to_numpy()
            assert_array_equal(coords, xy)
            physical = np.asarray(xy) * 0.5
            check_mapping(get_transformation(points, "global"), coords, physical)
            assert_array_equal(data.tables[name].obsm["spatial"], physical)


def test_all_rejects_bin_sizes_for_cell_only_export(tmp_path: Path) -> None:
    write_dataset(tmp_path, family="outs", products=("cells",))
    result = stereoseq(tmp_path, elements="all")
    assert list(result.tables) == ["cell_table"]
    with pytest.raises(ValueError, match="bin_sizes"):
        stereoseq(tmp_path, elements="all", bin_sizes=(50,))


def test_docstring_stereoseq(tmp_path: Path, run_docstring: RunDocstring) -> None:
    write_dataset(tmp_path / "task", products=("square",), profile="id_and_name")
    run_docstring(stereoseq)


def test_all_respects_explicit_sources_and_discovers_only_their_chip(tmp_path: Path) -> None:
    f = write_dataset(tmp_path, family="outs", products=("analysis", "square", "registered"))
    raw = f.square.with_name("sample.raw.gef")
    write_square_gef(raw, bins=(1,))
    f.square.write_bytes(b"overridden")
    f.cells.with_name("other.cellbin.gef").touch()
    (f.image_directory / "other_HE_mask.tif").touch()
    result = stereoseq(tmp_path, elements="all", square_counts_file=raw, analysis_files=(f.analysis,))
    assert list(result.tables) == ["bin_1_table", "cell_analysis_r0_5_table"]
    assert list(result.images) == ["HE_registered_image"]
    assert not result.labels


def test_all_requires_products_for_requested_options(tmp_path: Path) -> None:
    with pytest.raises(ReaderFormatError, match="no available elements"):
        stereoseq(tmp_path, elements="all")
    write_dataset(tmp_path, family="outs", products=("square",))
    with pytest.raises(ValueError, match="cell_geometry"):
        stereoseq(tmp_path, elements="all", cell_geometry="polygon")
    with pytest.raises(ValueError, match="chunks"):
        stereoseq(tmp_path, elements="all", chunks=32)
