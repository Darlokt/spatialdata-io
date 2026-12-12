"""Public Xenium workflows per family: exact elements, frames, linkage, policies and round trips."""

from __future__ import annotations

import csv
import gzip
import json
import zipfile
from contextlib import nullcontext
from typing import TYPE_CHECKING, Literal

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import shapely
import zarr
from anndata.tests.helpers import assert_equal
from click.testing import CliRunner
from dask.callbacks import Callback
from scipy import sparse
from spatialdata import read_zarr
from spatialdata.models import get_table_keys
from spatialdata.testing import assert_spatial_data_objects_are_identical
from spatialdata.transformations import Affine, BaseTransformation, Identity, Scale, Translation, get_transformation
from xarray import DataArray, DataTree

from spatialdata_io import __version__
from spatialdata_io._cli.commands.xenium import xenium_command
from spatialdata_io.readers._utils.errors import RasterFormatError, ReaderFormatError
from spatialdata_io.readers.xenium import _transcripts, xenium
from tests.integration.readers.xenium import _fixtures as fx

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from anndata import AnnData
    from dask.dataframe import DataFrame as DaskDataFrame
    from geopandas import GeoDataFrame
    from numpy.typing import NDArray
    from pytest_mock import MockerFixture
    from spatialdata import SpatialData

    from spatialdata_io.readers.xenium._layout import Element

PROFILES = [
    fx.XOA_1_0,
    fx.XOA_1_1,
    fx.XOA_1_2,
    fx.XOA_1_3,
    fx.XOA_1_9,
    fx.XOA_2_0,
    fx.XOA_3_0,
    fx.XOA_4_0,
    fx.FORMAT_6_1,
]
PROFILE_IDS = ["xoa-1.0", "xoa-1.1", "xoa-1.2", "xoa-1.3", "xoa-1.9", "xoa-2.0", "xoa-3.0", "xoa-4.0", "format-6.1"]
DEFAULT_TYPES = ("Gene Expression", "Protein Expression")
HALF = fx.PIXEL_SIZE / 2
STORE_COLUMNS = ("label_id", "nucleus_centroid_x", "nucleus_centroid_y")


def _x(table: AnnData) -> sparse.csr_array:
    """Narrow AnnData's broad expression union to the reader's sparse contract."""
    assert isinstance(table.X, sparse.csr_array)
    return table.X


def _frame(frame: object) -> pd.DataFrame:
    """Narrow AnnData's annotation union; readers return pandas annotations."""
    assert isinstance(frame, pd.DataFrame)
    return frame


def _array(element: DataArray | DataTree) -> DataArray:
    assert isinstance(element, DataArray)
    return element


def _transform(element: DataArray | DataTree | GeoDataFrame | DaskDataFrame) -> BaseTransformation:
    transformation = get_transformation(element, to_coordinate_system="global")
    assert isinstance(transformation, BaseTransformation)
    return transformation


def _read_without_store(root: Path, *, nuclei: bool) -> SpatialData:
    """Read the products a bundle without cells.zarr.zip still supports."""
    return xenium(
        root,
        elements=("table", "cell_boundaries", "nucleus_boundaries", "transcripts")
        if nuclei
        else ("table", "cell_boundaries", "transcripts"),
        table_target="cell_boundaries",
    )


def _expected_x(bundle: fx.XeniumFixture, types: tuple[str, ...] = DEFAULT_TYPES) -> NDArray[np.float32]:
    """Count-matrix columns of the selected types; protein divided once in float32."""
    columns = [index for index, kind in enumerate(bundle.feature_types) if kind in types]
    values = bundle.counts[:, columns].astype(np.float32)
    protein = np.array([bundle.feature_types[index] == "Protein Expression" for index in columns], dtype=bool)
    values[:, protein] /= np.float32(fx.PROTEIN_FACTOR)
    return values


def _q20_counts(points: pd.DataFrame, table: AnnData) -> NDArray[np.int64]:
    """Count assigned q20 transcripts per table cell and table feature."""
    assigned = points[(points["qv"] >= 20) & points["cell_id"].isin(table.obs["cell_id"])]
    rows = pd.Index(table.obs["cell_id"]).get_indexer(pd.Index(assigned["cell_id"]))
    columns = table.var_names.get_indexer(pd.Index(assigned["feature_name"].astype("str")))
    counts = np.zeros(table.shape, dtype=np.int64)
    np.add.at(counts, (rows[columns >= 0], columns[columns >= 0]), 1)
    return counts


class TestXenium:
    """Every family returns exact, explicitly linked micrometre elements."""

    def test_hex_nuclei_follow_actual_mask_values(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_1_9)
        path = bundle.root / "cells.zarr.zip"
        tree = tmp_path / "permuted"
        with zipfile.ZipFile(path) as archive:
            archive.extractall(tree)
        group = zarr.open_group(tree, mode="r+", zarr_format=2)
        labels = [2, 1, 3, 4]
        values = group["seg_mask_value"]
        assert isinstance(values, zarr.Array)
        values[:] = labels
        for key in ("masks/0", "masks/1"):
            mask = group[key]
            assert isinstance(mask, zarr.Array)
            mask[:] = np.array([0, *labels], dtype=np.uint32)[np.asarray(mask[:], dtype=np.uint32)]
        fx.zip_tree(tree, path)

        src = bundle.root / "nucleus_boundaries.parquet"
        original = pq.read_table(src)
        for explicit in (False, True):
            if explicit:
                pq.write_table(original.append_column("label_id", pa.array(np.repeat(labels, 5))), src)
            result = xenium(bundle.root, scale_factors=())
            assert result.tables["table"].obs["label_id"].tolist() == labels
            assert result.shapes["nucleus_boundaries"].index.tolist() == labels
            assert _array(result.labels["nucleus_labels"]).data[4, 4].compute() == 2

        pq.write_table(original.append_column("label_id", pa.array(np.repeat([1, 2, 3, 4], 5))), src)
        with pytest.raises(ReaderFormatError, match="mask label of each owning cell"):
            xenium(bundle.root, elements=("nucleus_boundaries",))

    @pytest.mark.parametrize(
        "population_source",
        ["table", "transcripts", "cell_circles"],
    )
    def test_unknown_owner_in_stripped_bundle(self, tmp_path: Path, population_source: Element) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(cells_store=False, bowtie_nuclei=(0,)))
        path = tmp_path / "nucleus_boundaries.parquet"
        rings = pq.read_table(path)
        owners = ["aaaaaaaa-1"] * 5 + rings["cell_id"].to_pylist()[5:]
        pq.write_table(rings.set_column(rings.column_names.index("cell_id"), "cell_id", pa.array(owners)), path)

        with pytest.raises(ReaderFormatError, match="unknown cell IDs") as error:
            xenium(
                tmp_path,
                elements=(population_source, "nucleus_boundaries"),
                table_target=None,
                invalid_geometries="drop",
            )
        assert error.value.path == path

    def test_missing_ring_only_invalidates_a_boundary_link(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)
        path = tmp_path / "cell_boundaries.parquet"
        pq.write_table(pq.read_table(path).slice(5), path)
        result = xenium(tmp_path)
        assert result.shapes["cell_boundaries"].index.tolist() == list(fx.HEX_IDS[1:])
        assert result.tables["table"].n_obs == 4
        with pytest.raises(ReaderFormatError, match="instance"):
            xenium(tmp_path, table_target="cell_boundaries")

    def test_circle_projection_and_polygon_population(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)
        path = tmp_path / "cells.parquet"
        cells = pq.read_table(path, columns=["cell_id", "x_centroid", "y_centroid", "cell_area"])
        ids = pa.array(["aaaaaaaa-1", *fx.HEX_IDS[1:]])
        pq.write_table(cells.set_column(0, "cell_id", ids), path)
        circles = xenium(tmp_path, elements=("cell_circles",))
        assert circles.shapes["cell_circles"].index.tolist() == ids.to_pylist()
        with pytest.raises(ReaderFormatError, match=r"differing from cells\.zarr\.zip"):
            xenium(tmp_path, elements=("cell_circles", "cell_boundaries"))

        with pytest.raises(ReaderFormatError, match=r"differing from cells\.zarr\.zip"):
            xenium(tmp_path, elements=("cell_circles", "cell_labels"))

    def test_nucleus_counts_checked_before_drop_and_nulls_preserved(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(bowtie_cells=(0,)))
        path = tmp_path / "cells.parquet"
        cells = pq.read_table(path)
        index = cells.column_names.index("nucleus_count")
        pq.write_table(cells.set_column(index, "nucleus_count", pa.array([999, 1, 2, 0])), path)
        with pytest.raises(ReaderFormatError, match="nucleus_count differing") as error:
            xenium(tmp_path, invalid_geometries="drop")
        assert error.value.path == path
        pq.write_table(cells.set_column(index, "nucleus_count", pa.array([None, 1, 2, 0])), path)
        result = xenium(tmp_path, elements=("table",), table_target=None)
        assert pd.isna(result.tables["table"].obs["nucleus_count"].iloc[0])

    def test_integer_barcode_error_names_the_count_source(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_1_0)
        path = tmp_path / "cell_feature_matrix.h5"
        with h5py.File(path, "r+") as handle:
            handle["matrix/barcodes"][0] = b"x"
        with pytest.raises(ReaderFormatError, match="non-integer cell IDs") as error:
            xenium(tmp_path, elements=("transcripts",))
        assert error.value.path == path

    def test_explicit_post_run_images_are_required_and_independent(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(aligned=("if",)))
        with pytest.raises(ReaderFormatError, match="no H&E image"):
            xenium(tmp_path, elements=("he_image",))
        (tmp_path / "broken_he_image.ome.tif").write_bytes(b"bad")
        result = xenium(tmp_path, elements=("if_image",))
        assert set(result.images) == {"if_image"}
        assert not result.tables
        assert not result.labels
        assert not result.shapes
        assert not result.points

    @pytest.mark.cli
    def test_explicit_cli_selection_and_metadata_round_trip(self, tmp_path: Path) -> None:
        root = tmp_path / "input"
        fx.write_xenium_bundle(root, fx.XOA_3_0, fx.Options(analysis="archive"))
        (root / "metrics_summary.csv").write_text("code,num_cells_detected,extension\n007,4,18446744073709551615\n")
        output = tmp_path / "selected.zarr"
        arguments = [
            "-i",
            str(root),
            "-o",
            str(output),
            "--elements",
            "table",
            "--elements",
            "cell_circles",
            "--analysis",
            "--table-target",
            "cell_circles",
        ]
        invoked = CliRunner().invoke(xenium_command, arguments)
        assert invoked.exit_code == 0, invoked.output
        restored = read_zarr(output)
        assert not restored.labels
        assert not restored.points
        assert not restored.images
        assert set(restored.shapes) == {"cell_circles"}
        table = restored.tables["table"]
        assert get_table_keys(table) == ("cell_circles", "region", "cell_id")
        assert "gene_expression_graphclust" in table.obs
        assert restored.attrs["xenium"]["metrics_summary"] == {
            "code": "007",
            "num_cells_detected": 4,
            "extension": "18446744073709551615",
        }

    @pytest.mark.parametrize(
        ("profile", "elements"),
        [
            (fx.XOA_1_0, ("cell_labels",)),
            (fx.XOA_1_9, ("nucleus_labels",)),
            (fx.XOA_3_0, ("cell_labels", "nucleus_labels")),
        ],
        ids=["cell", "nucleus", "both"],
    )
    def test_native_labels_only_contract(
        self, tmp_path: Path, profile: fx.Profile, elements: tuple[Element, ...]
    ) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, profile, fx.Options(counts=(), images=False, transcripts=None))
        tasks: list[object] = []
        with Callback(posttask=lambda *args: tasks.append(args)):
            result = xenium(bundle.root, elements=elements, scale_factors=())

        assert tasks == []
        assert set(result.labels) == set(elements)
        assert not result.tables
        assert not result.shapes
        assert not result.images
        assert not result.points
        masks = {"cell_labels": bundle.cell_mask, "nucleus_labels": bundle.nucleus_mask}
        for name in elements:
            labels = _array(result.labels[name])
            assert labels.dims == ("y", "x")
            np.testing.assert_array_equal(labels.data.compute(), masks[name], strict=True)

    @pytest.mark.parametrize(
        ("source_dtype", "first", "second", "output_dtype"),
        [("int32", 2**24, 1, "float32"), ("uint32", 2**32 - 1, 2, "float64")],
    )
    def test_large_h5_counts_preserve_protein_scaling_order_and_linkage(
        self, tmp_path: Path, source_dtype: str, first: int, second: int, output_dtype: str
    ) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_4_0)
        path = bundle.root / "cell_feature_matrix.h5"
        with h5py.File(path, "r+") as handle:
            data = handle["matrix/data"][:].astype(source_dtype)
            data[:2] = [first, second]
            del handle["matrix/data"]
            handle.create_dataset("matrix/data", data=data)

        result = xenium(bundle.root)

        table = result.tables["table"]
        expression = _x(table)
        assert expression.dtype == np.dtype(output_dtype)
        assert expression.has_canonical_format
        selected = [index for index, kind in enumerate(bundle.feature_types) if kind in DEFAULT_TYPES]
        truth = bundle.counts[:, selected].astype(output_dtype)
        truth[0, 0] = first
        truth[0, 2] = second
        truth[:, 3:] /= fx.PROTEIN_FACTOR
        np.testing.assert_array_equal(expression.toarray(), truth)
        assert table.obs_names.tolist() == list(bundle.barcodes)
        assert table.var_names.tolist() == [bundle.features[index] for index in selected]
        assert get_table_keys(table) == ("cell_labels", "region", "label_id")
        assert table.obs["label_id"].tolist() == list(bundle.cell_labels)
        np.testing.assert_array_equal(
            table.obsm["spatial"], [[1.275, 1.0625], [3.4, 1.0625], [1.7, 3.4], [4.8875, 3.4]]
        )

    def test_repeated_h5_coordinates_rejected_before_protein_scaling(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_4_0)
        path = bundle.root / "cell_feature_matrix.h5"
        with h5py.File(path, "r+") as handle:
            handle["matrix/indices"][1] = handle["matrix/indices"][0]

        with pytest.raises(ReaderFormatError, match=r"repeated \(barcode, feature\)") as caught:
            xenium(bundle.root)

        assert caught.value.path == path
        assert caught.value.context.reader == "xenium"

    @pytest.mark.parametrize("profile", PROFILES, ids=PROFILE_IDS)
    def test_family_contract(self, tmp_path: Path, profile: fx.Profile) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, profile)
        tasks: list[object] = []

        with Callback(posttask=lambda *args: tasks.append(args)):
            result = xenium(bundle.root)

        assert tasks == []
        assert sorted(result.images) == ["morphology_focus"]
        assert sorted(result.labels) == ["cell_labels", "nucleus_labels"]
        assert sorted(result.shapes) == ["cell_boundaries", "nucleus_boundaries"]
        assert sorted(result.points) == ["transcripts"]
        assert sorted(result.tables) == ["table"]

        table = result.tables["table"]
        x = _x(table)
        assert x.dtype == np.float32
        assert x.has_canonical_format
        np.testing.assert_array_equal(x.toarray(), _expected_x(bundle))
        assert table.obs_names.tolist() == list(bundle.barcodes)
        assert table.var["feature_types"].tolist() == [kind for kind in bundle.feature_types if kind in DEFAULT_TYPES]
        assert get_table_keys(table) == ("cell_labels", "region", "label_id")
        np.testing.assert_array_equal(table.obs["label_id"].to_numpy(), np.asarray(bundle.cell_labels, np.uint32))
        assert table.obs["label_id"].dtype == np.uint32
        np.testing.assert_array_equal(table.obsm["spatial"], _frame(table.obs)[["x_centroid", "y_centroid"]].to_numpy())

        cell_labels = _array(result.labels["cell_labels"])
        nucleus_labels = _array(result.labels["nucleus_labels"])
        np.testing.assert_array_equal(cell_labels.data.compute(), bundle.cell_mask)
        np.testing.assert_array_equal(nucleus_labels.data.compute(), bundle.nucleus_mask)
        image = _array(result.images["morphology_focus"])
        assert image.coords["c"].to_numpy().tolist() == list(profile.channels)
        np.testing.assert_array_equal(image.data.compute(), bundle.focus)
        for raster in (cell_labels, nucleus_labels, image):
            scale = _transform(raster)
            assert isinstance(scale, Scale)
            np.testing.assert_array_equal(scale.scale, [fx.PIXEL_SIZE, fx.PIXEL_SIZE])

        cells = result.shapes["cell_boundaries"]
        nuclei = result.shapes["nucleus_boundaries"]
        assert cells.index.name == "cell_id"
        assert cells.index.tolist() == list(bundle.cell_ids)
        assert nuclei.index.name == "label_id"
        assert nuclei.index.tolist() == list(bundle.nucleus_labels)
        assert nuclei["cell_id"].tolist() == [bundle.cell_ids[owner] for owner, _ in bundle.nuclei]
        for shapes in (cells, nuclei):
            translation = _transform(shapes)
            assert isinstance(translation, Translation)
            np.testing.assert_array_equal(translation.translation, [HALF, HALF])
        assert isinstance(_transform(result.points["transcripts"]), Identity)

        assert result.attrs["spatialdata_io_reader"] == "xenium"
        assert result.attrs["spatialdata_io_software_version"] == __version__
        version = (
            None if profile.version is None else ".".join(str(part) for part in profile.version if part is not None)
        )
        assert result.attrs.get("spatialdata_io_format_version") == version
        experiment = result.attrs["xenium"]["experiment"]
        assert experiment["pixel_size"] == fx.PIXEL_SIZE
        assert "images" not in experiment
        assert "xenium_explorer_files" not in experiment

    @pytest.mark.parametrize("profile", [fx.XOA_1_2, fx.XOA_4_0], ids=["integer", "protein"])
    def test_source_feature_annotations(self, tmp_path: Path, profile: fx.Profile) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, profile)
        table = xenium(bundle.root).tables["table"]

        selected = [i for i, kind in enumerate(bundle.feature_types) if kind in DEFAULT_TYPES]
        assert table.var["genome"].tolist() == ["Unknown"] * len(selected)
        assert table.var["probe_annotation"].tolist() == [f"panel-{i}" for i in selected]
        np.testing.assert_array_equal(table.var["is_target"], np.asarray(selected) % 2 == 0)

    def test_registered_vertices_fall_on_their_mask_pixels(self, tmp_path: Path) -> None:
        # The half-pixel translation moves boundary coordinates onto pixel centres.
        result = xenium(fx.write_xenium_bundle(tmp_path, fx.XOA_3_0).root)
        mask = _array(result.labels["cell_labels"]).data.compute()
        labels = _frame(result.tables["table"].obs)["label_id"]
        shapes = result.shapes["cell_boundaries"]
        translation = _transform(shapes)
        assert isinstance(translation, Translation)

        for label, geometry in zip(labels, shapes.geometry, strict=True):
            registered = shapely.get_coordinates(geometry) + translation.translation
            pixels = np.floor(registered / fx.PIXEL_SIZE).astype(np.int64)
            assert (mask[pixels[:, 1], pixels[:, 0]] == label).all()

    @pytest.mark.parametrize("profile", [fx.XOA_1_0, fx.XOA_1_3, fx.XOA_4_0], ids=["integer", "binary", "protein"])
    def test_transcript_assignments_match_masks_and_gene_counts(self, tmp_path: Path, profile: fx.Profile) -> None:
        result = xenium(fx.write_xenium_bundle(tmp_path, profile).root, feature_types=("Gene Expression",))
        table = result.tables["table"]
        points = result.points["transcripts"].compute()
        mask = _array(result.labels["cell_labels"]).data.compute()
        labels = _frame(table.obs).set_index("cell_id")["label_id"]

        assigned = points[points["cell_id"].isin(labels.index)]
        pixels = np.floor(assigned[["x", "y"]].to_numpy() / fx.PIXEL_SIZE).astype(np.int64)
        assert len(assigned) == 24
        np.testing.assert_array_equal(mask[pixels[:, 1], pixels[:, 0]], labels[assigned["cell_id"]].to_numpy())

        np.testing.assert_array_equal(_q20_counts(points, table), _x(table).toarray())

    def test_protein_metadata(self, tmp_path: Path) -> None:
        result = xenium(fx.write_xenium_bundle(tmp_path, fx.XOA_4_0).root)
        table = result.tables["table"]
        var = _frame(table.var)
        protein = var[var["feature_types"] == "Protein Expression"]

        np.testing.assert_array_equal(
            _x(table[:, protein.index]).toarray(), np.asarray(fx.PROTEIN_STORED, np.float32) / np.float32(10)
        )
        assert protein["long_name"].tolist() == ["PD-1 protein", "VISTA protein"]
        assert protein["codeword_index"].tolist() == [16, 17]
        assert result.attrs["xenium"]["protein"] == {"scaling_factor": 10, "metric": "MEAN_PER_CELL_STAIN"}
        assert result.attrs["xenium"]["protein_panel"]["panel_type"] == "PANEL_TYPE_PROTEIN"

    def test_gene_coverage_preserves_sources_and_missing_values(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_4_0)
        result = xenium(
            bundle.root,
            elements=(
                "table",
                "cell_labels",
                "nucleus_labels",
                "cell_boundaries",
                "nucleus_boundaries",
                "morphology_focus",
            ),
            feature_types="all",
        )
        table = result.tables["table"]
        var = _frame(table.var)
        columns = ["gene_coverage_base", "gene_coverage_current"]

        assert var.index.tolist() == list(bundle.features)
        assert var.loc["GeneA", "gene_coverage_base"] == 2
        assert var.loc["GeneA", "gene_coverage_current"] == 5
        assert pd.isna(var.loc["GeneB", "gene_coverage_base"])
        assert var.loc["GeneB", "gene_coverage_current"] == 6
        assert var.loc[var["feature_types"] != "Gene Expression", columns].isna().all().all()
        assert var[columns].dtypes.tolist() == [pd.UInt64Dtype(), pd.UInt64Dtype()]
        assert result.attrs["xenium"]["gene_panel"]["design_id"] == "synthetic_v1"
        np.testing.assert_array_equal(
            _x(table).toarray(), _expected_x(bundle, tuple(dict.fromkeys(bundle.feature_types)))
        )

        h5ad = tmp_path / "table.h5ad"
        table.write_h5ad(h5ad)
        pd.testing.assert_frame_equal(_frame(ad.read_h5ad(h5ad).var)[columns], var[columns])
        destination = tmp_path / "xenium.zarr"
        result.write(destination)
        pd.testing.assert_frame_equal(_frame(read_zarr(destination).tables["table"].var)[columns], var[columns])

    @pytest.mark.parametrize(
        "feature_types", ["all", ("Negative Control Probe", "Gene Expression")], ids=["all", "explicit"]
    )
    def test_feature_types(self, tmp_path: Path, feature_types: tuple[str, ...] | Literal["all"]) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_4_0)
        selected = tuple(dict.fromkeys(bundle.feature_types)) if feature_types == "all" else feature_types

        table = xenium(bundle.root, feature_types=feature_types).tables["table"]

        # Columns keep the source order whatever order the selection names.
        np.testing.assert_array_equal(_x(table).toarray(), _expected_x(bundle, selected))
        assert table.var_names.tolist() == [
            name for name, kind in zip(bundle.features, bundle.feature_types, strict=True) if kind in selected
        ]

    def test_unknown_feature_type_raises(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_1_9)

        with pytest.raises(ReaderFormatError, match="Protein Expression"):
            xenium(bundle.root, feature_types=("Protein Expression",))

    @pytest.mark.parametrize("target", ["cell_boundaries", "cell_circles"])
    def test_shape_targets(self, tmp_path: Path, target: Literal["cell_boundaries", "cell_circles"]) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)
        keys = (target, "region", "cell_id")

        result = xenium(bundle.root, elements=("table", target), table_target=target)

        table = result.tables["table"]
        assert get_table_keys(table) == keys
        assert table.obs["cell_id"].tolist() == list(bundle.cell_ids)
        assert table.obs["region"].tolist() == [target] * 4
        assert set(result.shapes) == {target}
        assert result.shapes[target].index.tolist() == list(bundle.cell_ids)

    def test_unlinked_table(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)
        table = xenium(bundle.root, elements=("table",), table_target=None).tables["table"]
        assert "spatialdata_attrs" not in table.uns
        assert "region" not in table.obs

    @pytest.mark.parametrize("profile", [fx.XOA_1_0, fx.XOA_3_0])
    def test_transcript_vocabulary_without_an_expression_matrix(self, tmp_path: Path, profile: fx.Profile) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, profile)
        expected = xenium(bundle.root).points["transcripts"].compute()
        with h5py.File(bundle.root / "cell_feature_matrix.h5", "r+") as handle:
            del handle["matrix/data"]
        for artifact in ("cells.parquet", "cells.zarr.zip", "cell_boundaries.parquet", "nucleus_boundaries.parquet"):
            (bundle.root / artifact).unlink()

        result = xenium(bundle.root, elements=("transcripts",))

        assert set(result.points) == {"transcripts"}
        assert not result.tables
        assert not result.labels
        assert not result.shapes
        assert not result.images
        pd.testing.assert_frame_equal(result.points["transcripts"].compute(), expected, check_exact=True)

    def test_drop_removes_whole_entities(self, tmp_path: Path) -> None:
        # Cell 2 has a self-intersecting polygon and owns nuclei 3 and 4.
        bundle = fx.write_xenium_bundle(
            tmp_path, fx.XOA_3_0, fx.Options(bowtie_cells=(2,), bowtie_nuclei=(0,), analysis="archive")
        )
        kept_cells = [cell for index, cell in enumerate(fx.HEX_IDS) if index != 2]

        result = xenium(
            bundle.root,
            elements=(
                "table",
                "cell_labels",
                "nucleus_labels",
                "cell_boundaries",
                "nucleus_boundaries",
                "transcripts",
                "morphology_focus",
                "cell_circles",
            ),
            invalid_geometries="drop",
            analysis=True,
            table_target="cell_boundaries",
        )

        table = result.tables["table"]
        assert table.obs["gene_expression_graphclust"].tolist()[:2] == ["1", "2"]
        assert pd.isna(table.obs["gene_expression_graphclust"].iloc[2])
        np.testing.assert_array_equal(
            table.obsm["umap_gene_expression_2_components"], [[0.75, 0], [1.75, 1], [np.nan, np.nan]]
        )
        assert result.shapes["cell_boundaries"].index.tolist() == kept_cells
        assert result.shapes["cell_circles"].index.tolist() == kept_cells
        assert result.shapes["nucleus_boundaries"].index.tolist() == [2]
        assert result.tables["table"].obs_names.tolist() == kept_cells
        np.testing.assert_array_equal(_x(result.tables["table"]).toarray(), _expected_x(bundle)[[0, 1, 3]])
        np.testing.assert_array_equal(_array(result.labels["cell_labels"]).data.compute(), bundle.cell_mask)
        assert len(result.points["transcripts"]) == len(bundle.transcripts.x)

    def test_keep_and_raise_invalid_polygons(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(bowtie_cells=(2,)))

        kept = xenium(bundle.root).shapes["cell_boundaries"]
        assert not kept.geometry.iloc[2].is_valid
        with pytest.raises(ReaderFormatError, match=r"1 invalid geometries .*\['iaaaaaaf-1'\]"):
            xenium(bundle.root, invalid_geometries="raise")

    def test_degenerate_import_rings_need_drop(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(short_nuclei=(0,)))

        with pytest.raises(ReaderFormatError, match="fewer than four coordinates"):
            xenium(bundle.root)
        dropped = xenium(bundle.root, invalid_geometries="drop")
        assert dropped.shapes["nucleus_boundaries"].index.tolist() == [2, 3, 4]
        assert dropped.tables["table"].n_obs == 4

    def test_transcript_assignment_import(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(import_kind="transcripts"))

        with pytest.raises(FileNotFoundError, match="nucleus_boundaries"):
            xenium(bundle.root)
        result = xenium(
            bundle.root,
            elements=("table", "cell_boundaries", "transcripts", "morphology_focus"),
            table_target="cell_boundaries",
        )
        assert sorted(result.shapes) == ["cell_boundaries"]
        assert dict(result.labels) == {}
        obs = result.tables["table"].obs
        assert obs["segmentation_method"].tolist() == ["Imported Cell Segmentation"] * 4
        # The store still defines each cell's label as its polygon index + 1.
        assert obs["label_id"].tolist() == [1, 2, 3, 4]

    def test_import_without_masks_cannot_return_labels(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(import_kind="transcripts"))

        with pytest.raises(ReaderFormatError, match="no usable cell mask"):
            xenium(bundle.root, elements=("table", "cell_labels", "cell_boundaries", "transcripts", "morphology_focus"))

    def test_cells_only_import(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(import_kind="cells_only"))

        with pytest.raises(ReaderFormatError, match="omit nucleus_boundaries from elements; found no polygons"):
            xenium(bundle.root)
        result = xenium(
            bundle.root,
            elements=("table", "cell_labels", "nucleus_labels", "cell_boundaries", "transcripts", "morphology_focus"),
        )
        assert sorted(result.shapes) == ["cell_boundaries"]
        assert not _array(result.labels["nucleus_labels"]).data.compute().any()
        assert result.tables["table"].obs["nucleus_count"].tolist() == [0, 0, 0, 0]

    def test_empty_nucleus_set_rejects_nonempty_boundaries(self, tmp_path: Path) -> None:
        imported = fx.write_xenium_bundle(tmp_path / "imported", fx.XOA_3_0, fx.Options(import_kind="cells_only"))
        normal = fx.write_xenium_bundle(tmp_path / "normal", fx.XOA_3_0)
        pq.write_table(
            pq.read_table(normal.root / "nucleus_boundaries.parquet"), imported.root / "nucleus_boundaries.parquet"
        )

        with pytest.raises(ReaderFormatError, match="owned by other cells") as error:
            xenium(imported.root)
        assert error.value.context.reader == "xenium"
        assert error.value.context.artifact == "nucleus boundaries"

    @pytest.mark.parametrize("profile", [fx.XOA_1_0, fx.XOA_1_9, fx.XOA_3_0], ids=["integer", "hex", "polygon-sets"])
    def test_stripped_deposit_equals_the_full_bundle(self, tmp_path: Path, profile: fx.Profile) -> None:
        stripped = fx.write_xenium_bundle(
            tmp_path / "stripped",
            profile,
            fx.Options(tables="csv_gz", counts=("mtx_archive",), transcripts="csv", cells_store=False, images=False),
        )
        csv_path = stripped.root / "transcripts.csv"
        csv_path.with_suffix(".csv.gz").write_bytes(gzip.compress(csv_path.read_bytes(), mtime=0))
        full = fx.write_xenium_bundle(tmp_path / "full", profile)
        # Hexadecimal nuclei carry their labels only in cells.zarr.zip.
        nuclei = profile.family != "hex_ids"

        with pytest.raises(FileNotFoundError, match=r"cells\.zarr\.zip"):
            xenium(stripped.root)
        result = _read_without_store(stripped.root, nuclei=nuclei)
        reference = _read_without_store(full.root, nuclei=nuclei)
        identifier_type = pd.ArrowDtype(pa.uint64() if profile.family == "integer_ids" else pa.string())
        assert result.shapes["cell_boundaries"].index.dtype == identifier_type
        if nuclei:
            assert result.shapes["nucleus_boundaries"]["cell_id"].dtype == identifier_type

        np.testing.assert_array_equal(_x(result.tables["table"]).toarray(), _x(reference.tables["table"]).toarray())
        obs, reference_obs = _frame(result.tables["table"].obs), _frame(reference.tables["table"].obs)
        assert set(reference_obs.columns) - set(obs.columns) == set(STORE_COLUMNS)
        pd.testing.assert_frame_equal(obs, reference_obs[obs.columns])
        for name in result.shapes:
            assert result.shapes[name].geometry.geom_equals_exact(reference.shapes[name].geometry, tolerance=0).all()
        pd.testing.assert_frame_equal(
            result.points["transcripts"].compute().reset_index(drop=True),
            reference.points["transcripts"].compute(),
        )

    def test_hex_nuclei_without_the_store_raise(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_1_9, fx.Options(cells_store=False))

        with pytest.raises(ReaderFormatError, match=r"seg_mask_value labels from cells\.zarr\.zip"):
            xenium(
                bundle.root,
                elements=("table", "cell_boundaries", "nucleus_boundaries", "transcripts", "morphology_focus"),
                table_target=None,
            )

    @pytest.mark.parametrize("with_if_matrix", [False, True])
    def test_aligned_images(self, tmp_path: Path, *, with_if_matrix: bool) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0, fx.Options(aligned=("he", "if")))
        if with_if_matrix:
            (tmp_path / "synthetic_if_imagealignment.csv").write_text("2,0,-4\n0,2,3\n0,0,1\n")

        result = xenium(bundle.root)

        assert sorted(result.images) == ["he_image", "if_image", "morphology_focus"]
        assert isinstance(_transform(result.images["he_image"]), Affine)
        immunofluorescence = _array(result.images["if_image"])
        if with_if_matrix:
            np.testing.assert_array_equal(
                _transform(immunofluorescence).to_affine_matrix(("x", "y"), ("x", "y")),
                np.diag([fx.PIXEL_SIZE, fx.PIXEL_SIZE, 1]) @ [[2, 0, -4], [0, 2, 3], [0, 0, 1]],
            )
        else:
            assert get_transformation(immunofluorescence, get_all=True) == {"if_image_pixels": Identity()}
        assert immunofluorescence.coords["c"].to_numpy().tolist() == ["CD20", "DAPI"]
        assert sorted(
            xenium(
                bundle.root,
                elements=(
                    "table",
                    "cell_labels",
                    "nucleus_labels",
                    "cell_boundaries",
                    "nucleus_boundaries",
                    "transcripts",
                    "morphology_focus",
                ),
            ).images
        ) == ["morphology_focus"]

    def test_unregistered_images_use_separate_pixel_frames(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0, fx.Options(aligned=("he", "if")))
        (tmp_path / "synthetic_he_imagealignment.csv").unlink()

        result = xenium(bundle.root)

        he, immunofluorescence = (_array(result.images[name]) for name in ("he_image", "if_image"))
        assert get_transformation(he, get_all=True) == {"he_image_pixels": Identity()}
        assert get_transformation(immunofluorescence, get_all=True) == {"if_image_pixels": Identity()}
        assert sorted(result.filter_by_coordinate_system("global").images) == ["morphology_focus"]
        rgb_pixels = np.arange(12 * 16 * 3, dtype=np.uint8).reshape(12, 16, 3)
        if_pixels = np.arange(2 * 12 * 16, dtype=np.uint16).reshape(2, 12, 16)
        np.testing.assert_array_equal(he.data[:, :2, :3].compute(), np.moveaxis(rgb_pixels[:2, :3], -1, 0))
        np.testing.assert_array_equal(immunofluorescence.data[:, :2, :3].compute(), if_pixels[:, :2, :3])

    @pytest.mark.parametrize(
        ("mode", "with_matrix"), [("auto", False), ("auto", True), ("affine", True), ("similarity", True)]
    )
    def test_he_alignment_keypoints(
        self, tmp_path: Path, mode: Literal["auto", "affine", "similarity"], *, with_matrix: bool
    ) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0, fx.Options(aligned=("he", "if")))
        matrix = tmp_path / "synthetic_he_imagealignment.csv"
        uses_matrix = with_matrix and mode == "auto"
        if uses_matrix:
            matrix.write_text("0,-0.5,30\n0.5,0,2\n0,0,1\n")
        else:
            matrix.unlink()
            if with_matrix:
                matrix.mkdir()
        (tmp_path / "synthetic_keypoints.csv").write_text(
            "fixedX,fixedY,alignmentX,alignmentY\n10,20,0,0\n14,20,2,0\n10,28,0,2\n14,28,2,2\n"
        )

        warning = (
            pytest.warns(UserWarning, match=r"synthetic_he_imagealignment\.csv.*median residual.*4 landmarks")
            if uses_matrix
            else nullcontext()
        )
        with warning:
            result = xenium(bundle.root, he_alignment=mode)

        transform = _transform(result.images["he_image"])
        assert isinstance(transform, Affine)
        if uses_matrix:
            expected = [[0, -0.5, 30], [0.5, 0, 2], [0, 0, 1]]
        elif mode == "similarity":
            expected = [[3, 0, 9], [0, 3, 21], [0, 0, 1]]
        else:
            expected = [[2, 0, 10], [0, 4, 20], [0, 0, 1]]
        np.testing.assert_allclose(
            transform.to_affine_matrix(("x", "y"), ("x", "y")),
            np.diag([fx.PIXEL_SIZE, fx.PIXEL_SIZE, 1]) @ expected,
            atol=1e-14,
        )
        assert get_transformation(result.images["if_image"], get_all=True) == {"if_image_pixels": Identity()}

    def test_explicit_he_fit_rejects_malformed_keypoints_with_a_valid_matrix(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0, fx.Options(aligned=("he",)))
        points = tmp_path / "synthetic_keypoints.csv"
        points.write_text("fixedX,fixedY,alignmentX,alignmentY\n0,0,1,1\n")

        with pytest.raises(ReaderFormatError, match="too few") as caught:
            xenium(bundle.root, he_alignment="affine")

        assert caught.value.path == points

    @pytest.mark.parametrize(
        ("mode", "expected"),
        [("auto", [[2, 0, 10], [0, 4, 20], [0, 0, 1]]), ("similarity", [[3, 0, 9], [0, 3, 21], [0, 0, 1]])],
    )
    def test_he_imagealignment_csv_can_contain_keypoints(
        self, tmp_path: Path, mode: Literal["auto", "similarity"], expected: list[list[float]]
    ) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0, fx.Options(aligned=("he",)))
        (tmp_path / "synthetic_he_imagealignment.csv").write_bytes(
            b'\xef\xbb\xbf"alignmentY",note,"fixedX",alignmentX,fixedY\r\n'
            b"0,a,10,0,20\r\n0,b,14,2,20\r\n2,c,10,0,28\r\n2,d,14,2,28\r\n"
        )
        tasks: list[object] = []

        with Callback(pretask=lambda *args: tasks.append(args)):
            result = xenium(bundle.root, he_alignment=mode)

        assert not tasks
        he = _array(result.images["he_image"])
        assert he.dims == ("c", "y", "x")
        assert he.dtype == np.uint8
        np.testing.assert_allclose(
            _transform(he).to_affine_matrix(("x", "y"), ("x", "y")),
            np.diag([fx.PIXEL_SIZE, fx.PIXEL_SIZE, 1]) @ expected,
            rtol=0,
            atol=1e-14,
        )

    def test_he_preview_matrix_spelling_takes_precedence_over_keypoints(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0, fx.Options(aligned=("he",)))
        matrix = tmp_path / "synthetic_he_imagealignment.csv"
        matrix.rename(tmp_path / "synthetic_he_alignment.csv")
        (tmp_path / "synthetic_keypoints.csv").write_text(
            "fixedX,fixedY,alignmentX,alignmentY\n50,20,0,0\n54,20,2,0\n50,28,0,2\n54,28,2,2\n"
        )

        with pytest.warns(UserWarning, match=r"synthetic_he_alignment\.csv.*median residual.*4 landmarks"):
            result = xenium(bundle.root)

        transform = _transform(result.images["he_image"])
        np.testing.assert_array_equal(
            transform.to_affine_matrix(("x", "y"), ("x", "y")),
            np.diag([fx.PIXEL_SIZE, fx.PIXEL_SIZE, 1]) @ [[0, -0.5, 10], [0.5, 0, 2], [0, 0, 1]],
        )

    def test_analysis(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(analysis="directory"))

        table = xenium(bundle.root, analysis=True).tables["table"]

        assert table.obs["gene_expression_graphclust"].astype("object").tolist()[:3] == ["1", "2", "1"]
        assert pd.isna(table.obs["gene_expression_graphclust"].iloc[3])
        assert table.obsm["pca_gene_expression_3_components"].shape == (4, 3)
        assert table.obsm["umap_gene_expression_2_components"].shape == (4, 2)
        assert get_table_keys(table) == ("cell_labels", "region", "label_id")
        assert table.uns["spatialdata_io_positions"]["coordinates"]["spatial"]["frame"] == "global"

    def test_analysis_names_must_not_shadow_annotations(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(analysis="directory"))
        clustering = bundle.root / "analysis" / "clustering"
        (clustering / "gene_expression_graphclust").rename(clustering / "cell_area")

        with pytest.raises(ReaderFormatError, match=r"clusterings \['cell_area'\] named like cell annotations"):
            xenium(bundle.root, analysis=True)

    def test_mip_of_xoa_1(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_1_9)

        mip = _array(
            xenium(
                bundle.root,
                elements=(
                    "table",
                    "cell_labels",
                    "nucleus_labels",
                    "cell_boundaries",
                    "nucleus_boundaries",
                    "transcripts",
                    "morphology_focus",
                    "morphology_mip",
                ),
            ).images["morphology_mip"]
        )

        np.testing.assert_array_equal(mip.data.compute(), bundle.focus + np.uint16(500))

    @pytest.mark.parametrize(
        ("profile", "ranger"), [(fx.XOA_3_0, "relabel"), (fx.XOA_1_9, "rename"), (fx.XOA_3_0, "resegment")]
    )
    def test_ranger_outputs_keep_the_bundle_format_version(
        self, tmp_path: Path, profile: fx.Profile, ranger: Literal["relabel", "rename", "resegment"]
    ) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, profile, fx.Options(ranger=ranger))

        result = xenium(bundle.root)

        assert profile.version is not None
        assert result.attrs["spatialdata_io_format_version"] == ".".join(map(str, profile.version))
        ranger_attrs = result.attrs["xenium"]["experiment"]["xenium_ranger"]
        assert "command_line" not in ranger_attrs
        assert ranger_attrs["version"] == "xenium-3.1.0.5"

    def test_pyramids_and_chunks(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)

        result = xenium(bundle.root, scale_factors=(2,), chunks=(1, 8, 16))

        image = result.images["morphology_focus"]
        labels = result.labels["cell_labels"]
        assert isinstance(image, DataTree)
        assert isinstance(labels, DataTree)
        assert image["scale0"]["image"].data.chunksize == (1, 8, 16)
        assert labels["scale0"]["image"].data.chunksize == (8, 16)
        assert labels["scale1"]["image"].shape == (12, 16)
        np.testing.assert_array_equal(labels["scale0"]["image"].data.compute(), bundle.cell_mask)

    def test_scale_factors_must_fit_every_raster(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)

        # The 24 x 32 pixel fixture cannot be reduced by 32.
        with pytest.raises(ValueError, match=r"exceed the spatial extent of cell labels \(24 x 32 pixels\)"):
            xenium(
                bundle.root,
                elements=(
                    "table",
                    "cell_labels",
                    "nucleus_labels",
                    "cell_boundaries",
                    "nucleus_boundaries",
                    "transcripts",
                ),
                scale_factors=(4, 8),
            )
        with pytest.raises(ValueError, match=r"exceed the spatial extent of the morphology image"):
            xenium(
                bundle.root,
                elements=("table", "cell_boundaries", "nucleus_boundaries", "transcripts", "morphology_focus"),
                table_target=None,
                scale_factors=(4, 8),
            )

    def test_unusable_cells_columns_are_renamed(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path / "input", fx.XOA_3_0, fx.Options(analysis="archive"))
        cells = pq.read_table(bundle.root / "cells.parquet")
        cells = cells.append_column("CD45 RO", pa.array(["low", "high", "low", "high"]))
        pq.write_table(cells.append_column("Region", pa.array([1, 2, 3, 4])), bundle.root / "cells.parquet")

        with pytest.warns(UserWarning, match=r"using 'CD45 RO' -> 'CD45_RO', 'Region' -> 'Region_1'"):
            result = xenium(
                bundle.root,
                elements=(
                    "table",
                    "cell_labels",
                    "nucleus_labels",
                    "cell_boundaries",
                    "nucleus_boundaries",
                    "morphology_focus",
                ),
                analysis=True,
            )

        table = result.tables["table"]
        assert table.obs["CD45_RO"].tolist() == ["low", "high", "low", "high"]
        assert table.obs["Region_1"].tolist() == [1, 2, 3, 4]
        assert table.obs["region"].tolist() == ["cell_labels"] * 4
        output = tmp_path / "output.zarr"
        result.write(output)
        restored = read_zarr(output).tables["table"]
        assert restored.obs["CD45_RO"].tolist() == ["low", "high", "low", "high"]
        assert get_table_keys(restored) == ("cell_labels", "region", "label_id")

    def test_errors_name_the_detected_format_version(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_4_0)
        cells = pq.read_table(bundle.root / "cells.parquet")
        pq.write_table(cells.drop_columns(["cell_area"]), bundle.root / "cells.parquet")

        with pytest.raises(ReaderFormatError, match=r"missing columns \['cell_area'\]") as caught:
            xenium(bundle.root)

        assert caught.value.context.artifact == "cells table"
        assert caught.value.context.detected_version == "6.0.0"

    @pytest.mark.parametrize("storage", ["h5ad", "zarr"])
    def test_annotations_and_positions_survive_table_storage(self, tmp_path: Path, storage: str) -> None:
        bundle = fx.write_xenium_bundle(tmp_path / "input", fx.XOA_4_0)
        result = xenium(
            bundle.root,
            elements=(
                "table",
                "cell_labels",
                "nucleus_labels",
                "cell_boundaries",
                "nucleus_boundaries",
                "morphology_focus",
            ),
        )
        table = result.tables["table"]
        destination = tmp_path / f"table.{storage}"
        # Disable AnnData's optional categorical conversion to check exact source
        # dtypes and nullable panel strings as well as values and missingness.
        if storage == "h5ad":
            table.write_h5ad(destination, convert_strings_to_categoricals=False)
            restored = ad.read_h5ad(destination)
        else:
            table.write_zarr(destination, convert_strings_to_categoricals=False)
            restored = ad.read_zarr(destination)
        assert_equal(restored.uns["spatialdata_io_positions"], table.uns["spatialdata_io_positions"], exact=True)
        assert_equal(restored.obsm["spatial"], table.obsm["spatial"], exact=True)
        assert_equal(restored.var, table.var, exact=True)
        assert get_table_keys(restored) == get_table_keys(table)

    @pytest.mark.cli
    def test_zarr_round_trip_through_the_cli(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path / "input", fx.XOA_4_0, fx.Options(aligned=("he",)))
        (bundle.root / "synthetic_keypoints.csv").write_text(
            "fixedX,fixedY,alignmentX,alignmentY\n10,20,0,0\n14,20,2,0\n10,28,0,2\n14,28,2,2\n"
        )
        output = tmp_path / "output.zarr"

        invoked = CliRunner().invoke(
            xenium_command, ["-i", str(bundle.root), "-o", str(output), "--he-alignment", "affine"]
        )

        assert invoked.exit_code == 0, invoked.output
        restored = read_zarr(output)
        affine = _transform(restored.images["he_image"])
        assert isinstance(affine, Affine)
        expected = np.diag([fx.PIXEL_SIZE, fx.PIXEL_SIZE, 1]) @ [[2, 0, 10], [0, 4, 20], [0, 0, 1]]
        np.testing.assert_allclose(affine.to_affine_matrix(("x", "y"), ("x", "y")), expected, atol=1e-14)
        table = restored.tables["table"]
        # Storage round trips return AnnData's own sparse type; compare exact values only.
        assert isinstance(table.X, sparse.csr_array | sparse.csr_matrix)
        np.testing.assert_array_equal(table.X.toarray(), _expected_x(bundle))
        assert get_table_keys(table) == ("cell_labels", "region", "label_id")
        assert table.uns["spatialdata_io_positions"]["coordinates"]["spatial"]["frame"] == "global"
        assert len(restored.points["transcripts"]) == len(bundle.transcripts.x)
        assert restored.shapes["nucleus_boundaries"].index.tolist() == list(bundle.nucleus_labels)
        assert restored.attrs["xenium"]["protein"] == {"scaling_factor": 10, "metric": "MEAN_PER_CELL_STAIN"}
        selected = [i for i, kind in enumerate(bundle.feature_types) if kind in DEFAULT_TYPES]
        assert table.var["probe_annotation"].tolist() == [f"panel-{i}" for i in selected]
        np.testing.assert_array_equal(table.var["is_target"], np.asarray(selected) % 2 == 0)
        assert table.var["long_name"].tolist()[3:] == ["PD-1 protein", "VISTA protein"]
        assert table.var["long_name"].isna().tolist() == [True, True, True, False, False]
        assert table.var["codeword_index"].isna().tolist() == [True, True, True, False, False]
        translation = _transform(restored.shapes["cell_boundaries"])
        assert isinstance(translation, Translation)
        np.testing.assert_array_equal(translation.translation, [HALF, HALF])

    @pytest.mark.parametrize("storage", ["h5ad", "zarr"])
    def test_unsigned_ids_link_to_circles_and_persist_exactly(self, tmp_path: Path, storage: str) -> None:
        bundle = fx.write_xenium_bundle(tmp_path / "input", fx.XOA_1_0, fx.Options(cells_store=False))
        ids = [1, 2**63 - 1, 2**63 + 1, 2**64 - 1]
        path = bundle.root / "cells.parquet"
        cells = pq.read_table(path)
        cells = cells.set_column(cells.column_names.index("cell_id"), "cell_id", pa.array(ids, pa.uint64()))
        cells = cells.set_column(cells.column_names.index("total_counts"), "total_counts", pa.array(ids, pa.uint64()))
        pq.write_table(cells, path)
        with h5py.File(bundle.root / "cell_feature_matrix.h5", "r+") as handle:
            del handle["matrix/barcodes"]
            handle["matrix/barcodes"] = np.asarray([str(value).encode() for value in ids])
        result = xenium(
            bundle.root, elements=("table", "morphology_focus", "cell_circles"), table_target="cell_circles"
        )
        table = result.tables["table"]
        assert table.obs_names.tolist() == [str(value) for value in ids]
        assert table.obs["cell_id"].tolist() == ids
        assert table.obs["cell_id"].dtype == np.uint64
        assert table.obs["total_counts"].tolist() == ids
        circles = result.shapes["cell_circles"]
        assert circles.index.tolist() == ids
        assert circles.index.dtype == pd.ArrowDtype(pa.uint64())
        assert get_table_keys(table) == ("cell_circles", "region", "cell_id")
        destination = tmp_path / f"table.{storage}"
        if storage == "h5ad":
            table.write_h5ad(destination)
            restored = ad.read_h5ad(destination)
        else:
            result.write(destination)
            saved = read_zarr(destination)
            restored = saved.tables["table"]
            assert saved.shapes["cell_circles"].index.tolist() == ids
        assert restored.obs["cell_id"].tolist() == ids
        assert restored.obs["total_counts"].tolist() == ids
        assert get_table_keys(restored) == ("cell_circles", "region", "cell_id")

    @pytest.mark.parametrize("storage", ["h5ad", "zarr"])
    def test_unsigned_protein_codeword_annotation_persists(self, tmp_path: Path, storage: str) -> None:
        bundle = fx.write_xenium_bundle(tmp_path / "input", fx.XOA_4_0)
        path = bundle.root / "protein_panel.json"
        panel = json.loads(path.read_text())
        panel["payload"]["panel"]["targets"][0]["codeword_index"] = 2**64 - 1
        path.write_text(json.dumps(panel))
        table = xenium(
            bundle.root,
            elements=(
                "table",
                "cell_labels",
                "nucleus_labels",
                "cell_boundaries",
                "nucleus_boundaries",
                "morphology_focus",
            ),
        ).tables["table"]
        assert _frame(table.var)["codeword_index"].dropna().tolist() == [2**64 - 1, 17]
        assert table.var["codeword_index"].dtype == pd.UInt64Dtype()
        destination = tmp_path / f"table.{storage}"
        if storage == "h5ad":
            table.write_h5ad(destination)
            restored = ad.read_h5ad(destination)
        else:
            table.write_zarr(destination)
            restored = ad.read_zarr(destination)
        assert _frame(restored.var)["codeword_index"].dropna().tolist() == [2**64 - 1, 17]
        assert restored.var["codeword_index"].isna().tolist() == [True, True, True, False, False]

    def test_csv_transcript_identity_and_precision_survive_zarr(self, tmp_path: Path, mocker: MockerFixture) -> None:
        bundle = fx.write_xenium_bundle(tmp_path / "input", fx.XOA_3_0, fx.Options(transcripts="csv"))
        path = bundle.root / "transcripts.csv"
        with path.open(newline="") as handle:
            rows = list(csv.reader(handle))
        for row, identifier in zip(rows[1:3], (2**63 + 1, 2**64 - 1), strict=True):
            row[rows[0].index("transcript_id")] = str(identifier)
            row[rows[0].index("x_location")] = "1.000000059604644776257986738"
        with path.open("w", newline="") as handle:
            csv.writer(handle).writerows(rows)

        mocker.patch.object(_transcripts, "_BLOCK_BYTES", 256)
        result = xenium(bundle.root)
        expected = result.points["transcripts"].compute()
        output = tmp_path / "output.zarr"
        result.write(output)
        restored = read_zarr(output).points["transcripts"].compute()

        assert result.points["transcripts"].npartitions > 1
        assert restored.index.is_unique
        pd.testing.assert_index_equal(restored.index, expected.index)
        assert restored["transcript_id"].dtype == pd.ArrowDtype(pa.uint64())
        assert restored["transcript_id"].iloc[:2].tolist() == [2**63 + 1, 2**64 - 1]
        np.testing.assert_array_equal(
            restored["x"].to_numpy()[:2], np.full(2, np.nextafter(np.float32(1), np.float32(2)))
        )


class TestXeniumPathPolicy:
    """Every discovered artifact follows the dataset root's symlink policy.

    Earlier releases accepted these out-of-root symlinks without a policy.
    """

    def test_out_of_root_symlinks_require_the_relaxed_policy(
        self, tmp_path: Path, link_outside_root: Callable[[Path], Path]
    ) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_4_0)
        expected = xenium(bundle.root)
        for name in (
            "experiment.xenium",
            "cells.parquet",
            "transcripts.parquet",
            "cells.zarr.zip",
            "cell_feature_matrix.h5",
            "gene_panel.json",
        ):
            link_outside_root(bundle.root / name)

        with pytest.raises(ReaderFormatError, match="path_policy='relaxed'"):
            xenium(bundle.root)

        assert_spatial_data_objects_are_identical(xenium(bundle.root, path_policy="relaxed"), expected)

    def test_relaxed_policy_reads_an_annexed_single_file_focus_image(
        self, tmp_path: Path, link_outside_root: Callable[[Path], Path]
    ) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_1_2)
        expected = xenium(bundle.root)
        link_outside_root(bundle.root / "morphology_focus.ome.tif")

        with pytest.raises(ReaderFormatError, match="path_policy='relaxed'"):
            xenium(bundle.root)

        assert_spatial_data_objects_are_identical(xenium(bundle.root, path_policy="relaxed"), expected)

    def test_relaxed_policy_reads_a_linked_focus_directory(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path / "dataset", fx.XOA_4_0)
        expected = xenium(bundle.root)
        focus = bundle.root / "morphology_focus"
        target = focus.rename(tmp_path / "outside_focus")
        focus.symlink_to(target, target_is_directory=True)

        with pytest.raises(ReaderFormatError, match="path_policy='relaxed'"):
            xenium(bundle.root)
        assert_spatial_data_objects_are_identical(xenium(bundle.root, path_policy="relaxed"), expected)

    def test_relaxed_policy_rejects_a_scattered_multi_file_focus_set(
        self, tmp_path: Path, link_outside_root: Callable[[Path], Path]
    ) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_4_0)
        link_outside_root(bundle.root / "morphology_focus" / "ch0000_dapi.ome.tif")

        # tifffile opens the other OME files beside the target, where they do not exist.
        with pytest.raises(RasterFormatError, match="non-file TIFF source"):
            xenium(bundle.root, path_policy="relaxed")
