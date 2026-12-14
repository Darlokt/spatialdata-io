"""Xenium mask, polygon and cell ownership across linkage choices and geometry policies."""

from __future__ import annotations

import zipfile
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import zarr
from dask.callbacks import Callback
from spatialdata.models import get_table_keys

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.xenium import xenium
from tests.integration.readers.xenium import _fixtures as fx
from tests.integration.readers.xenium._assertions import expression, single_scale

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata_io.readers.xenium._layout import Element


class TestSegmentation:
    """Reconcile cells and nuclei before applying the selected linkage or geometry policy."""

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
            assert single_scale(result.labels["nucleus_labels"]).data[4, 4].compute() == 2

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

    def test_z_level_sources_and_geometry_filter(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(bowtie_cells=(0,)))
        path = tmp_path / "cells.parquet"
        cells = pq.read_table(path)
        for value in (np.nextafter(0.0, 1.0), np.nan, np.inf):
            pq.write_table(cells.append_column("z_level", pa.array([value, None, 2.5, 3.75])), path)
            with pytest.raises(ReaderFormatError, match="z_level"):
                xenium(tmp_path, invalid_geometries="drop")
        pq.write_table(cells.append_column("z_level", pa.array([0.0, None, 2.5, 3.75])), path)
        result = xenium(
            tmp_path, invalid_geometries="drop", elements=("table", "cell_boundaries"), table_target="cell_boundaries"
        )
        np.testing.assert_array_equal(result.tables["table"].obs["z_level"], [1.25, 2.5, 3.75])
        (tmp_path / "cells.zarr.zip").unlink()
        with pytest.raises(ReaderFormatError, match="z_level"):
            xenium(tmp_path, elements=("table",), table_target=None)
        pq.write_table(cells.append_column("z_level", pa.array([4.0, 3.0, 2.0, 1.0])), path)
        result = xenium(tmp_path, elements=("table",), table_target=None)
        np.testing.assert_array_equal(result.tables["table"].obs["z_level"], [4.0, 3.0, 2.0, 1.0])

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
            labels = single_scale(result.labels[name])
            assert labels.dims == ("y", "x")
            np.testing.assert_array_equal(labels.data.compute(), masks[name], strict=True)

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
        np.testing.assert_array_equal(
            expression(result.tables["table"]).toarray(), bundle.expected_expression()[[0, 1, 3]]
        )
        np.testing.assert_array_equal(single_scale(result.labels["cell_labels"]).data.compute(), bundle.cell_mask)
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


class TestImportedSegmentation:
    """Verify label and boundary availability for imported cells and transcript assignments."""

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
        with pytest.raises(ReaderFormatError, match="cell_labels"):
            xenium(bundle.root, elements="all")
        discovered = xenium(bundle.root, elements="all", table_target="cell_boundaries")
        assert not discovered.labels
        assert set(discovered.shapes) == {"cell_boundaries", "cell_circles"}
        assert discovered.tables["table"].obs["region"].unique().tolist() == ["cell_boundaries"]
        unlinked = xenium(bundle.root, elements="all", table_target=None)
        assert "region" not in unlinked.tables["table"].obs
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
        assert not single_scale(result.labels["nucleus_labels"]).data.compute().any()
        assert result.tables["table"].obs["nucleus_count"].tolist() == [0, 0, 0, 0]
        discovered = xenium(bundle.root, elements="all")
        assert set(discovered.labels) == {"cell_labels", "nucleus_labels"}
        assert "nucleus_boundaries" not in discovered.shapes

    def test_empty_nucleus_set_rejects_nonempty_boundaries(self, tmp_path: Path) -> None:
        imported = fx.write_xenium_bundle(tmp_path / "imported", fx.XOA_3_0, fx.Options(import_kind="cells_only"))
        normal = fx.write_xenium_bundle(tmp_path / "normal", fx.XOA_3_0)
        pq.write_table(
            pq.read_table(normal.root / "nucleus_boundaries.parquet"), imported.root / "nucleus_boundaries.parquet"
        )

        with pytest.raises(ReaderFormatError, match="owned by other cells") as error:
            xenium(imported.root)
        with pytest.raises(ReaderFormatError, match="owned by other cells"):
            xenium(imported.root, elements="all")
        assert error.value.context.reader == "xenium"
        assert error.value.context.artifact == "nucleus boundaries"
