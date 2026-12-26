"""Xenium expression, feature selection, secondary analysis and annotation persistence."""

from __future__ import annotations

import csv
import json
from typing import TYPE_CHECKING, Literal

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from anndata.tests.helpers import assert_equal
from spatialdata import read_zarr
from spatialdata.models import get_table_keys

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.xenium import _transcripts, xenium
from tests._assertions import json_object
from tests.integration._tables import assert_table_roundtrip
from tests.integration.readers.xenium import _fixtures as fx
from tests.integration.readers.xenium._assertions import annotations_frame, expression

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


# Retain the linked native targets during table persistence without loading transcript partitions.
TABLE_AND_SPATIAL_ELEMENTS = (
    "table",
    "cell_labels",
    "nucleus_labels",
    "cell_boundaries",
    "nucleus_boundaries",
    "morphology_focus",
)


class TestExpression:
    """Verify source identifiers, scaling and annotations in matrix column order."""

    def test_integer_barcode_error_names_the_count_source(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_1_0)
        path = tmp_path / "cell_feature_matrix.h5"
        with h5py.File(path, "r+") as handle:
            handle["matrix/barcodes"][0] = b"x"
        with pytest.raises(ReaderFormatError, match="non-integer cell IDs") as error:
            xenium(tmp_path, elements=("transcripts",))
        assert any(str(path) in note for note in error.value.__notes__)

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
        counts = expression(table)
        assert counts.dtype == np.dtype(output_dtype)
        assert counts.has_canonical_format
        selected = [index for index, kind in enumerate(bundle.feature_types) if kind in fx.DEFAULT_TYPES]
        truth = bundle.counts[:, selected].astype(output_dtype)
        truth[0, 0] = first
        truth[0, 2] = second
        truth[:, 3:] /= fx.PROTEIN_FACTOR
        np.testing.assert_array_equal(counts.toarray(), truth)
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

        assert any(str(path) in note for note in caught.value.__notes__)

    @pytest.mark.parametrize("profile", [fx.XOA_1_2, fx.XOA_4_0], ids=["integer", "protein"])
    def test_source_feature_annotations(self, tmp_path: Path, profile: fx.Profile) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, profile)
        table = xenium(bundle.root).tables["table"]

        selected = [i for i, kind in enumerate(bundle.feature_types) if kind in fx.DEFAULT_TYPES]
        assert table.var["genome"].tolist() == ["Unknown"] * len(selected)
        assert table.var["probe_annotation"].tolist() == [f"panel-{i}" for i in selected]
        np.testing.assert_array_equal(table.var["is_target"], np.asarray(selected) % 2 == 0)

    @pytest.mark.parametrize("panel", [False, True])
    def test_probe_like_tag_follows_selected_features(self, tmp_path: Path, *, panel: bool) -> None:
        """Retain the flag in matrix order with and without panel enrichment."""
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_4_0, fx.Options(metadata=panel))
        flags = np.arange(len(bundle.features)) % 2 == 0
        with h5py.File(tmp_path / "cell_feature_matrix.h5", "r+") as handle:
            handle["matrix/features/probe ids"] = flags

        with pytest.warns(UserWarning, match="'probe ids' -> 'probe_ids_1'") as caught:
            result = xenium(tmp_path, elements=("table", "cell_circles"), table_target="cell_circles")
        assert len(caught) == 1
        table = result.tables["table"]
        selected = [i for i, kind in enumerate(bundle.feature_types) if kind in fx.DEFAULT_TYPES]
        assert table.var_names.tolist() == [bundle.features[i] for i in selected]
        assert "probe_ids" not in table.var
        np.testing.assert_array_equal(table.var["probe_ids_1"].to_numpy(), flags[selected], strict=True)
        assert ("gene_coverage_current" in table.var) is panel
        assert ("codeword_index" in table.var) is panel
        np.testing.assert_array_equal(expression(table).toarray(), bundle.expected_expression())
        assert_table_roundtrip(result, tmp_path)

    @pytest.mark.parametrize(
        ("field", "kind"), [("id", "Gene Expression"), ("probe_annotation", "Negative Control Probe")]
    )
    def test_embedded_nul_in_feature_text(self, tmp_path: Path, field: str, kind: str) -> None:
        """Check gene IDs and tags even on omitted controls. Transcripts need only names and barcodes."""
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_4_0, fx.Options(metadata=False))
        path = tmp_path / "cell_feature_matrix.h5"
        with h5py.File(path, "r+") as handle:
            handle[f"matrix/features/{field}"][bundle.feature_types.index(kind)] = b"X\0Y"

        with pytest.raises(ReaderFormatError, match=rf"/matrix/features/{field}.*embedded NUL") as error:
            xenium(tmp_path, elements=("table",), table_target=None)
        assert any(str(path) in note for note in error.value.__notes__)

        points = xenium(tmp_path, elements=("transcripts",)).points["transcripts"]
        assert points["feature_name"].cat.categories.tolist() == list(bundle.features)

    def test_protein_metadata(self, tmp_path: Path) -> None:
        result = xenium(fx.write_xenium_bundle(tmp_path, fx.XOA_4_0).root)
        table = result.tables["table"]
        var = annotations_frame(table.var)
        protein = var[var["feature_types"] == "Protein Expression"]

        np.testing.assert_array_equal(
            expression(table[:, protein.index]).toarray(), np.asarray(fx.PROTEIN_STORED, np.float32) / np.float32(10)
        )
        assert protein["long_name"].tolist() == ["PD-1 protein", "VISTA protein"]
        assert protein["codeword_index"].tolist() == [16, 17]
        assert json_object(result.attrs, "spatialdata_io", "elements", "table", "source")["protein"] == {
            "scaling_factor": 10,
            "metric": "MEAN_PER_CELL_STAIN",
        }
        assert (
            json_object(result.attrs, "spatialdata_io", "dataset", "source", "protein_panel")["panel_type"]
            == "PANEL_TYPE_PROTEIN"
        )

    def test_gene_coverage_preserves_sources_and_missing_values(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_4_0)
        result = xenium(
            bundle.root,
            elements=TABLE_AND_SPATIAL_ELEMENTS,
            feature_types="all",
        )
        table = result.tables["table"]
        var = annotations_frame(table.var)
        columns = ["gene_coverage_base", "gene_coverage_current"]

        assert var.index.tolist() == list(bundle.features)
        assert var.loc["GeneA", "gene_coverage_base"] == 2
        assert var.loc["GeneA", "gene_coverage_current"] == 5
        assert pd.isna(var.loc["GeneB", "gene_coverage_base"])
        assert var.loc["GeneB", "gene_coverage_current"] == 6
        assert var.loc[var["feature_types"] != "Gene Expression", columns].isna().all().all()
        assert var[columns].dtypes.tolist() == [pd.UInt64Dtype(), pd.UInt64Dtype()]
        assert (
            json_object(result.attrs, "spatialdata_io", "dataset", "source", "gene_panel")["design_id"]
            == "synthetic_v1"
        )
        np.testing.assert_array_equal(
            expression(table).toarray(), bundle.expected_expression(tuple(dict.fromkeys(bundle.feature_types)))
        )

        h5ad = tmp_path / "table.h5ad"
        table.write_h5ad(h5ad)
        pd.testing.assert_frame_equal(annotations_frame(ad.read_h5ad(h5ad).var)[columns], var[columns])
        destination = tmp_path / "xenium.zarr"
        result.write(destination)
        pd.testing.assert_frame_equal(
            annotations_frame(read_zarr(destination).tables["table"].var)[columns], var[columns]
        )

    @pytest.mark.parametrize(
        "feature_types", ["all", ("Negative Control Probe", "Gene Expression")], ids=["all", "explicit"]
    )
    def test_feature_types(self, tmp_path: Path, feature_types: tuple[str, ...] | Literal["all"]) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_4_0)
        selected = tuple(dict.fromkeys(bundle.feature_types)) if feature_types == "all" else feature_types

        result = xenium(bundle.root, feature_types=feature_types)
        table = result.tables["table"]
        if "Protein Expression" not in selected:
            metadata = json_object(result.attrs, "spatialdata_io")
            assert "protein_panel" in json_object(metadata, "dataset", "source")
            assert "elements" not in metadata

        # Columns keep the source order whatever order the selection names.
        np.testing.assert_array_equal(expression(table).toarray(), bundle.expected_expression(selected))
        assert table.var_names.tolist() == [
            name for name, kind in zip(bundle.features, bundle.feature_types, strict=True) if kind in selected
        ]

    def test_unknown_feature_type_raises(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_1_9)

        with pytest.raises(ReaderFormatError, match="Protein Expression"):
            xenium(bundle.root, feature_types=("Protein Expression",))

    def test_analysis(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(analysis="directory"))

        table = xenium(bundle.root, analysis=True).tables["table"]

        assert table.obs["gene_expression_graphclust"].astype("object").tolist()[:3] == ["1", "2", "1"]
        assert pd.isna(table.obs["gene_expression_graphclust"].iloc[3])
        assert table.obsm["pca_gene_expression_3_components"].shape == (4, 3)
        assert table.obsm["umap_gene_expression_2_components"].shape == (4, 2)
        assert get_table_keys(table) == ("cell_labels", "region", "label_id")
        assert table.uns["spatialdata_io_positions"]["coordinates"]["spatial"]["frame"] == "global"

    @pytest.mark.parametrize("counts", ["h5", "mtx", "mtx_archive"])
    def test_feature_reports(self, tmp_path: Path, counts: fx.CountFormat) -> None:
        profile = fx.XOA_4_0 if counts == "h5" else fx.XOA_3_0
        fx.write_xenium_bundle(tmp_path, profile, fx.Options(analysis="archive", counts=(counts,)))
        table = xenium(
            tmp_path,
            elements=("table",),
            table_target=None,
            analysis=True,
            feature_types=("Protein Expression",) if counts == "h5" else None,
        ).tables["table"]
        report = table.uns["diffexp"]["gene_expression_graphclust"]
        assert report.index.tolist() == [fx.GENES[2][0], fx.GENES[0][0]]
        assert report.columns.tolist() == [
            "Cluster 2 Adjusted p value",
            "Feature Name",
            "Cluster 2 Log2 fold change",
            "Cluster 2 Mean Counts",
        ]
        np.testing.assert_array_equal(report["Cluster 2 Mean Counts"], [4.5, 0])
        np.testing.assert_array_equal(report["Cluster 2 Log2 fold change"], [-2, 1])
        np.testing.assert_array_equal(report["Cluster 2 Adjusted p value"], [0.5, 0.25])
        dest = tmp_path / "report.h5ad"
        table.write_h5ad(dest)
        pd.testing.assert_frame_equal(
            report, ad.read_h5ad(dest).uns["diffexp"]["gene_expression_graphclust"], check_exact=True
        )

    def test_bad_report_requires_analysis(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(analysis="directory"))
        report = tmp_path / "analysis/diffexp/gene_expression_graphclust/differential_expression.csv"
        report.write_text("Feature ID,Feature Name\n")
        assert "diffexp" not in xenium(tmp_path).tables["table"].uns
        with pytest.raises(ReaderFormatError, match="gene_expression_graphclust"):
            xenium(tmp_path, analysis=True)

    def test_analysis_names_must_not_shadow_annotations(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(analysis="directory"))
        clustering = bundle.root / "analysis" / "clustering"
        (clustering / "gene_expression_graphclust").rename(clustering / "cell_area")

        with pytest.raises(ReaderFormatError, match=r"clusterings \['cell_area'\] named like cell annotations"):
            xenium(bundle.root, analysis=True)


class TestPersistence:
    """Persist annotations, spatial positions, unsigned identifiers and transcript precision."""

    def test_unusable_cells_columns_are_renamed(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path / "input", fx.XOA_3_0, fx.Options(analysis="archive"))
        cells = pq.read_table(bundle.root / "cells.parquet")
        cells = cells.append_column("CD45 RO", pa.array(["low", "high", "low", "high"]))
        pq.write_table(cells.append_column("Region", pa.array([1, 2, 3, 4])), bundle.root / "cells.parquet")

        with pytest.warns(UserWarning, match=r"using 'CD45 RO' -> 'CD45_RO', 'Region' -> 'Region_1'"):
            result = xenium(
                bundle.root,
                elements=TABLE_AND_SPATIAL_ELEMENTS,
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

    @pytest.mark.parametrize("storage", ["h5ad", "zarr"])
    def test_annotations_and_positions_survive_table_storage(self, tmp_path: Path, storage: str) -> None:
        bundle = fx.write_xenium_bundle(tmp_path / "input", fx.XOA_4_0)
        result = xenium(
            bundle.root,
            elements=TABLE_AND_SPATIAL_ELEMENTS,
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
            elements=TABLE_AND_SPATIAL_ELEMENTS,
        ).tables["table"]
        assert annotations_frame(table.var)["codeword_index"].dropna().tolist() == [2**64 - 1, 17]
        assert table.var["codeword_index"].dtype == pd.UInt64Dtype()
        destination = tmp_path / f"table.{storage}"
        if storage == "h5ad":
            table.write_h5ad(destination)
            restored = ad.read_h5ad(destination)
        else:
            table.write_zarr(destination)
            restored = ad.read_zarr(destination)
        assert annotations_frame(restored.var)["codeword_index"].dropna().tolist() == [2**64 - 1, 17]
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
