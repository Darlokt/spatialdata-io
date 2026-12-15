"""Cell annotations, population agreement, row alignment and final table linkage."""

from __future__ import annotations

import gzip
from dataclasses import replace
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import pytest
from scipy import sparse
from spatialdata.models import get_table_keys

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.xenium._analysis import Analysis
from spatialdata_io.readers.xenium._cells import read_cells_store
from spatialdata_io.readers.xenium._counts import read_counts
from spatialdata_io.readers.xenium._layout import H5Counts, TabularSource
from spatialdata_io.readers.xenium._metadata import read_experiment
from spatialdata_io.readers.xenium._schemas import cell_types
from spatialdata_io.readers.xenium._tables import (
    build_table,
    link_table,
    read_cells,
    reconcile_cells,
)
from tests._assertions import numeric_array
from tests.integration.readers.xenium import _fixtures as fx

if TYPE_CHECKING:
    from pathlib import Path

    import anndata as ad
    from pytest_mock import MockerFixture

    from spatialdata_io.readers.xenium._cells import CellStore
    from spatialdata_io.readers.xenium._layout import TableTarget
    from spatialdata_io.readers.xenium._version import Family

COUNTS = ReaderErrorContext("xenium", "cell-feature matrix", "6.0.0")
CELLS = ReaderErrorContext("xenium", "cells table", "6.0.0")
TABLE = ReaderErrorContext("xenium", "table", "6.0.0")


def _h5(bundle: fx.XeniumFixture) -> H5Counts:
    return H5Counts(ArtifactFile(bundle.root / "cell_feature_matrix.h5"))


class TestReadCells:
    """Cell tables from parquet and CSV twins are typed, finite and identical."""

    def test_invalid_parquet_footer_reports_the_source(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "cells.parquet")
        path.write_bytes(b"corrupt parquet file")

        with pytest.raises(ReaderFormatError, match="malformed Parquet") as caught:
            read_cells(TabularSource(path, "parquet", cell_types("polygon_sets")), context=CELLS)

        assert caught.value.context == CELLS
        assert caught.value.path == path

    @pytest.mark.parametrize("mode", ["missing", "physical_type"])
    def test_rejects_malformed_footer_before_reading_payload(
        self, tmp_path: Path, mocker: MockerFixture, mode: str
    ) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_4_0)
        path = ArtifactFile(tmp_path / "cells.parquet")
        table = pq.read_table(path)
        if mode == "missing":
            table = table.drop_columns(["x_centroid"])
        else:
            wrong = pa.array([[1]] * table.num_rows, type=pa.list_(pa.int32()))
            table = table.set_column(table.column_names.index("x_centroid"), "x_centroid", wrong)
        pq.write_table(table, path)
        payload = mocker.patch.object(pq.ParquetFile, "read", side_effect=AssertionError("read malformed payload"))

        with pytest.raises(ReaderFormatError, match="x_centroid") as caught:
            read_cells(TabularSource(path, "parquet", cell_types("polygon_sets")), context=CELLS)

        payload.assert_not_called()
        assert caught.value.path == path

    @pytest.mark.parametrize("profile", [fx.XOA_1_0, fx.XOA_1_3, fx.XOA_2_0, fx.XOA_4_0])
    def test_parquet_and_csv_twins_agree(self, tmp_path: Path, profile: fx.Profile) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, profile, fx.Options(csv_twins=True))

        parquet = read_cells(
            TabularSource(ArtifactFile(tmp_path / "cells.parquet"), "parquet", cell_types(profile.family)),
            context=CELLS,
        )
        csv = read_cells(
            TabularSource(ArtifactFile(tmp_path / "cells.csv.gz"), "csv_gz", cell_types(profile.family)), context=CELLS
        )

        assert parquet.ids.tolist() == list(bundle.cell_ids)
        assert parquet.ids.dtype == pd.ArrowDtype(pa.uint64() if profile.family == "integer_ids" else pa.string())
        pd.testing.assert_frame_equal(parquet.frame, csv.frame)
        assert parquet.frame["nucleus_area"].dtype == pd.ArrowDtype(pa.float64())

    @pytest.mark.parametrize("kind", ["csv", "parquet"])
    def test_circle_projection_ignores_invalid_counts(self, tmp_path: Path, kind: Literal["csv", "parquet"]) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)
        table = pq.read_table(bundle.root / "cells.parquet")
        invalid = pa.array(["invalid"] * table.num_rows)
        table = table.set_column(table.column_names.index("total_counts"), "total_counts", invalid)
        table = table.select(list(reversed(table.column_names)))
        path = bundle.root / f"cells.{kind}"
        if kind == "csv":
            pacsv.write_csv(table, path)
        else:
            pq.write_table(table, path)
        source = TabularSource(ArtifactFile(path), kind, cell_types("polygon_sets"))

        cells = read_cells(source, context=CELLS, circles_only=True)
        assert list(cells.frame) == ["cell_id", "x_centroid", "y_centroid", "cell_area"]
        assert cells.ids.tolist() == list(bundle.cell_ids)
        with pytest.raises(ReaderFormatError, match=r"total_counts|malformed CSV"):
            read_cells(source, context=CELLS)

    @pytest.mark.parametrize("profile", [fx.XOA_1_0, fx.XOA_1_3, fx.XOA_2_0])
    def test_multichunk_floats_preserve_values_and_arrow_annotations(self, tmp_path: Path, profile: fx.Profile) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, profile)
        path = ArtifactFile(bundle.root / "cells.parquet")
        source = TabularSource(path, "parquet", cell_types(profile.family))
        expected = read_cells(source, context=CELLS)
        table = pq.read_table(path)
        pq.write_table(table, path, row_group_size=1)
        assert pq.read_table(path)["cell_area"].num_chunks == len(table)

        result = read_cells(source, context=CELLS)

        pd.testing.assert_frame_equal(result.frame, expected.frame)
        pd.testing.assert_index_equal(result.ids, expected.ids)
        for name in ("x_centroid", "y_centroid", "cell_area", "nucleus_area"):
            assert result.frame[name].dtype == pd.ArrowDtype(pa.float64())

    @pytest.mark.parametrize("kind", ["csv", "parquet"])
    def test_unsigned_ids_and_counts_preserve_full_width(self, tmp_path: Path, kind: Literal["csv", "parquet"]) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_1_0)
        table = pq.read_table(tmp_path / "cells.parquet")
        ids = [1, 2**63 - 1, 2**63 + 1, 2**64 - 1]
        counts = [0, 2**63 - 1, 2**63 + 1, 2**64 - 1]
        for name, values in (("cell_id", ids), ("total_counts", counts)):
            table = table.set_column(table.column_names.index(name), name, pa.array(values, pa.uint64()))
        path = tmp_path / f"cells.{kind}"
        if kind == "parquet":
            pq.write_table(table, path)
        else:
            pacsv.write_csv(table, path)
        cells = read_cells(TabularSource(ArtifactFile(path), kind, cell_types("integer_ids")), context=CELLS)
        assert cells.ids.tolist() == ids
        assert cells.frame["total_counts"].tolist() == counts
        assert cells.ids.dtype == pd.ArrowDtype(pa.uint64())
        assert cells.frame["total_counts"].dtype == pd.ArrowDtype(pa.uint64())

    @pytest.mark.parametrize("value", ["-1", str(2**64)])
    def test_csv_counts_reject_unsigned_domain_violations(self, tmp_path: Path, value: str) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(tables="csv"))
        path = bundle.root / "cells.csv"
        lines = path.read_text().splitlines()
        first = lines[1].split(",")
        first[lines[0].replace('"', "").split(",").index("total_counts")] = value
        path.write_text("\n".join([lines[0], ",".join(first), *lines[2:]]) + "\n")
        with pytest.raises(ReaderFormatError, match="malformed CSV"):
            read_cells(TabularSource(ArtifactFile(path), "csv", cell_types("polygon_sets")), context=CELLS)

    def test_null_nucleus_area_becomes_nan(self, tmp_path: Path) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_2_0)
        table = pq.read_table(tmp_path / "cells.parquet")
        area = pa.array([None if np.isnan(v) else v for v in table["nucleus_area"].to_numpy()], pa.float64())
        pq.write_table(
            table.set_column(table.column_names.index("nucleus_area"), "nucleus_area", area), tmp_path / "cells.parquet"
        )
        assert pq.read_table(tmp_path / "cells.parquet")["nucleus_area"].null_count == 1

        cells = read_cells(
            TabularSource(ArtifactFile(tmp_path / "cells.parquet"), "parquet", cell_types("polygon_sets")),
            context=CELLS,
        )

        values = cells.frame["nucleus_area"].to_numpy(dtype=np.float64, na_value=np.nan)
        assert np.isnan(values[3])
        assert not cells.frame["nucleus_area"].isna().to_numpy()[:3].any()

    @pytest.mark.parametrize(
        ("column", "value", "match"),
        [
            ("cell_area", np.inf, "nonfinite cell_area"),
            ("x_centroid", np.nan, "nonfinite x_centroid"),
            ("nucleus_area", np.inf, "nonfinite nucleus_area"),
            ("total_counts", -1, "total_counts as uint64"),
            ("cell_area", -1.0, "negative cell_area"),
            ("cell_id", "aaaaaaab-1", "one row per cell"),
            ("cell_id", None, "complete"),
            ("transcript_counts", None, "missing required values"),
        ],
    )
    def test_rejects_invalid_cells(self, tmp_path: Path, column: str, value: object, match: str) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)
        table = pq.read_table(tmp_path / "cells.parquet")
        values = table[column].to_pylist()
        values[1] = value
        position = table.column_names.index(column)
        pq.write_table(
            table.set_column(position, column, pa.array(values, table.schema.field(column).type)),
            tmp_path / "cells.parquet",
        )

        with pytest.raises(ReaderFormatError, match=match):
            read_cells(
                TabularSource(ArtifactFile(tmp_path / "cells.parquet"), "parquet", cell_types("polygon_sets")),
                context=CELLS,
            )

    def test_csv_header_contracts(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.csv"
        path.write_text("cell_id,cell_id\n")
        with pytest.raises(ReaderFormatError, match="repeated column names"):
            read_cells(TabularSource(ArtifactFile(path), "csv", cell_types("hex_ids")), context=CELLS)

        path.write_text('"cell_id\n')
        with pytest.raises(ReaderFormatError, match="malformed CSV"):
            read_cells(TabularSource(ArtifactFile(path), "csv", cell_types("hex_ids")), context=CELLS)

    def test_padded_gzip_cells_equal_plain_csv(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(tables="csv"))
        plain = bundle.root / "cells.csv"
        compressed = plain.with_suffix(".csv.gz")
        compressed.write_bytes(gzip.compress(plain.read_bytes(), mtime=0) + b"\0" * 16)
        types = cell_types("polygon_sets")

        reference = read_cells(TabularSource(ArtifactFile(plain), "csv", types), context=CELLS)
        actual = read_cells(TabularSource(ArtifactFile(compressed), "csv_gz", types), context=CELLS)

        pd.testing.assert_frame_equal(actual.frame, reference.frame)
        pd.testing.assert_index_equal(actual.ids, reference.ids)

    def test_truncated_gzip_cells_report_artifact_context(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(tables="csv_gz"))
        path = ArtifactFile(bundle.root / "cells.csv.gz")
        path.write_bytes(path.read_bytes()[:-4])
        source = TabularSource(path, "csv_gz", cell_types("polygon_sets"))

        with pytest.raises(ReaderFormatError, match="invalid gzip data") as caught:
            read_cells(source, context=CELLS)

        assert caught.value.context == CELLS
        assert caught.value.path == path

    def test_csv_missing_values_and_arrow_grammar(self, tmp_path: Path) -> None:
        """An empty typed field is missing, NaN text is NaN, other numbers follow Arrow's grammar."""
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(tables="csv"))
        path = bundle.root / "cells.csv"
        lines = path.read_text().splitlines()
        header = lines[0].replace('"', "").split(",")
        first = lines[1].split(",")
        first[header.index("nucleus_area")] = "NaN"
        first[header.index("unassigned_codeword_counts")] = ""
        first[header.index("total_counts")] = " 0x10 "
        path.write_text("\n".join([lines[0], ",".join(first), *lines[2:]]) + "\n")

        cells = read_cells(TabularSource(ArtifactFile(path), "csv", cell_types("polygon_sets")), context=CELLS)

        assert np.isnan(cells.frame["nucleus_area"].to_numpy(dtype=np.float64, na_value=0.0)[0])
        assert cells.frame["unassigned_codeword_counts"].isna().tolist() == [True, False, False, False]
        assert cells.frame["unassigned_codeword_counts"].dtype == pd.ArrowDtype(pa.uint64())
        assert cells.frame["total_counts"].tolist()[0] == 16

    @pytest.mark.parametrize(("value", "found"), [("NA", "invalid value 'NA'"), ("2.0", "invalid value '2.0'")])
    def test_csv_counts_are_integers(self, tmp_path: Path, value: str, found: str) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(tables="csv"))
        path = bundle.root / "cells.csv"
        lines = path.read_text().splitlines()
        first = lines[1].split(",")
        first[lines[0].replace('"', "").split(",").index("total_counts")] = value
        path.write_text("\n".join([lines[0], ",".join(first), *lines[2:]]) + "\n")

        with pytest.raises(ReaderFormatError) as caught:
            read_cells(TabularSource(ArtifactFile(path), "csv", cell_types("polygon_sets")), context=CELLS)
        assert found in caught.value.found
        assert caught.value.path == path

    def test_csv_record_width(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(tables="csv"))
        path = bundle.root / "cells.csv"
        path.write_text(path.read_text() + "extra,1\n")

        with pytest.raises(ReaderFormatError, match="malformed CSV"):
            read_cells(TabularSource(ArtifactFile(path), "csv", cell_types("polygon_sets")), context=CELLS)


def _assemble(
    tmp_path: Path, profile: fx.Profile, options: fx.Options | None = None
) -> tuple[fx.XeniumFixture, ad.AnnData]:
    bundle = fx.write_xenium_bundle(tmp_path, profile, options)
    cells = read_cells(
        TabularSource(ArtifactFile(tmp_path / "cells.parquet"), "parquet", cell_types(profile.family)), context=CELLS
    )
    store = read_cells_store(
        ArtifactFile(tmp_path / "cells.zarr.zip"),
        profile.family,
        pixel_size=fx.PIXEL_SIZE,
        context=ReaderErrorContext("xenium", "cells.zarr.zip"),
    ).cells
    assert store is not None
    counts = read_counts(_h5(bundle), None, None, context=COUNTS)
    return bundle, build_table(cells, counts, store, None, context=CELLS)


def _store(root: Path, family: Family) -> CellStore:
    context = ReaderErrorContext("xenium", "cells.zarr.zip")
    store = read_cells_store(
        ArtifactFile(root / "cells.zarr.zip"), family, pixel_size=fx.PIXEL_SIZE, context=context
    ).cells
    assert store is not None
    return store


class TestBuildTable:
    """The expression table joins counts, cells and store columns by exact identity."""

    def test_store_columns_for_xoa_2_0(self, tmp_path: Path) -> None:
        bundle, table = _assemble(tmp_path, fx.XOA_2_0)

        obs = cast("pd.DataFrame", table.obs)
        assert table.obs_names.tolist() == list(fx.HEX_IDS)
        # Store columns join the Arrow-backed cells columns until the table is linked.
        np.testing.assert_array_equal(obs["label_id"], [1, 2, 3, 4])
        assert obs["label_id"].dtype == pd.ArrowDtype(pa.uint32())
        # XOA 2.0 parquet lacks nucleus_count and segmentation_method: the store supplies them.
        np.testing.assert_array_equal(obs["nucleus_count"], [1, 1, 2, 0])
        assert obs["nucleus_count"].dtype == pd.ArrowDtype(pa.uint64())
        assert obs["segmentation_method"].tolist() == [fx.SEGMENTATION_METHODS[m] for m in fx.CELL_METHODS]
        # A cell without a nucleus has a NaN centroid, not a missing value.
        assert obs["nucleus_centroid_x"].dtype == pd.ArrowDtype(pa.float64())
        assert np.isnan(obs["nucleus_centroid_x"].iloc[3])
        assert not obs["nucleus_centroid_x"].isna().any()
        np.testing.assert_array_equal(
            table.obsm["spatial"], obs[["x_centroid", "y_centroid"]].to_numpy(dtype=np.float64)
        )
        assert numeric_array(table.obsm["spatial"]).dtype == np.float64
        description = table.uns["spatialdata_io_positions"]["coordinates"]["spatial"]
        assert description["frame"] == "global"
        assert description["position"] == "vendor cell centroid"
        assert description["units"] == "micrometer"
        assert bundle.cell_ids == tuple(obs["cell_id"])

    def test_identity_mismatches_raise(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)
        cells = read_cells(
            TabularSource(ArtifactFile(tmp_path / "cells.parquet"), "parquet", cell_types("polygon_sets")),
            context=CELLS,
        )
        counts = read_counts(_h5(bundle), None, None, context=COUNTS)
        store = read_cells_store(
            ArtifactFile(tmp_path / "cells.zarr.zip"),
            "polygon_sets",
            pixel_size=fx.PIXEL_SIZE,
            context=ReaderErrorContext("x", "y"),
        ).cells
        assert store is not None

        experiment = read_experiment(ArtifactFile(tmp_path / "experiment.xenium"))
        reordered = replace(cells, frame=cells.frame.iloc[::-1].reset_index(drop=True), ids=cells.ids[::-1])
        with pytest.raises(ReaderFormatError, match="differing from the count barcodes"):
            reconcile_cells(reordered, counts.axes, None, experiment=experiment)

        shuffled_store = replace(store, cell_ids=store.cell_ids[::-1])
        with pytest.raises(ReaderFormatError, match=r"differing from cells\.zarr\.zip"):
            reconcile_cells(cells, counts.axes, shuffled_store, experiment=experiment)

        truncated_store = replace(store, cell_ids=store.cell_ids[:-1])
        with pytest.raises(ReaderFormatError, match=r"differing from cells\.zarr\.zip"):
            reconcile_cells(cells, counts.axes, truncated_store, experiment=experiment)

        frame = cells.frame.assign(label_id=1)
        with pytest.raises(ReaderFormatError, match=r"reserved columns \['label_id'\]"):
            build_table(replace(cells, frame=frame), counts, store, None, context=CELLS)

        frame = cells.frame.assign(segmentation_method="other")
        with pytest.raises(ReaderFormatError, match="segmentation_method differing"):
            build_table(replace(cells, frame=frame), counts, store, None, context=CELLS)

    def test_unusable_column_names_are_renamed(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)
        cells = read_cells(
            TabularSource(ArtifactFile(tmp_path / "cells.parquet"), "parquet", cell_types("polygon_sets")),
            context=CELLS,
        )
        counts = read_counts(_h5(bundle), None, None, context=COUNTS)
        store = _store(tmp_path, "polygon_sets")
        # A case variant listed before a reader-relied-on column must not displace it.
        frame = pd.concat(
            [
                pd.DataFrame({"Cell_Area": 1.0, "my note": "x", "Label_ID": 2, "_index": 3}, index=cells.frame.index),
                cells.frame,
            ],
            axis=1,
        )

        with pytest.warns(UserWarning, match=r"xenium: the cells table header has column names") as caught:
            table = build_table(replace(cells, frame=frame), counts, store, None, context=CELLS)

        assert str(caught[0].message) == (
            "xenium: the cells table header has column names that a SpatialData table does not accept; using "
            "'Cell_Area' -> 'Cell_Area_1', 'my note' -> 'my_note', 'Label_ID' -> 'Label_ID_1', '_index' -> 'index'. "
            "Rename the source columns to choose the names explicitly."
        )
        obs = cast("pd.DataFrame", table.obs)
        assert list(obs.columns[:4]) == ["Cell_Area_1", "my_note", "Label_ID_1", "index"]
        np.testing.assert_array_equal(obs["cell_area"], cells.frame["cell_area"])
        np.testing.assert_array_equal(obs["label_id"], [1, 2, 3, 4])
        assert list(cells.frame.columns) == list(frame.columns[4:])

    def test_analysis_annotates_the_table(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)
        cells = read_cells(
            TabularSource(ArtifactFile(tmp_path / "cells.parquet"), "parquet", cell_types("polygon_sets")),
            context=CELLS,
        )
        counts = read_counts(_h5(bundle), None, None, context=COUNTS)
        clusters = pd.Categorical.from_codes([0, 1, 0, -1], categories=pd.Index(["1", "2"], dtype="str"))
        projection = np.arange(8, dtype=np.float64).reshape(4, 2)
        analysis = Analysis({"graphclust": clusters, "Region": clusters, "_index": clusters}, {"pca_m": projection}, {})

        with pytest.warns(UserWarning, match=r"'Region' -> 'Region_1', '_index' -> 'index'"):
            table = build_table(cells, counts, None, analysis, context=CELLS)

        obs = cast("pd.DataFrame", table.obs)
        assert list(obs.columns[-3:]) == ["graphclust", "Region_1", "index"]
        assert obs["graphclust"].cat.codes.tolist() == [0, 1, 0, -1]
        np.testing.assert_array_equal(table.obsm["pca_m"], projection)

        shadowing = Analysis({"cell_area": clusters}, {}, {})
        with pytest.raises(
            ReaderFormatError, match=r"clusterings \['cell_area'\] named like cell annotations"
        ) as error:
            build_table(cells, counts, None, shadowing, context=CELLS)
        assert error.value.context == ReaderErrorContext("xenium", "analysis", "6.0.0")

    def test_integer_ids_compare_as_canonical_decimal(self, tmp_path: Path) -> None:
        _, table = _assemble(tmp_path, fx.XOA_1_0)

        assert table.obs_names.tolist() == ["1", "2", "3", "4"]
        assert cast("pd.DataFrame", table.obs)["cell_id"].tolist() == [1, 2, 3, 4]


class TestLinkTable:
    """Linkage targets one element and validates exact instance membership."""

    @pytest.mark.parametrize(
        ("target", "instance_key", "expected"),
        [
            ("cell_labels", "label_id", pd.Index(np.arange(1, 5, dtype=np.uint32))),
            ("cell_boundaries", "cell_id", pd.Index(fx.HEX_IDS)),
        ],
    )
    def test_targets(self, tmp_path: Path, target: TableTarget, instance_key: str, expected: pd.Index) -> None:
        _, table = _assemble(tmp_path, fx.XOA_3_0)

        native = table.obsm["spatial"]
        expression = table.X
        linked = link_table(table, target, expected, context=TABLE)
        assert linked is table
        assert linked.obsm["spatial"] is native
        assert linked.X is expression

        assert get_table_keys(linked) == (target, "region", instance_key)
        assert isinstance(linked.X, sparse.csr_array)
        obs = cast("pd.DataFrame", linked.obs)
        assert not any(isinstance(dtype, pd.ArrowDtype) for dtype in obs.dtypes)

    def test_unlinked(self, tmp_path: Path) -> None:
        _, table = _assemble(tmp_path, fx.XOA_3_0)

        unlinked = link_table(table, None, None, context=TABLE)

        assert "spatialdata_attrs" not in unlinked.uns
        assert "region" not in unlinked.obs

    def test_membership_is_exact(self, tmp_path: Path) -> None:
        _, table = _assemble(tmp_path, fx.XOA_3_0)

        with pytest.raises(ReaderFormatError, match="exact target-instance membership"):
            link_table(table, "cell_labels", pd.Index(np.arange(1, 4, dtype=np.uint32)), context=TABLE)
