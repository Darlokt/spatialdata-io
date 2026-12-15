"""Lazy transcript points: projection, partitions, known categories and per-task validation."""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import pytest
from dask.callbacks import Callback
from spatialdata.models import PointsModel
from spatialdata.transformations import Identity, get_transformation

from spatialdata_io.readers._utils.csv import blocks
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.xenium import _transcripts
from spatialdata_io.readers.xenium._layout import TabularSource
from spatialdata_io.readers.xenium._schemas import id_index, transcript_types
from spatialdata_io.readers.xenium._transcripts import read_transcripts
from tests.integration.readers.xenium import _fixtures as fx

if TYPE_CHECKING:
    from pathlib import Path

    import dask.dataframe as dd
    from pytest_mock import MockerFixture

COLUMNS_1_0 = ["transcript_id", "cell_id", "overlaps_nucleus", "feature_name", "x", "y", "z", "qv"]
COLUMNS_3_0 = [*COLUMNS_1_0, "fov_name", "nucleus_distance", "codeword_index", "codeword_category", "is_gene"]
_COORDINATE_SOURCES = {"x": "x_location", "y": "y_location", "z": "z_location"}
CONTEXT = ReaderErrorContext("xenium", "transcripts", "5.0.0")


def _cells(bundle: fx.XeniumFixture) -> pd.Index:
    if bundle.profile.family == "integer_ids":
        return pd.Index(np.asarray(bundle.cell_ids, dtype=np.int64))
    return pd.Index(bundle.cell_ids, dtype="str")


def _read(bundle: fx.XeniumFixture, kind: str = "parquet") -> dd.DataFrame:
    source = TabularSource(
        ArtifactFile(bundle.root / f"transcripts.{kind}"),
        "parquet" if kind == "parquet" else "csv",
        transcript_types(bundle.profile.family),
    )
    return read_transcripts(
        source,
        bundle.profile.family,
        features=pd.Index(bundle.features, dtype="str"),
        feature_path=bundle.root / "cell_feature_matrix.h5",
        cells=_cells(bundle),
        context=CONTEXT,
    )


def _expected_cell_ids(bundle: fx.XeniumFixture) -> list[object]:
    unassigned: object = -1 if bundle.profile.family == "integer_ids" else "UNASSIGNED"
    return [bundle.cell_ids[cell] if cell >= 0 else unassigned for cell in bundle.transcripts.cell_index]


def _rewrite(path: Path, column: str, values: pa.Array) -> None:
    """Replace one column and keep the row-group layout of the file."""
    rows = pq.read_metadata(path).row_group(0).num_rows
    table = pq.read_table(path)
    pq.write_table(table.set_column(table.column_names.index(column), column, values), path, row_group_size=rows)


class TestReadTranscripts:
    """Points stay lazy and reproduce every projected source row in file order."""

    @pytest.mark.parametrize("profile", [fx.XOA_1_0, fx.XOA_1_3, fx.XOA_3_0])
    def test_multichunk_normalization_preserves_exact_columns(self, tmp_path: Path, profile: fx.Profile) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, profile)
        source = TabularSource(
            ArtifactFile(bundle.root / "transcripts.parquet"), "parquet", transcript_types(profile.family)
        )
        table = pq.read_table(source.file)
        spec = _transcripts._Partitioning(
            source,
            tuple((name, source.types.field(name).type) for name in table.column_names),
            pd.Index(bundle.features, dtype="str"),
            _cells(bundle),
            -1 if profile.family == "integer_ids" else "UNASSIGNED",
            CONTEXT,
        )
        expected = _read(bundle).compute()
        result = _transcripts._normalize(pa.concat_tables([table, table]), spec)
        pd.testing.assert_frame_equal(result, pd.concat([expected, expected], ignore_index=True))

    def test_csv_declared_types_preserve_numeric_text_and_single_rounding(self, tmp_path: Path) -> None:
        path = tmp_path / "transcripts.csv"
        path.write_text(
            "transcript_id,cell_id,overlaps_nucleus,feature_name,x_location,y_location,z_location,qv\n"
            "9223372036854775809,010,0,007,1.000000059604644776257986738,0,0,20\n"
        )
        source = TabularSource(ArtifactFile(path), "csv", transcript_types("hex_ids"))

        points = read_transcripts(
            source,
            "hex_ids",
            features=pd.Index(["007"]),
            feature_path=tmp_path / "matrix.h5",
            cells=pd.Index(["010"]),
            context=CONTEXT,
        )
        frame = points.compute()

        assert frame["transcript_id"].tolist() == [2**63 + 1]
        assert frame["cell_id"].tolist() == ["010"]
        assert frame["feature_name"].tolist() == ["007"]
        np.testing.assert_array_equal(frame["x"].to_numpy(), [np.nextafter(np.float32(1), np.float32(2))])

    @pytest.mark.parametrize(
        ("profile", "columns"),
        [
            (fx.XOA_1_0, COLUMNS_1_0),
            (fx.XOA_1_3, [*COLUMNS_1_0, "fov_name", "nucleus_distance"]),
            (fx.XOA_3_0, COLUMNS_3_0),
        ],
        ids=["integer-binary-names", "binary-ids", "polygon-sets"],
    )
    def test_values_types_and_laziness(self, tmp_path: Path, profile: fx.Profile, columns: list[str]) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, profile)
        tasks: list[object] = []

        with Callback(posttask=lambda *args: tasks.append(args)):
            points = _read(bundle)

        assert tasks == []
        assert list(points.columns) == columns
        assert points["feature_name"].cat.known
        assert points["feature_name"].cat.categories.tolist() == list(bundle.features)
        model_attrs = points.attrs["spatialdata_attrs"]  # pyrefly: ignore[unsupported-operation] - Dask types attrs as a method.
        assert model_attrs == {"feature_key": "feature_name", "instance_key": "cell_id"}
        assert isinstance(get_transformation(points, to_coordinate_system="global"), Identity)
        PointsModel.validate(points)

        frame = points.compute()
        truth = bundle.transcripts
        assert frame.index.equals(pd.RangeIndex(len(truth.x)))
        np.testing.assert_array_equal(frame["transcript_id"].to_numpy(), truth.transcript_id)
        np.testing.assert_array_equal(frame["x"].to_numpy(), truth.x)
        np.testing.assert_array_equal(frame["y"].to_numpy(), truth.y)
        np.testing.assert_array_equal(frame["z"].to_numpy(), truth.z)
        np.testing.assert_array_equal(frame["qv"].to_numpy(), truth.qv)
        np.testing.assert_array_equal(frame["overlaps_nucleus"].to_numpy(), truth.overlaps_nucleus)
        # PointsModel requires NumPy coordinates; every other column stays Arrow-backed.
        assert frame["x"].dtype == np.float32
        assert frame["transcript_id"].dtype == pd.ArrowDtype(pa.uint64())
        assert frame["overlaps_nucleus"].dtype == pd.ArrowDtype(pa.uint8())
        assert frame["qv"].dtype == pd.ArrowDtype(pa.float32())
        assert frame["feature_name"].tolist() == [bundle.features[index] for index in truth.feature_index]
        assert frame["cell_id"].tolist() == _expected_cell_ids(bundle)
        expected_ids = pa.int64() if profile.family == "integer_ids" else pa.string()
        assert frame["cell_id"].dtype == pd.ArrowDtype(expected_ids)

    def test_row_group_partitions_have_global_divisions(self, tmp_path: Path, mocker: MockerFixture) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(transcript_row_group=7))
        whole = _read(fx.write_xenium_bundle(tmp_path / "whole", fx.XOA_3_0)).compute()

        # Tasks capture the function when the graph is built.
        reads = mocker.spy(_transcripts, "_read_row_group")
        points = _read(bundle)
        third = points.get_partition(2).compute()

        assert points.npartitions == 4
        assert points.divisions == (0, 7, 14, 21, 27)
        assert reads.call_count == 1
        pd.testing.assert_frame_equal(third, whole.iloc[14:21])
        pd.testing.assert_frame_equal(points.compute(), whole)

    # Blocks smaller than one record leave empty blocks between record boundaries.
    @pytest.mark.parametrize("profile", [fx.XOA_1_0, fx.XOA_3_0], ids=["integer-ids", "hex-ids"])
    @pytest.mark.parametrize("block_bytes", [64, 256])
    def test_csv_blocks_equal_parquet(
        self, tmp_path: Path, mocker: MockerFixture, profile: fx.Profile, block_bytes: int
    ) -> None:
        mocker.patch.object(_transcripts, "_BLOCK_BYTES", block_bytes)
        parquet = _read(fx.write_xenium_bundle(tmp_path / "parquet", profile)).compute()
        bundle = fx.write_xenium_bundle(tmp_path / "csv", profile, fx.Options(transcripts="csv"))

        points = _read(bundle, "csv")

        assert points.npartitions > 1
        assert not points.known_divisions
        frame = points.compute()
        pd.testing.assert_frame_equal(frame.reset_index(drop=True), parquet, check_exact=True)
        assert frame.index.is_unique
        pd.testing.assert_frame_equal(frame[["x"]].join(frame[["transcript_id"]]), frame[["x", "transcript_id"]])

    def test_csv_row_labels_survive_partition_selection_and_duplicate_ids(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)
        path = bundle.root / "transcripts.parquet"
        source = pq.read_table(path)
        # Put the same exact uint64 value into the first and last data blocks.
        identifiers = pa.array([2**64 - 1] * source.num_rows, pa.uint64())
        pacsv.write_csv(
            source.set_column(source.column_names.index("transcript_id"), "transcript_id", identifiers),
            bundle.root / "transcripts.csv",
        )
        mocker.patch.object(_transcripts, "_BLOCK_BYTES", 256)
        reads = mocker.spy(blocks, "_read_block")
        tasks: list[object] = []
        with Callback(posttask=lambda *args: tasks.append(args)):
            points = _read(bundle, "csv")
        assert tasks == []

        last = points.get_partition(points.npartitions - 1).compute()
        assert reads.call_count == 1
        assert not last.empty

        frame = points.compute()
        assert frame.index.is_unique
        pd.testing.assert_frame_equal(last, frame.loc[last.index])
        assert frame["transcript_id"].tolist() == identifiers.to_pylist()

    def test_projects_documented_columns_only(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)
        path = bundle.root / "transcripts.parquet"
        table = pq.read_table(path)
        pq.write_table(table.append_column("vendor_extra", pa.array(["x"] * table.num_rows)), path)

        assert list(_read(bundle).columns) == COLUMNS_3_0

    def test_empty_source_has_typed_columns(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)
        path = bundle.root / "transcripts.parquet"
        pq.write_table(pq.read_table(path).slice(0, 0), path)

        frame = _read(bundle).compute()

        assert frame.empty
        assert list(frame.columns) == COLUMNS_3_0
        assert frame["x"].dtype == np.float32

    @pytest.mark.parametrize(
        ("column", "values", "match"),
        [
            ("feature_name", ["NOT_IN_PANEL"], r"unknown feature_name values \['NOT_IN_PANEL'\]"),
            ("cell_id", ["zzzzzzzz-1", "zzzzzzzz-1"], r"unknown cell_id values \['zzzzzzzz-1'\]"),
            ("x_location", [np.inf], "nonfinite x_location values"),
            ("qv", [None], r"missing values in \['qv'\]"),
            ("qv", [np.nan], "nonfinite qv values"),
            ("nucleus_distance", [-np.inf], "nonfinite nucleus_distance values"),
        ],
        ids=["feature", "cell", "nonfinite", "null", "nan-qv", "infinite-distance"],
    )
    def test_invalid_rows_raise_when_computed(
        self, tmp_path: Path, column: str, values: list[object], match: str
    ) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(transcript_row_group=7))
        path = bundle.root / "transcripts.parquet"
        source = pq.read_table(path)[column]
        replaced = values + source.to_pylist()[len(values) :]
        _rewrite(path, column, pa.array(replaced, source.type))

        points = _read(bundle)

        # Only the partition holding the defect fails.
        points.get_partition(1).compute()
        with pytest.raises(ReaderFormatError, match=match) as caught:
            points.get_partition(0).compute()
        assert caught.value.context == CONTEXT

    @pytest.mark.parametrize("kind", ["csv", "parquet"])
    def test_overlap_flag_is_checked_in_its_own_partition(
        self, tmp_path: Path, mocker: MockerFixture, kind: str
    ) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(transcript_row_group=3))
        path = bundle.root / "transcripts.parquet"
        flags = pq.read_table(path)["overlaps_nucleus"].to_pylist()
        flags[-1] = 2
        _rewrite(path, "overlaps_nucleus", pa.array(flags, pa.uint8()))
        if kind == "csv":
            pacsv.write_csv(pq.read_table(path), bundle.root / "transcripts.csv")
            mocker.patch.object(_transcripts, "_BLOCK_BYTES", 256)
        points = _read(bundle, kind)
        assert points.npartitions > 1
        points.get_partition(0).compute()
        with pytest.raises(ReaderFormatError, match="nonbinary overlaps_nucleus"):
            points.get_partition(points.npartitions - 1).compute()

    @pytest.mark.parametrize("kind", ["csv", "parquet"])
    def test_codeword_index_keeps_zero_and_uint32_unknown_sentinel(self, tmp_path: Path, kind: str) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)
        path = bundle.root / "transcripts.parquet"
        values = pq.read_table(path)["codeword_index"].to_pylist()
        _rewrite(path, "codeword_index", pa.array([0, 2**32 - 1, *values[2:]], pa.uint32()))
        if kind == "csv":
            pacsv.write_csv(pq.read_table(path), bundle.root / "transcripts.csv")
        frame = _read(bundle, kind).compute()
        assert frame["codeword_index"].dtype == pd.ArrowDtype(pa.uint32())
        assert frame["codeword_index"].iloc[:2].tolist() == [0, 2**32 - 1]

    @pytest.mark.parametrize("value", [-1, 2**32])
    def test_codeword_index_rejects_negative_and_overflow(self, tmp_path: Path, value: int) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)
        path = bundle.root / "transcripts.parquet"
        values = pq.read_table(path)["codeword_index"].to_pylist()
        _rewrite(path, "codeword_index", pa.array([value, *values[1:]], pa.int64()))
        with pytest.raises(ReaderFormatError, match="codeword_index"):
            _read(bundle).compute()

    def test_signed_assignments_use_unsigned_vocabulary_without_rounding(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_1_0)
        path = bundle.root / "transcripts.parquet"
        table = pq.read_table(path)
        ids = table["cell_id"].to_pylist()
        ids[:3] = [2**63 - 1, 2**63 - 2, -1]
        _rewrite(path, "cell_id", pa.array(ids, pa.int64()))
        source = TabularSource(ArtifactFile(path), "parquet", transcript_types("integer_ids"))
        cells = id_index(pa.array([1, 2, 3, 4, 2**63 - 1, 2**63 - 2, 2**64 - 1], pa.uint64()))
        points = read_transcripts(
            source,
            "integer_ids",
            features=pd.Index(bundle.features),
            feature_path=bundle.root / "cell_feature_matrix.h5",
            cells=cells,
            context=CONTEXT,
        )
        frame = points.compute()
        assert frame["cell_id"].iloc[:3].tolist() == [2**63 - 1, 2**63 - 2, -1]
        assert frame["cell_id"].dtype == pd.ArrowDtype(pa.int64())
        _rewrite(path, "cell_id", pa.array([2**63 - 3, *ids[1:]], pa.int64()))
        with pytest.raises(ReaderFormatError, match="unknown cell_id"):
            read_transcripts(
                source,
                "integer_ids",
                features=pd.Index(bundle.features),
                feature_path=bundle.root / "cell_feature_matrix.h5",
                cells=cells,
                context=CONTEXT,
            ).compute()

    # Arrow's int64 grammar reads 0xffffffffffffffff as -1, the unassigned sentinel.
    @pytest.mark.parametrize(
        ("token", "expected"),
        [("-1", -1), ("0003", 3), ("0xffffffffffffffff", None), ("0x3", None), ("+3", None)],
    )
    def test_csv_integer_cell_ids_are_decimal(self, tmp_path: Path, token: str, expected: int | None) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_1_0, fx.Options(transcripts="csv"))
        path = bundle.root / "transcripts.csv"
        header, first, rest = path.read_text().split("\n", 2)
        fields = first.split(",")
        fields[header.split(",").index('"cell_id"')] = token
        path.write_text("\n".join([header, ",".join(fields), rest]))
        points = _read(bundle, "csv")

        if expected is None:
            with pytest.raises(ReaderFormatError, match="decimal digits or -1") as caught:
                points.compute()
            assert caught.value.context == CONTEXT
        else:
            frame = points.compute()
            assert frame["cell_id"].dtype == pd.ArrowDtype(pa.int64())
            assert frame["cell_id"].iloc[0] == expected

    def test_integer_sentinel_needs_integer_ids(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_1_0)
        path = bundle.root / "transcripts.parquet"
        ids = pq.read_table(path)["cell_id"].to_pylist()
        _rewrite(path, "cell_id", pa.array([-2, *ids[1:]], pa.int32()))

        with pytest.raises(ReaderFormatError, match=r"unknown cell_id values \[-2\]"):
            _read(bundle).compute()

    def test_invalid_binary_feature_names(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_1_0)
        path = bundle.root / "transcripts.parquet"
        names = pq.read_table(path)["feature_name"].to_pylist()
        _rewrite(path, "feature_name", pa.array([b"\xff", *names[1:]], pa.binary()))

        with pytest.raises(ReaderFormatError, match="UTF-8"):
            _read(bundle).compute()

    def test_malformed_csv_records_raise(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(transcripts="csv"))
        path = bundle.root / "transcripts.csv"
        path.write_text(path.read_text() + "1,2\n")

        with pytest.raises(ReaderFormatError, match="malformed CSV") as caught:
            _read(bundle, "csv").compute()
        assert caught.value.context == CONTEXT

    # CSV has no null spelling: an empty numeric field is malformed, and NaN text is a nonfinite number.
    @pytest.mark.parametrize(
        ("value", "match"),
        [("", r"malformed CSV .*invalid value ''"), ("NaN", "nonfinite qv")],
        ids=["empty", "nan"],
    )
    def test_csv_numeric_fields_hold_finite_numbers(self, tmp_path: Path, value: str, match: str) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(transcripts="csv"))
        path = bundle.root / "transcripts.csv"
        header, first, rest = path.read_text().split("\n", 2)
        fields = first.split(",")
        fields[header.split(",").index('"qv"')] = value
        path.write_text("\n".join([header, ",".join(fields), rest]))

        with pytest.raises(ReaderFormatError, match=match):
            _read(bundle, "csv").compute()

    def test_missing_documented_column(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)
        path = bundle.root / "transcripts.parquet"
        pq.write_table(pq.read_table(path).drop_columns(["qv"]), path)

        with pytest.raises(ReaderFormatError, match="qv"):
            _ = _read(bundle)

    @pytest.mark.parametrize("kind", ["csv", "parquet"])
    def test_graph_is_serializable_and_shares_cell_ids(
        self, tmp_path: Path, mocker: MockerFixture, kind: Literal["csv", "parquet"]
    ) -> None:
        mocker.patch.object(_transcripts, "_BLOCK_BYTES", 256)
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(transcripts=kind, transcript_row_group=7))
        points = _read(bundle, kind)

        graph = dict(points.__dask_graph__())

        assert pickle.loads(pickle.dumps(graph)).keys() == graph.keys()  # noqa: S301, RUF100 - Test-owned graph.
        # Workers receive individual tasks. Only one should carry the full barcode vocabulary.
        assert points.npartitions > 1
        barcode = fx.HEX_IDS[0].encode()
        assert sum(barcode in pickle.dumps(task) for task in graph.values()) == 1
