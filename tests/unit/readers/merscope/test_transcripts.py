"""Projected MERSCOPE source blocks and deferred public point construction."""

from __future__ import annotations

import pickle
import warnings
from functools import partial
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from dask.callbacks import Callback
from numpy.testing import assert_array_equal
from spatialdata.transformations import Identity, get_transformation

import spatialdata_io.readers.merscope._transcripts as transcript_module
from spatialdata_io.readers._utils.csv import blocks as csv_blocks
from spatialdata_io.readers._utils.csv.blocks import read_csv_blocks
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.merscope._layout import TranscriptSource
from spatialdata_io.readers.merscope._schemas import STRING_DTYPE, transcript_types
from spatialdata_io.readers.merscope._transcripts import (
    build_transcripts,
    normalize_transcript_partition,
    project_transcripts,
)

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture

_FEATURES = ("GeneB", "Gene,A", "Undetected")
_POPULATION = pd.Index(["9007199254740993"])


def _write_source(
    path: Path,
    *,
    assignment: Literal["current", "original"] = "current",
    last_gene: str = '"Gene,A"',
    last_cell: str = "-1",
) -> TranscriptSource:
    """Write quoted genes, an ignored source index, and projected annotations."""
    records = [",gene,global_x,global_y,global_z,cell_id,fov,barcode_id,transcript_id,x,y,ignored\n"]
    records.extend(f"{i},GeneB,1.5,2.5,2,9007199254740993,0,1,ENST.1,100,200,annotation\n" for i in range(39))
    records.append(f"39,{last_gene},1.5,2.5,2,{last_cell},0,1,ENST.1,100,200,annotation\n")
    path.write_text("".join(records), encoding="utf-8")
    vocabulary = ArtifactFile(path.parent / "cell_by_gene.csv")
    vocabulary.write_text('cell,GeneB,"Gene,A",Undetected\n', encoding="utf-8")
    return TranscriptSource(ArtifactFile(path), vocabulary, assignment)


class TestReadTranscripts:
    """Check physical XY, exact identities, projection and path-backed execution."""

    def test_constructs_known_categories_without_tasks_and_serializes(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        source = _write_source(tmp_path / "transcripts.csv")
        mocker.patch.object(transcript_module, "read_csv_blocks", partial(read_csv_blocks, block_bytes=256))
        tasks = mocker.Mock()
        initial_filters = list(warnings.filters)
        with Callback(posttask=tasks):
            points = build_transcripts(
                source, project_transcripts(source.path), features=_FEATURES, cell_population=_POPULATION
            )

        tasks.assert_not_called()
        assert warnings.filters == initial_filters
        assert points.npartitions > 1
        assert points["gene"].cat.known
        assert points["gene"].cat.categories.tolist() == list(_FEATURES)
        assert points.dtypes["x"] == np.dtype(np.float64)
        assert points.dtypes["y"] == np.dtype(np.float64)
        assert set(points.columns) == {"gene", "x", "y", "z_raw", "cell_id", "fov", "barcode_id", "transcript_id"}
        assert get_transformation(points, to_coordinate_system="global") == Identity()

        restored = pickle.loads(pickle.dumps(points))  # noqa: S301, RUF100 - Test-owned path-backed graph.
        result = restored.compute()
        assert result.index.is_unique
        pd.testing.assert_frame_equal(result[["x"]].join(result[["gene"]]), result[["x", "gene"]])
        assert result["gene"].tolist() == ["GeneB"] * 39 + ["Gene,A"]
        assert result["cell_id"].tolist() == ["9007199254740993"] * 39 + ["-1"]
        assert result["transcript_id"].tolist() == ["ENST.1"] * 40
        assert_array_equal(result[["x", "y"]], np.tile([1.5, 2.5], (40, 1)))
        assert result["z_raw"].tolist() == [2] * 40

    def test_annotation_types_and_text_identity(self, tmp_path: Path) -> None:
        source = _write_source(tmp_path / "transcripts.csv")
        # Vizgen documents global_z as a float; files print it as 0.0.
        source.path.write_text(
            "gene,global_x,global_y,global_z,cell_id,fov,barcode_id,transcript_id\n"
            f"GeneB,1,2,0.0,007,{2**64 - 1},{2**64 - 1},007\n",
            encoding="utf-8",
        )
        points = build_transcripts(
            source, project_transcripts(source.path), features=_FEATURES, cell_population=pd.Index(["007"])
        )
        result = points.compute()
        assert result["cell_id"].tolist() == ["007"]
        assert result["transcript_id"].tolist() == ["007"]
        for name, dtype, value in (
            ("z_raw", "double[pyarrow]", 0.0),
            ("fov", "uint64[pyarrow]", 2**64 - 1),
            ("barcode_id", "uint64[pyarrow]", 2**64 - 1),
        ):
            assert str(result[name].dtype) == dtype
            assert points._meta[name].dtype == result[name].dtype
            assert result[name].tolist() == [value]

    def test_bad_integer_index_fails_lazily(self, tmp_path: Path) -> None:
        source = _write_source(tmp_path / "transcripts.csv")
        source.path.write_text("gene,global_x,global_y,fov\nGeneB,1,2,2.0\n", encoding="utf-8")
        points = build_transcripts(source, project_transcripts(source.path), features=_FEATURES, cell_population=None)
        with pytest.raises(ReaderFormatError):
            points.compute()

    def test_original_assignments_are_explicit_annotations(self, tmp_path: Path) -> None:
        source = _write_source(tmp_path / "transcripts.csv", assignment="original")
        points = build_transcripts(source, project_transcripts(source.path), features=_FEATURES, cell_population=None)
        result = points.compute()
        assert "cell_id" not in result
        assert result["original_cell_id"].tolist() == ["9007199254740993"] * 39 + ["-1"]

    def test_header_only_input_has_typed_empty_points_without_optional_annotations(self, tmp_path: Path) -> None:
        source = _write_source(tmp_path / "transcripts.csv")
        source.path.write_text("gene,global_x,global_y\n", encoding="utf-8")
        points = build_transcripts(source, project_transcripts(source.path), features=_FEATURES, cell_population=None)
        assert set(points.columns) == {"gene", "x", "y"}
        assert points.compute().empty

    @pytest.mark.parametrize("assignment", ["current", "original"])
    def test_populated_source_without_cell_column_has_no_instance_linkage(
        self, tmp_path: Path, assignment: Literal["current", "original"]
    ) -> None:
        source = _write_source(tmp_path / "transcripts.csv", assignment=assignment)
        source.path.write_text('gene,global_x,global_y\nGeneB,1.5,2.5\n"Gene,A",3.5,4.5\n', encoding="utf-8")
        points = build_transcripts(
            source, project_transcripts(source.path), features=_FEATURES, cell_population=_POPULATION
        )
        assert set(points.columns) == {"gene", "x", "y"}
        # SpatialData attaches metadata dynamically; Dask stubs type attrs as a method.
        attributes = cast("dict[str, dict[str, str]]", points.attrs)
        assert attributes["spatialdata_attrs"] == {"feature_key": "gene"}
        result = points.compute()
        assert result["gene"].tolist() == ["GeneB", "Gene,A"]
        assert_array_equal(result[["x", "y"]], [[1.5, 2.5], [3.5, 4.5]])

    @pytest.mark.parametrize(
        ("gene", "cell", "message"),
        [("Unknown", "-1", r"unknown gene values \['Unknown'\]"), ("GeneB", "9002", "unknown assigned")],
    )
    def test_invalid_later_partition_does_not_execute_with_first_partition(
        self, tmp_path: Path, mocker: MockerFixture, gene: str, cell: str, message: str
    ) -> None:
        source = _write_source(tmp_path / "transcripts.csv", last_gene=gene, last_cell=cell)
        mocker.patch.object(transcript_module, "read_csv_blocks", partial(read_csv_blocks, block_bytes=256))
        points = build_transcripts(
            source, project_transcripts(source.path), features=_FEATURES, cell_population=_POPULATION
        )
        assert points.npartitions > 1
        first = points.partitions[0].compute()
        assert set(first["gene"]) == {"GeneB"}
        with pytest.raises(ReaderFormatError, match=message) as caught:
            points.partitions[-1].compute()
        assert caught.value.path == source.path
        assert caught.value.context == ReaderErrorContext("merscope", "transcripts")

    def test_malformed_header_fails_before_block_discovery(self, tmp_path: Path, mocker: MockerFixture) -> None:
        source = _write_source(tmp_path / "transcripts.csv")
        source.path.write_bytes(b'"gene,global_x,global_y\n')
        parser = mocker.spy(transcript_module, "read_csv_blocks")
        with pytest.raises(ReaderFormatError, match="malformed CSV"):
            _ = build_transcripts(source, project_transcripts(source.path), features=_FEATURES, cell_population=None)
        parser.assert_not_called()

    def test_projection_cannot_hide_bad_record_width(self, tmp_path: Path, mocker: MockerFixture) -> None:
        source = _write_source(tmp_path / "transcripts.csv")
        with source.path.open("a", encoding="utf-8") as output:
            output.write("40,GeneB,1,2\n")
        mocker.patch.object(transcript_module, "read_csv_blocks", partial(read_csv_blocks, block_bytes=256))
        points = build_transcripts(source, project_transcripts(source.path), features=_FEATURES, cell_population=None)
        assert not points.partitions[0].compute().empty
        with pytest.raises(ReaderFormatError, match="malformed CSV"):
            points.partitions[-1].compute()

    def test_model_failure_restores_warning_filters(self, tmp_path: Path, mocker: MockerFixture) -> None:
        source = _write_source(tmp_path / "transcripts.csv")
        parser = mocker.patch.object(transcript_module.PointsModel, "parse", side_effect=RuntimeError("injected"))
        initial = list(warnings.filters)
        with pytest.raises(RuntimeError, match="injected"):
            _ = build_transcripts(source, project_transcripts(source.path), features=_FEATURES, cell_population=None)
        assert warnings.filters == initial
        parser.assert_called_once()
        assert parser.call_args.kwargs["sort"] is False

    def test_never_samples_data_records_at_construction(self, tmp_path: Path, mocker: MockerFixture) -> None:
        source = _write_source(tmp_path / "transcripts.csv")
        source.path.write_text(
            "gene,global_x,global_y,ignored\nGeneB,0.10000000000000002,2," + "a" * (128 * 1024) + "\n",
            encoding="utf-8",
        )
        parser = mocker.spy(csv_blocks, "_read_block")
        points = build_transcripts(source, project_transcripts(source.path), features=_FEATURES, cell_population=None)
        parser.assert_not_called()
        result = points.compute()
        assert "ignored" not in result
        assert result["x"].iloc[0] == float("0.10000000000000002")

    def test_literal_glob_characters_in_source_path(self, tmp_path: Path) -> None:
        root = tmp_path / "[region]*?"
        root.mkdir()
        source = _write_source(root / "transcripts.csv")
        result = build_transcripts(
            source, project_transcripts(source.path), features=_FEATURES, cell_population=None
        ).compute()
        assert len(result) == 40


class TestNormalizeTranscriptPartition:
    """Validate only executed events and preserve assignment provenance."""

    @pytest.mark.parametrize("assignment", ["current", "original"])
    def test_output(self, tmp_path: Path, assignment: Literal["current", "original"]) -> None:
        frame = pd.DataFrame(
            {
                "gene": ["B", "A"],
                "global_x": [".10000000000000002", "2"],
                "global_y": ["3", "4"],
                "global_z": ["0.0", "2.5"],
                "cell_id": ["-1", str(2**63 + 1)],
                "fov": ["0", "1"],
                "barcode_id": ["2", "3"],
                "transcript_id": ["ENST001.3", "123"],
            },
            dtype=STRING_DTYPE,
        )
        types = transcript_types(frame.columns.tolist(), ArtifactFile(tmp_path / "tx.csv"))
        frame = pa.Table.from_pandas(frame).cast(pa.schema(list(types.items()))).to_pandas(types_mapper=pd.ArrowDtype)
        result = normalize_transcript_partition(
            frame,
            features=pd.Index(["A", "B", "Blank-1"]),
            path=ArtifactFile(tmp_path / "tx.csv"),
            assignment=assignment,
            cell_population=pd.Index([str(2**63 + 1)], dtype=STRING_DTYPE),
        )
        assert result["gene"].cat.categories.tolist() == ["A", "B", "Blank-1"]
        assert result["x"].dtype == np.dtype(np.float64)
        assert result["x"].iloc[0] == 0.10000000000000002
        assert result["gene"].tolist() == ["B", "A"]
        assert result["z_raw"].dtype == pd.ArrowDtype(pa.float64())
        assert result["z_raw"].tolist() == [0.0, 2.5]
        assert result["original_cell_id" if assignment == "original" else "cell_id"].tolist() == ["-1", str(2**63 + 1)]
        assert result["transcript_id"].tolist() == ["ENST001.3", "123"]

    @pytest.mark.parametrize(
        ("column", "value"),
        [("gene", "Unknown"), ("transcript_id", ""), ("cell_id", "other")],
    )
    def test_invalid(self, tmp_path: Path, column: str, value: str) -> None:
        frame = pd.DataFrame({"gene": ["A"], "global_x": ["1"], "global_y": ["2"], column: [value]}, dtype=STRING_DTYPE)
        types = transcript_types(frame.columns.tolist(), ArtifactFile(tmp_path / "tx.csv"))
        frame = pa.Table.from_pandas(frame).cast(pa.schema(list(types.items()))).to_pandas(types_mapper=pd.ArrowDtype)
        with pytest.raises(ReaderFormatError):
            normalize_transcript_partition(
                frame,
                features=pd.Index(["A"]),
                path=ArtifactFile(tmp_path / "tx.csv"),
                assignment="current",
                cell_population=pd.Index(["a"], dtype=STRING_DTYPE),
            )

    def test_empty(self, tmp_path: Path) -> None:
        frame = pa.table(
            {
                "gene": pa.array([], pa.string()),
                "global_x": pa.array([], pa.float64()),
                "global_y": pa.array([], pa.float64()),
            }
        ).to_pandas(types_mapper=pd.ArrowDtype)
        assert normalize_transcript_partition(
            frame, features=pd.Index(["A"]), path=ArtifactFile(tmp_path / "tx.csv"), assignment="current"
        ).empty
