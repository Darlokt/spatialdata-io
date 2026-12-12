"""Typed Pyxa source projections and validation domains."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyarrow as pa
import pytest

from spatialdata_io.experimental.pyxa._schemas import (
    BOUNDARY_TYPES,
    COUNTS_CONTEXT,
    METADATA_TYPES,
    STUDIO_TYPES,
    TRANSCRIPT_TYPES,
    BoundarySource,
    bind_counts,
    bind_metadata,
    bind_studio,
    bind_transcripts,
    boundary_columns,
    cell_index,
    validate_boundary_batch,
)
from spatialdata_io.experimental.pyxa._tables import read_metadata
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from spatialdata_io.experimental.pyxa._schemas import TabularSource


class TestBindCounts:
    def test_orders_features_around_the_named_identity(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "counts.csv")
        path.write_text('GeneB,cell_id,"Gene,C",Blank1\n', encoding="utf-8")
        source = bind_counts(path)
        assert source.header == ("GeneB", "cell_id", "Gene,C", "Blank1")
        assert source.schema == pa.schema(
            [("cell_id", pa.string()), ("GeneB", pa.uint64()), ("Gene,C", pa.uint64()), ("Blank1", pa.uint64())]
        )

    @pytest.mark.parametrize(
        ("header", "message"),
        [
            ("GeneA,GeneB", "cell_id"),
            ("cell_id", "at least one count feature"),
            ("cell_id,GeneA,GeneA", "repeated column names"),
            ("cell_id,GeneA,", "invalid or annotation"),
            ("cell_id,GeneA,G\x00B", "invalid or annotation"),
            ("cell_id,GeneA,label_id", "annotation column names"),
            ("cell_id,GeneA,X_um", "annotation column names"),
        ],
    )
    def test_rejects_bad_headers(self, tmp_path: Path, header: str, message: str) -> None:
        path = ArtifactFile(tmp_path / "counts.csv")
        path.write_text(f"{header}\n", encoding="utf-8")
        with pytest.raises(ReaderFormatError, match=message) as caught:
            bind_counts(path)
        assert caught.value.context == COUNTS_CONTEXT
        assert caught.value.path == path


class TestNamedCsvProjection:
    @pytest.mark.parametrize(
        ("bind", "schema", "missing"),
        [
            (bind_metadata, METADATA_TYPES, "Z_pixels"),
            (bind_studio, STUDIO_TYPES, "Z_UMAP"),
            (bind_transcripts, TRANSCRIPT_TYPES, "Z_pixels"),
        ],
    )
    def test_projects_named_columns_and_requires_complete_schema(
        self, tmp_path: Path, bind: Callable[[ArtifactFile], TabularSource], schema: pa.Schema, missing: str
    ) -> None:
        path = ArtifactFile(tmp_path / "annotations.csv")
        header = (*reversed(schema.names), "ignored")
        path.write_text(",".join(header) + "\n", encoding="utf-8")
        source = bind(path)
        assert source.header == header
        assert source.schema == schema

        path.write_text(",".join(name for name in header if name != missing) + "\n", encoding="utf-8")
        with pytest.raises(ReaderFormatError, match=f"missing columns .*{missing}"):
            bind(path)


class TestBoundaryColumns:
    def test_projects_typed_fields_in_spite_of_unrelated_annotations(self, tmp_path: Path) -> None:
        actual = pa.schema(
            [
                ("geometry", pa.binary()),
                ("extra", pa.float32()),
                ("Border", pa.bool_()),
                ("ZIndex", pa.int64()),
                ("ROI", pa.string()),
                ("cell_id", pa.string()),
                ("FOV", pa.string()),
            ]
        )
        assert boundary_columns(
            actual, BoundarySource(ArtifactFile(tmp_path / "boundaries.parquet")), include_annotations=True
        ) == tuple(BOUNDARY_TYPES.names)

    @pytest.mark.parametrize(
        ("schema", "message"),
        [
            (BOUNDARY_TYPES.remove(1), "missing 'ZIndex'"),
            (BOUNDARY_TYPES.set(1, pa.field("ZIndex", pa.int32())), "'ZIndex' with type int64"),
            (BOUNDARY_TYPES.append(pa.field("ZIndex", pa.int64())), "repeated column names"),
        ],
    )
    def test_rejects_wrong_physical_schema(self, tmp_path: Path, schema: pa.Schema, message: str) -> None:
        with pytest.raises(ReaderFormatError, match=message):
            boundary_columns(
                schema, BoundarySource(ArtifactFile(tmp_path / "boundaries.parquet")), include_annotations=True
            )


class TestValidateBoundaryBatch:
    def test_accepts_projected_plane_rows_without_annotation_fields(self, tmp_path: Path) -> None:
        batch = pa.record_batch({"cell_id": ["007"], "ZIndex": [-2], "geometry": [b"wkb"]})
        validate_boundary_batch(batch, BoundarySource(ArtifactFile(tmp_path / "boundaries.parquet")))

    @pytest.mark.parametrize(
        ("name", "value", "type_"),
        [("ZIndex", None, pa.int64()), ("FOV", "", pa.string()), ("ROI", "R\x00", pa.string())],
    )
    def test_rejects_invalid_projected_values(
        self, tmp_path: Path, name: str, value: str | None, type_: pa.DataType
    ) -> None:
        batch = pa.record_batch({name: pa.array([value], type=type_)})
        with pytest.raises(ReaderFormatError, match=name):
            validate_boundary_batch(batch, BoundarySource(ArtifactFile(tmp_path / "boundaries.parquet")))


class TestCellIndex:
    @pytest.mark.parametrize(
        ("values", "message"),
        [
            (["007", "007"], "duplicate cell IDs"),
            (["Region_-1"], "unassigned cell IDs"),
            ([""], "nonempty text"),
            ([None], "nonempty text"),
        ],
    )
    def test_rejects_invalid_population_ids(self, tmp_path: Path, values: list[str] | list[None], message: str) -> None:
        with pytest.raises(ReaderFormatError, match=message):
            cell_index(pa.array(values, type=pa.string()), ArtifactFile(tmp_path / "counts.csv"), COUNTS_CONTEXT)


_METADATA_HEADER = "cell_id,FOV,ROI,X_pixels,Y_pixels,Z_pixels,X_um,Y_um,Z_um,Volume_um3,ignored\n"


class TestCellAnnotations:
    @pytest.mark.parametrize(
        ("record", "message"),
        [
            ("", "no cell metadata rows"),
            ("10,001,007,16,6,9,8,3,inf,32,1\n", "finite numbers.*Z_um"),
            ("10,001,007,16,6,9,8,3,9,-1,1\n", "negative Volume_um3"),
            ("10,,007,16,6,9,8,3,9,32,1\n", "nonempty text.*FOV"),
            ("10,001,007,16,6,9,8,3,9,,1\n", "malformed CSV"),
        ],
    )
    def test_rejects_invalid_cell_annotations(self, tmp_path: Path, record: str, message: str) -> None:
        metadata = ArtifactFile(tmp_path / "metadata.csv")
        metadata.write_text(_METADATA_HEADER + record, encoding="utf-8")
        with pytest.raises(ReaderFormatError, match=message):
            read_metadata(bind_metadata(metadata))
