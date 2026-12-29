"""Typed Pyxa source projections and validation domains."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pyarrow as pa
import pytest
from shapely import GeometryType

from spatialdata_io.experimental.pyxa._schemas import (
    BOUNDARY_TYPES,
    METADATA_TYPES,
    STUDIO_TYPES,
    TRANSCRIPT_TYPES,
    bind_counts,
    bind_projected,
    boundary_columns,
    cell_index,
    geometry_types,
    validate_boundary_batch,
)
from spatialdata_io.experimental.pyxa._tables import read_metadata
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

if TYPE_CHECKING:
    from pathlib import Path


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
            ("cell_id,GeneA,   ", "invalid or annotation"),
            ("cell_id,GeneA,Z_UMAP", "annotation column names"),
            ("cell_id,GeneA,Border", "annotation column names"),
            ("cell_id,GeneA,label_id", "annotation column names"),
            ("cell_id,GeneA,X_um", "annotation column names"),
        ],
    )
    def test_rejects_bad_headers(self, tmp_path: Path, header: str, message: str) -> None:
        path = ArtifactFile(tmp_path / "counts.csv")
        path.write_text(f"{header}\n", encoding="utf-8")
        with pytest.raises(ReaderFormatError, match=message):
            bind_counts(path)


class TestNamedCsvProjection:
    @pytest.mark.parametrize(
        ("schema", "missing"),
        [
            (METADATA_TYPES, "Z_pixels"),
            (STUDIO_TYPES, "Z_UMAP"),
            (TRANSCRIPT_TYPES, "Z_pixels"),
        ],
    )
    def test_projects_named_columns_and_requires_complete_schema(
        self, tmp_path: Path, schema: pa.Schema, missing: str
    ) -> None:
        path = ArtifactFile(tmp_path / "annotations.csv")
        header = (*reversed(schema.names), "ignored")
        path.write_text(",".join(header) + "\n", encoding="utf-8")
        source = bind_projected(path, schema)
        assert source.header == header
        assert source.schema == schema

        path.write_text(",".join(name for name in header if name != missing) + "\n", encoding="utf-8")
        with pytest.raises(ReaderFormatError, match=f"missing columns .*{missing}"):
            bind_projected(path, schema)


class TestBoundaryColumns:
    def test_projects_typed_fields_in_spite_of_unrelated_annotations(self) -> None:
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
        assert boundary_columns(actual, include_annotations=True) == tuple(BOUNDARY_TYPES.names)

    @pytest.mark.parametrize(
        ("schema", "message"),
        [
            (BOUNDARY_TYPES.remove(1), "missing 'ZIndex'"),
            (BOUNDARY_TYPES.set(1, pa.field("ZIndex", pa.int32())), "'ZIndex' with type int64"),
            (BOUNDARY_TYPES.append(pa.field("ZIndex", pa.int64())), "repeated column names"),
        ],
    )
    def test_rejects_wrong_physical_schema(self, schema: pa.Schema, message: str) -> None:
        with pytest.raises(ReaderFormatError, match=message):
            boundary_columns(schema, include_annotations=True)


class TestGeometryTypes:
    @pytest.mark.parametrize(
        ("metadata", "error"),
        [(None, "geo metadata"), (b"\xff", "not valid UTF-8"), (b"{}", "unsupported GeoParquet")],
    )
    def test_requires_geo_metadata(self, metadata: bytes | None, error: str) -> None:
        schema = BOUNDARY_TYPES if metadata is None else BOUNDARY_TYPES.with_metadata({b"geo": metadata})
        with pytest.raises(ReaderFormatError, match=error):
            geometry_types(schema)

    @pytest.mark.parametrize(
        ("version", "fields", "error"),
        [
            ("2.0.0", {"geometry_types": []}, "GeoParquet"),
            ("1.x", {"geometry_types": []}, "GeoParquet"),
            ("1.0.0", {"geometry_types": [], "edges": "spherical"}, "planar edges"),
            ("1.0.0", {}, "geometry_types"),
            ("1.0.0", {"geometry_types": "Polygon"}, "geometry_types"),
            ("1.0.0", {"geometry_types": ["Polygon", "Polygon"]}, "geometry_types"),
            ("1.0.0", {"geometry_types": ["Point"]}, "geometry_types"),
        ],
    )
    def test_rejects_bad_declarations(self, version: str, fields: dict[str, object], error: str) -> None:
        column = {"encoding": "WKB", "crs": None, **fields}
        geo = {"version": version, "primary_column": "geometry", "columns": {"geometry": column}}
        with pytest.raises(ReaderFormatError, match=error):
            geometry_types(BOUNDARY_TYPES.with_metadata({b"geo": json.dumps(geo).encode()}))

    @pytest.mark.parametrize("declared", [[], ["Polygon", "MultiPolygon"]])
    def test_planar_polygon_types(self, declared: list[str]) -> None:
        column = {"encoding": "WKB", "crs": None, "geometry_types": declared, "edges": "planar"}
        geo = {"version": "1.1.0", "primary_column": "geometry", "columns": {"geometry": column}}
        schema = BOUNDARY_TYPES.with_metadata({b"geo": json.dumps(geo).encode()})
        assert set(geometry_types(schema)) == {GeometryType.POLYGON, GeometryType.MULTIPOLYGON}


class TestValidateBoundaryBatch:
    def test_accepts_projected_plane_rows_without_annotation_fields(self) -> None:
        batch = pa.record_batch({"cell_id": ["007"], "ZIndex": [-2], "geometry": [b"wkb"]})
        validate_boundary_batch(batch)

    @pytest.mark.parametrize(
        ("name", "value", "type_"),
        [("ZIndex", None, pa.int64()), ("FOV", "", pa.string()), ("ROI", "R\x00", pa.string())],
    )
    def test_rejects_invalid_projected_values(self, name: str, value: str | None, type_: pa.DataType) -> None:
        batch = pa.record_batch({name: pa.array([value], type=type_)})
        with pytest.raises(ReaderFormatError, match=name):
            validate_boundary_batch(batch)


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
    def test_rejects_invalid_population_ids(self, values: list[str] | list[None], message: str) -> None:
        with pytest.raises(ReaderFormatError, match=message):
            cell_index(pa.array(values, type=pa.string()))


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
            read_metadata(bind_projected(metadata, METADATA_TYPES))
