"""MERSCOPE exact count/ID schemas, metadata primitives, and lazy event annotations."""

from __future__ import annotations

import pandas as pd
import pyarrow as pa
import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.merscope._schemas import (
    GEOMETRY_REPRESENTATION_DTYPE,
    STRING_DTYPE,
    blank_columns,
    boundary_columns,
    count_columns,
    count_types,
    metadata_columns,
    metadata_types,
    normalize_boundary_ids,
    normalize_boundary_levels,
    normalize_boundary_planes,
    normalize_metadata,
    require_finite,
    transcript_types,
    validate_cell_ids,
    validate_output_annotations,
    validate_transcript_columns,
)


class TestGeometryRepresentation:
    """Keep literal-component and union semantics explicit in categorical output."""

    def test_categories_are_stable_and_unordered(self) -> None:
        assert GEOMETRY_REPRESENTATION_DTYPE.categories.tolist() == ["union_footprint", "source_components"]
        assert not GEOMETRY_REPRESENTATION_DTYPE.ordered


class TestCountColumns:
    """Treat the first source field as identity and preserve ordered features."""

    @pytest.mark.parametrize("first", ["cell", ""])
    def test_order(self, first: str) -> None:
        assert count_columns([first, "B", "Blank-1", "A"]) == (
            "B",
            "Blank-1",
            "A",
        )

    @pytest.mark.parametrize("columns", [[], ["cell"], ["cell", ""], ["cell", "A\x00"]])
    def test_bad_headers(self, columns: list[str]) -> None:
        with pytest.raises(ReaderFormatError):
            count_columns(columns)


class TestBlankColumns:
    """Do not classify genes by a substring or case folding."""

    def test_exact_names(self) -> None:
        assert blank_columns(("Blank-1", "Blank-20", "Blank-0", "blank-2", "BlanketGene", "Blank-01", "Gene")) == (
            True,
            True,
            True,
            False,
            False,
            False,
            False,
        )


class TestValidateCellIds:
    """Retain opaque text identities; only assignments may be unassigned."""

    def test_valid(self) -> None:

        validate_cell_ids(pd.Series(["001", "cell-a", str(2**63 + 1)], dtype=STRING_DTYPE))
        validate_cell_ids(pd.Series(["-1"], dtype=STRING_DTYPE), allow_unassigned=True)

    @pytest.mark.parametrize("value", [None, "", "a\x00", "-1"])
    def test_invalid(self, value: str | None) -> None:
        with pytest.raises(ReaderFormatError):
            validate_cell_ids(pd.Series([value], dtype=STRING_DTYPE))


class TestCountTypes:
    def test_unsigned_and_exact_identity(self) -> None:
        types = count_types(["", "B", "A"])
        assert types == pa.schema([("", pa.string()), ("B", pa.uint64()), ("A", pa.uint64())])


class TestMetadataTypes:
    def test_roles(self) -> None:
        assert metadata_types(
            ["EntityID", "center_x", "center_y", "fov", "transcript_count", "extra"],
        ) == {
            "EntityID": pa.string(),
            "center_x": pa.float64(),
            "center_y": pa.float64(),
            "fov": pa.string(),
            "transcript_count": pa.string(),
            "extra": pa.string(),
        }


class TestTranscriptTypes:
    def test_roles(self) -> None:
        assert transcript_types(
            ["gene", "global_x", "global_y", "global_z", "fov", "barcode_id", "cell_id", "transcript_id"],
        ) == {
            "gene": pa.string(),
            "global_x": pa.float64(),
            "global_y": pa.float64(),
            "global_z": pa.float64(),
            "fov": pa.uint64(),
            "barcode_id": pa.uint64(),
            "cell_id": pa.string(),
            "transcript_id": pa.string(),
        }


class TestRequireFinite:
    @pytest.mark.parametrize("value", [None, float("inf"), float("nan")])
    def test_invalid(self, value: float | None) -> None:
        with pytest.raises(ReaderFormatError, match="missing or nonfinite"):
            require_finite(
                pd.Series([value], dtype=pd.ArrowDtype(pa.float64())),
                "center_x",
            )


class TestMetadataColumns:
    """Accept additional named annotations independently of source column order."""

    def test_extra_fields(self) -> None:
        assert metadata_columns(["annotation", "center_y", "EntityID", "center_x"]) == (
            "annotation",
            "center_y",
            "EntityID",
            "center_x",
        )

    def test_missing(self) -> None:
        with pytest.raises(ReaderFormatError, match="metadata"):
            metadata_columns(["EntityID"])


class TestNormalizeMetadata:
    """Interpret known physical fields and preserve extra annotation spellings."""

    def test_typed_fields_and_nullable_integers(self) -> None:
        frame = pd.DataFrame(
            {
                "EntityID": ["a", "b"],
                "center_x": ["1", "2"],
                "center_y": ["3", "4"],
                "volume": ["0", "5"],
                "fov": [None, "12.0"],
                "transcript_count": ["7", None],
                "extra": ["0001", "NA"],
            },
            dtype=STRING_DTYPE,
        )
        frame = (
            pa.Table.from_pandas(frame)
            .cast(pa.schema(list(metadata_types(frame.columns.tolist()).items())))
            .to_pandas(types_mapper=pd.ArrowDtype)
        )
        result = normalize_metadata(frame)
        assert result.index.tolist() == ["a", "b"]
        assert result.index.name is None
        assert result["center_x"].dtype == pd.ArrowDtype(pa.float64())
        assert result["extra"].tolist() == ["0001", "NA"]
        for column, values in (("fov", [None, 12]), ("transcript_count", [7, None])):
            assert result[column].dtype == pd.ArrowDtype(pa.uint64())
            assert pa.array(result[column]).to_pylist() == values

    @pytest.mark.parametrize(
        ("column", "values"),
        [
            ("EntityID", ["a", "a"]),
            ("anisotropy", ["0.9", "1"]),
            ("anisotropy", [None, "1"]),
            ("anisotropy", ["inf", "1"]),
            ("volume", ["-1", "2"]),
            ("fov", ["1.5", "2"]),
            ("transcript_count", ["-1", "2"]),
            ("transcript_count", ["nan", "2"]),
        ],
    )
    def test_invalid(self, column: str, values: list[str | None]) -> None:
        frame = pd.DataFrame(
            {"EntityID": ["a", "b"], "center_x": ["1", "2"], "center_y": ["3", "4"], column: values}, dtype=STRING_DTYPE
        )
        types = metadata_types(frame.columns.tolist())
        frame = pa.Table.from_pandas(frame).cast(pa.schema(list(types.items()))).to_pandas(types_mapper=pd.ArrowDtype)
        with pytest.raises(ReaderFormatError):
            normalize_metadata(frame)


class TestBoundaryColumns:
    """Validate the Parquet schema, ignoring the payload types of unused fields."""

    def test_projection(self) -> None:
        schema = pa.schema(
            [
                ("extra", pa.struct([("data", pa.float64())])),
                ("Geometry", pa.binary()),
                ("Type", pa.dictionary(pa.int32(), pa.string())),
                ("EntityID", pa.int64()),
                ("ZIndex", pa.uint64()),
                ("ZLevel", pa.float64()),
            ]
        )

        assert boundary_columns(schema, include_z_level=False) == ("EntityID", "ZIndex", "Geometry", "Type")
        assert boundary_columns(schema.remove(2), include_z_level=True) == (
            "EntityID",
            "ZIndex",
            "Geometry",
            "ZLevel",
        )

    @pytest.mark.parametrize("z_type", [pa.int64(), pa.float64(), pa.null(), pa.dictionary(pa.int8(), pa.uint64())])
    def test_accepts_nullable_integer_planes(self, z_type: pa.DataType) -> None:
        schema = pa.schema([("Geometry", pa.large_binary()), ("EntityID", pa.large_string()), ("ZIndex", z_type)])
        assert boundary_columns(schema, include_z_level=True) == (
            "EntityID",
            "ZIndex",
            "Geometry",
        )

    @pytest.mark.parametrize("z_type", [pa.bool_(), pa.string(), pa.dictionary(pa.int8(), pa.string())])
    def test_rejects_unsupported_plane_types(self, z_type: pa.DataType) -> None:
        schema = pa.schema([("Geometry", pa.binary()), ("EntityID", pa.uint64()), ("ZIndex", z_type)])
        with pytest.raises(ReaderFormatError, match="ZIndex dtype"):
            boundary_columns(schema, include_z_level=False)

    def test_rejects_text_heights_for_plane_shapes(self) -> None:
        schema = pa.schema(
            [("EntityID", pa.uint64()), ("Geometry", pa.binary()), ("ZIndex", pa.uint8()), ("ZLevel", pa.string())]
        )
        with pytest.raises(ReaderFormatError, match="ZLevel dtype"):
            boundary_columns(schema, include_z_level=True)

    @pytest.mark.parametrize("names", [["EntityID"], ["EntityID", "ZIndex", "Geometry", "ZIndex"]])
    def test_missing_or_repeated(self, names: list[str]) -> None:
        with pytest.raises(ReaderFormatError):
            boundary_columns(
                pa.schema([(name, pa.string()) for name in names]),
                include_z_level=False,
            )


class TestValidateOutputAnnotations:
    """Prevent silent replacement of source annotations by reserved output fields."""

    @pytest.mark.parametrize("column", ["region", "slide", "dataset_id", "cells_region"])
    @pytest.mark.parametrize("value", ["conflict", None])
    def test_conflicts(self, column: str, value: str | None) -> None:
        frame = pd.DataFrame({column: [value]}, dtype=STRING_DTYPE)
        with pytest.raises(ReaderFormatError, match="conflicting source"):
            validate_output_annotations(frame, {column: "expected"})


class TestNormalizeBoundaryPlanes:
    """Keep exact, nullable source stack indices."""

    @pytest.mark.parametrize(
        ("planes", "expected"),
        [
            (pa.array([None, 2], type=pa.int64()), [None, 2]),
            (pa.array([None, 2.0]), [None, 2]),
            (pa.nulls(2), [None, None]),
            (pa.array([0, None]).dictionary_encode(), [0, None]),
            (pa.array([2**64 - 1], type=pa.uint64()), [2**64 - 1]),
        ],
    )
    def test_nullable_plane_annotations(self, planes: pa.Array, expected: list[int | None]) -> None:
        result = normalize_boundary_planes(planes)
        assert result.type == pa.uint64()
        assert result.to_pylist() == expected

    @pytest.mark.parametrize("plane", [-1, 0.5, float(2**64)])
    def test_rejects_unrepresentable_indices(self, plane: float) -> None:
        with pytest.raises(ReaderFormatError, match="invalid ZIndex"):
            normalize_boundary_planes(pa.array([plane]))


class TestNormalizeBoundaryLevels:
    def test_keeps_signed_and_nullable_heights(self) -> None:
        result = normalize_boundary_levels(pa.array([-2.5, None, 4.5]))
        assert result.type == pa.float64()
        assert result.to_pylist() == [-2.5, None, 4.5]

    @pytest.mark.parametrize("level", [float("inf"), float("nan"), 2**63 - 1])
    def test_rejects_nonfinite_or_unrepresentable_heights(self, level: float) -> None:
        with pytest.raises(ReaderFormatError, match="ZLevel"):
            normalize_boundary_levels(pa.array([level]))


class TestNormalizeBoundaryIds:
    """Validate exact cell identities and their optional entity types."""

    @pytest.mark.parametrize("batch", [False, True])
    def test_repeated_large_ids(self, *, batch: bool) -> None:
        table = pa.table({"EntityID": [2**63 - 1, 2**63 - 1], "Type": ["cell", "Cell"]})
        result = normalize_boundary_ids(table.to_batches()[0] if batch else table)
        assert result.tolist() == [str(2**63 - 1)] * 2
        assert result.name == "EntityID"

    @pytest.mark.parametrize(
        "table",
        [
            pa.table({"EntityID": ["1"], "Type": ["Nucleus"]}),
            pa.table({"EntityID": ["1"], "Type": pa.array([None], type=pa.string())}),
            pa.table({"EntityID": pa.array([], type=pa.string())}),
        ],
    )
    def test_invalid(self, table: pa.Table) -> None:
        with pytest.raises(ReaderFormatError):
            normalize_boundary_ids(table)


class TestValidateTranscriptColumns:
    """Project global coordinates and source annotations without local XY collisions."""

    def test_optional_projection(self) -> None:
        columns = [
            "",
            "x",
            "y",
            "global_y",
            "gene",
            "global_x",
            "global_z",
            "fov",
            "barcode_id",
            "transcript_id",
            "cell_id",
        ]
        assert validate_transcript_columns(columns) == (
            "gene",
            "global_x",
            "global_y",
            "global_z",
            "cell_id",
            "fov",
            "barcode_id",
            "transcript_id",
        )

    def test_missing(self) -> None:
        with pytest.raises(ReaderFormatError):
            validate_transcript_columns(["gene", "x", "y"])
