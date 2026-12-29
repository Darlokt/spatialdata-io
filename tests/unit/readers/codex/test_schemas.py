"""CODEX named columns, dynamic expression features, and exact identifier schemas."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.codex._schemas import (
    cell_columns,
    csv_column_names,
    csv_types,
    expression_dtype,
    fcs_cell_ids,
    region_name,
    validate_csv_annotations,
    validate_fcs_metadata,
    validate_observations,
)


class TestCellColumns:
    """Keep vendor cycle channels in source order and metadata separate."""

    @pytest.mark.parametrize(
        "columns",
        [[], ["", "x"], ["x", "x"], ["null\x00column"], ["cell_id", "region"], ["cell_id", "region", "x", "y"]],
    )
    def test_invalid_headers(self, columns: list[str]) -> None:
        """Reject missing required fields and ambiguous source parameter names."""
        with pytest.raises(ReaderFormatError):
            cell_columns(columns)

    def test_cycle_channel_identity_is_numeric(self) -> None:
        with pytest.raises(ReaderFormatError, match=r"cyc1_ch02.*cyc001_ch2"):
            cell_columns(["cell_id", "region", "x", "y", "cyc1_ch02", "cyc001_ch2"])

    def test_cycle_substring_in_metadata_is_not_expression(self) -> None:
        """Require complete cycle-channel names when identifying expression fields."""
        features, metadata = cell_columns(["cell_id", "region", "x", "y", "cyc002_ch003", "recycle_score"])

        assert features == ["cyc002_ch003"]
        assert metadata == ["cell_id", "region", "x", "y", "recycle_score"]


class TestFcsCellIds:
    """Cast native integer buffers and stored binary FCS floats exactly to uint64."""

    @pytest.mark.parametrize("dtype", ["int32", "int64", "uint32", "uint64", "float32", "float64"])
    def test_native_ids(self, dtype: str) -> None:
        values = pd.Series([0, 2, 2**24], dtype=dtype)
        result = fcs_cell_ids(values)
        assert result.tolist() == [0, 2, 2**24]
        assert result.dtype == pd.ArrowDtype(pa.uint64())

    @pytest.mark.parametrize(
        "values", [pd.Series([float(2**63), float(2**64 - 2048)]), pd.Series([2**64 - 1], dtype="uint64")]
    )
    def test_large_ids_are_exact(self, values: pd.Series) -> None:
        result = fcs_cell_ids(values)
        assert result.tolist() == [int(value) for value in values]

    @pytest.mark.parametrize(
        "values",
        [
            pd.Series([0.5]),
            pd.Series([-1.0]),
            pd.Series([-1], dtype="int64"),
            pd.Series([float("inf")]),
            pd.Series([float("nan")]),
            pd.Series([float(2**64)]),
        ],
    )
    def test_invalid_native_ids(self, values: pd.Series) -> None:

        with pytest.raises(ReaderFormatError, match="cell_id") as caught:
            fcs_cell_ids(values)
        assert "uint64" in str(caught.value)
        if not values.isna().any():
            assert isinstance(caught.value.__cause__, pa.ArrowInvalid)


class TestValidateObservations:
    def test_coordinates(self) -> None:
        frame = pd.DataFrame({"cell_id": [0, 5], "x": [1.5, -2.0], "y": [3.0, 4.0]}).astype(
            {"cell_id": pd.ArrowDtype(pa.uint64()), "x": pd.ArrowDtype(pa.float64()), "y": pd.ArrowDtype(pa.float64())}
        )
        coordinates = validate_observations(frame)
        np.testing.assert_array_equal(coordinates, [[1.5, 3.0], [-2.0, 4.0]])

    def test_duplicate_cell_ids(self) -> None:
        frame = pd.DataFrame({"cell_id": [5, 5], "x": [1.0, 2.0], "y": [3.0, 4.0]})
        frame = frame.astype({"cell_id": pd.ArrowDtype(pa.uint64())})
        with pytest.raises(ReaderFormatError, match="duplicate cell_id"):
            validate_observations(frame)


class TestCsvTypes:
    def test_fixed_roles_and_order(self) -> None:
        columns = ["note", "x", "cyc002_ch001", "cell_id", "region", "y"]
        assert csv_types(columns, ["cyc002_ch001"]) == pa.schema(
            [
                ("note", pa.string()),
                ("x", pa.float64()),
                ("cyc002_ch001", pa.float64()),
                ("cell_id", pa.uint64()),
                ("region", pa.string()),
                ("y", pa.float64()),
            ]
        )


class TestValidateCsvAnnotations:
    @pytest.mark.parametrize("column", ["region", "note"])
    def test_nul_text_fails(self, column: str) -> None:
        with pytest.raises(ReaderFormatError, match="NUL"):
            validate_csv_annotations(pa.table({column: ["1\x00suffix"]}))

    def test_literal_text_is_unchanged(self) -> None:
        original = {"note": ["0042", "", "NA", "NULL", "1e-400"]}
        frame = pa.table(original)
        validate_csv_annotations(frame)
        assert frame.to_pydict() == original


class TestValidateFcsMetadata:
    """Preserve FCS annotation widths and reject nonnumeric metadata parameters."""

    def test_float32_parameters(self) -> None:
        """Retain the source FCS floating width and compensated values."""
        values = np.asarray([0.125, -1.5], dtype=np.float32)
        frame = pd.DataFrame({"x": values})

        validate_fcs_metadata(frame)

        assert frame["x"].dtype == np.dtype(np.float32)
        np.testing.assert_array_equal(frame["x"].to_numpy(), values)

    def test_nonnumeric_parameter(self) -> None:
        """Reject nonnumeric FCS event parameters before numerical assembly."""
        with pytest.raises(ReaderFormatError, match="FCS parameter"):
            validate_fcs_metadata(pd.DataFrame({"cell_id": ["invalid"]}))


class TestExpressionDtype:
    """Choose the declared real numerical dtype at the bounded sparse kernel boundary."""

    def test_mixed_integer_and_float_features(self) -> None:
        """Reject heterogeneous event buffers before lossy promotion."""
        frame = pd.DataFrame(
            {
                "first": pd.Series([2**53 + 1], dtype="int64[pyarrow]"),
                "second": pd.Series([0.5], dtype="float32[pyarrow]"),
            }
        )

        with pytest.raises(ReaderFormatError, match="mixed numeric widths"):
            expression_dtype(frame, ["first", "second"])


class TestRegionName:
    """Reject unsupported scalar region types explicitly."""

    @pytest.mark.parametrize("value", [True, False, np.bool_(1), "", complex(1)])
    def test_invalid_region_scalar(self, *, value: bool | str | complex) -> None:
        """Reject unsupported region values before element naming and linkage."""
        with pytest.raises(ReaderFormatError, match="region"):
            region_name(pd.Series([value]))

    @pytest.mark.parametrize("value", [0, -1, 1.5, float("inf"), float("nan")])
    def test_invalid_native_numeric_regions(self, value: float) -> None:
        with pytest.raises(ReaderFormatError, match="region"):
            region_name(pd.Series([value]))

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(1, "1"), (2.0, "2"), (np.int64(3), "3"), ("reg001", "reg001"), ("é-1.a_b", "é-1.a_b"), ("tables", "tables")],
    )
    def test_valid_region(self, value: object, expected: str) -> None:
        assert region_name(pd.Series([value, value])) == expected

    @pytest.mark.parametrize("value", [".", "..", "a:b", "reg/1", "a\\x00b", " "])
    def test_private_or_invalid_region(self, value: str) -> None:
        with pytest.raises(ReaderFormatError, match="portable"):
            region_name(pd.Series([value]))


class TestCsvColumnNames:
    """Separate Akoya source field identifiers from their long labels."""

    @pytest.mark.parametrize("columns", [["cell_id", "region", "x", "y", "note:extra"], []])
    def test_plain_or_incomplete_header(self, columns: list[str]) -> None:
        assert csv_column_names(columns) == (columns, None)

    def test_first_colon_and_order(self) -> None:
        names, labels = csv_column_names(["y:y", "cyc001_ch001:marker:variant", "x:x"])
        assert names == ["y", "cyc001_ch001", "x"]
        assert labels == ["y", "marker:variant", "x"]

    @pytest.mark.parametrize("label", ["", "nul\x00"])
    def test_invalid_label(self, label: str) -> None:
        with pytest.raises(ReaderFormatError, match="long label"):
            csv_column_names([f"x:{label}"])

    @pytest.mark.parametrize("field", ["cell_id:id", "cyc002_ch001:CD3"])
    def test_mixed_qualification(self, field: str) -> None:
        with pytest.raises(ReaderFormatError, match="mixed qualification"):
            csv_column_names(["cell_id", "region", "x", "y", "cyc001_ch001", field])
