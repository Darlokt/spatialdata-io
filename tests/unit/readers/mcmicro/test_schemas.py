"""MCMICRO marker naming, MCQuant column roles, and exact value decoding."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.mcmicro._schemas import (
    STRING_DTYPE,
    canonical_markers,
    marker_types,
    normalize_markers,
    quantification_columns,
    validate_columns,
    validate_measurements,
    validate_position_columns,
    validate_reduction,
)


def _markers(**columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series(values, dtype=STRING_DTYPE) for name, values in columns.items()})


class TestValidateColumns:
    """Duplicate and empty names fail before any parser can repair them."""

    @pytest.mark.parametrize("columns", [[], ["a", ""], ["a\x00"]])
    def test_rejects(self, columns: list[str]) -> None:
        with pytest.raises(ReaderFormatError, match="nonempty field names"):
            validate_columns(columns)

    def test_accepts_unique_names(self) -> None:
        validate_columns(["a", "b"])


class TestMarkerTypes:
    def test_declares_all_fields_in_source_order(self) -> None:
        header = ("cycle", "marker_name", "new annotation")
        assert marker_types(header) == pa.schema([(name, pa.string()) for name in header])

    def test_requires_marker_identity(self) -> None:
        with pytest.raises(ReaderFormatError, match="marker_name"):
            marker_types(["cycle", "channel"])


class TestCanonicalMarkers:
    """Every occurrence of a repeated marker receives MCQuant's one-based suffix."""

    def test_mcquant_suffixes(self) -> None:
        assert canonical_markers(["DAPI", "CD3", "DAPI", "CD8"]) == ("DAPI_1", "CD3", "DAPI_2", "CD8")


class TestNormalizeMarkers:
    """Panel order is authoritative and optional columns remain exact text."""

    def test_marker_only_and_optional_text(self) -> None:
        panel = normalize_markers(_markers(cycle=["1", "01", "2"], marker_name=["DAPI", "CD3", "DAPI"]))
        assert panel.features == ("DAPI_1", "CD3", "DAPI_2")
        assert panel.var.index.tolist() == ["DAPI_1", "CD3", "DAPI_2"]
        assert panel.var["marker_name"].tolist() == ["DAPI", "CD3", "DAPI"]
        assert panel.var["cycle"].tolist() == ["1", "01", "2"]
        assert panel.var["cycle"].dtype == STRING_DTYPE

    @pytest.mark.parametrize(
        ("frame", "match"),
        [
            (_markers(marker_name=[]), "no markers"),
            (_markers(marker_name=["A", ""]), "empty or NUL"),
            (_markers(marker_name=["A\x00"]), "empty or NUL"),
            (_markers(marker_name=["X", "X", "X_1"]), "generated collisions"),
        ],
    )
    def test_rejects(self, frame: pd.DataFrame, match: str) -> None:
        with pytest.raises(ReaderFormatError, match=match):
            normalize_markers(frame)


class TestQuantificationColumns:
    """Expression is exactly the marker panel; morphology and text keep source order."""

    def test_roles(self) -> None:
        columns = quantification_columns(
            ["CellID", "B", "note", "A", "X_centroid", "Y_centroid", "Area", "A_intensity_max"],
            ("A", "B"),
        )
        assert columns.features == ("A", "B")
        assert columns.morphology == ("X_centroid", "Y_centroid", "Area")
        assert columns.text == ("note", "A_intensity_max")
        assert columns.types == pa.schema(
            [
                ("CellID", pa.uint64()),
                ("B", pa.float64()),
                ("note", pa.string()),
                ("A", pa.float64()),
                ("X_centroid", pa.float64()),
                ("Y_centroid", pa.float64()),
                ("Area", pa.float64()),
                ("A_intensity_max", pa.string()),
            ]
        )

    @pytest.mark.parametrize("feature", ["CellID", "X_centroid", "Y_centroid", "Area", "perimeter", "bbox-0"])
    def test_required_roles_cannot_also_be_expression(self, feature: str) -> None:

        with pytest.raises(ReaderFormatError) as caught:
            quantification_columns(["CellID", "X_centroid", "Y_centroid"], (feature,))
        assert feature in str(caught.value)

    @pytest.mark.parametrize("name", ["CellID", "X_centroid", "Y_centroid"])
    def test_suffixed_required_names_are_unambiguous(self, name: str) -> None:
        features = canonical_markers([name, name])
        columns = quantification_columns(["CellID", *features, "X_centroid", "Y_centroid"], features)
        assert columns.features == (f"{name}_1", f"{name}_2")
        assert columns.morphology == ("X_centroid", "Y_centroid")

    @pytest.mark.parametrize(
        ("header", "match"),
        [
            (["CellID", "A", "X_centroid"], "missing columns"),
            (["CellID", "X_centroid", "Y_centroid"], "missing columns"),
            (["CellID", "A", "X_centroid", "Y_centroid", "region"], "linkage column"),
            (["CellID", "A", "", "X_centroid", "Y_centroid"], "nonempty field names"),
        ],
    )
    def test_rejects(self, header: list[str], match: str) -> None:
        with pytest.raises(ReaderFormatError, match=match):
            quantification_columns(header, ("A",))


class TestValidateMeasurements:
    """Typed values retain required fields, optional nulls and target-specific ID limits."""

    @pytest.mark.parametrize("identifier", [1, 2**53 + 1, 2**63, 2**64 - 1])
    def test_full_uint64_ids_and_optional_nulls(self, identifier: int) -> None:

        columns = quantification_columns(["CellID", "A", "X_centroid", "Y_centroid", "Area"], ("A",))
        batch = pa.RecordBatch.from_arrays(
            [
                pa.array([identifier, identifier], pa.uint64()),
                *[pa.array([1.0, 0.25])] * 3,
                pa.array([None, None], pa.float64()),
            ],
            schema=columns.types,
        )
        validate_measurements(batch, columns, np.dtype(np.uint64), (5, 6))
        assert batch.column("CellID").to_pylist() == [identifier, identifier]

    @pytest.mark.parametrize("name", ["CellID", "A", "X_centroid", "Y_centroid"])
    def test_required_nulls(self, name: str) -> None:

        columns = quantification_columns(["CellID", "A", "X_centroid", "Y_centroid"], ("A",))
        batch = pa.RecordBatch.from_arrays(
            [pa.array([None if field.name == name else 1], field.type) for field in columns.types],
            schema=columns.types,
        )
        with pytest.raises(ReaderFormatError, match=f"missing '{name}'"):
            validate_measurements(batch, columns, np.dtype(np.uint64), (5, 6))

    @pytest.mark.parametrize(
        ("identifier", "dtype", "message"),
        [(0, np.uint64, "zero CellID"), (256, np.uint8, "above 255"), (2**63, np.int64, f"above {2**63 - 1}")],
    )
    def test_positive_target_range(self, identifier: int, dtype: type[np.integer], message: str) -> None:

        columns = quantification_columns(["CellID", "A", "X_centroid", "Y_centroid"], ("A",))
        batch = pa.RecordBatch.from_arrays(
            [pa.array([identifier], pa.uint64()), *[pa.array([1.0])] * 3], schema=columns.types
        )
        with pytest.raises(ReaderFormatError, match=message):
            validate_measurements(batch, columns, np.dtype(dtype), (5, 6))

    @pytest.mark.parametrize("name", ["X_centroid", "Y_centroid", "Area"])
    @pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
    def test_nonfinite_morphology(self, name: str, value: float) -> None:

        columns = quantification_columns(["CellID", "A", "X_centroid", "Y_centroid", "Area"], ("A",))
        batch = pa.RecordBatch.from_arrays(
            [pa.array([value if field.name == name else 1], field.type) for field in columns.types],
            schema=columns.types,
        )
        with pytest.raises(ReaderFormatError, match=f"nonfinite '{name}'"):
            validate_measurements(batch, columns, np.dtype(np.uint64), (5, 6))


class TestValidatePositionColumns:
    @pytest.mark.parametrize("name", ["spatial_frame", "spatial_pixel_frame"])
    def test_generated_frame_collisions(self, name: str) -> None:
        columns = quantification_columns(["CellID", "A", "X_centroid", "Y_centroid", name], ("A",))
        with pytest.raises(ReaderFormatError, match="existing spatial_frame"):
            validate_position_columns(columns, multiple=True)
        validate_position_columns(columns, multiple=False)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("X_centroid", -0.1),
        ("X_centroid", 6),
        ("Y_centroid", 5),
        ("column_centroid", 6),
        ("row_centroid", 5),
        ("Area", 0),
        ("Area", 31),
        ("MajorAxisLength", -1),
        ("Eccentricity", 1.01),
        ("Solidity", -0.01),
        ("Extent", 2),
        ("Orientation", -2),
    ],
)
def test_regionprops_domains(name: str, value: float) -> None:

    names = list(dict.fromkeys(["CellID", "A", "X_centroid", "Y_centroid", name]))
    columns = quantification_columns(names, ("A",))
    batch = pa.RecordBatch.from_arrays(
        [pa.array([value if field.name == name else 1], field.type) for field in columns.types], schema=columns.types
    )
    with pytest.raises(ReaderFormatError, match=name):
        validate_measurements(batch, columns, np.dtype(np.uint16), (5, 6))


def test_custom_property_fields() -> None:

    fields = [
        "CellID",
        "A",
        "X_centroid",
        "Y_centroid",
        "perimeter",
        "A_intensity_max",
        *[f"bbox-{i}" for i in range(4)],
    ]
    options = "--mask_props perimeter bbox --intensity_props intensity_max"
    columns = quantification_columns(fields, ("A",), options)
    assert columns.text == tuple(fields[4:])
    for name in ("perimeter", "A_intensity_max", "bbox-0"):
        with pytest.raises(ReaderFormatError, match=name):
            quantification_columns(fields, ("A", name), options)
    with pytest.raises(ReaderFormatError, match="unsupported"):
        quantification_columns(fields, ("A",), "--mask_props $custom")


def test_seven_survivors_preserve_nfcore_plane_numbers() -> None:

    numbers = [str(i) for i in range(1, 9)]
    original = normalize_markers(
        _markers(
            marker_name=list("ABCDEFGH"),
            channel_number=numbers,
            cycle_number=["1"] * 8,
            remove=["false", "true"] + ["false"] * 6,
        ),
        panel_format="nf_core",
    )
    kept = _markers(marker_name=list("ACDEFGH"), channel_number=["1", *numbers[2:]], cycle_number=["1"] * 7)
    panel = normalize_markers(kept, panel_format="nf_core_backsub")
    validate_reduction(original, panel, nf_core=True)
    assert panel.features == tuple("ACDEFGH")
    with pytest.raises(ReaderFormatError, match="renumbered Backsub"):
        validate_reduction(original, panel, nf_core=False)
    renumbered = normalize_markers(
        _markers(marker_name=list("ACDEFGH"), channel_number=numbers[:7], cycle_number=["1"] * 7),
        panel_format="nf_core_backsub",
    )
    with pytest.raises(ReaderFormatError, match="renumbered nf-core"):
        validate_reduction(original, renumbered, nf_core=True)
    validate_reduction(original, renumbered, nf_core=False)


@pytest.mark.parametrize(
    ("channels", "match"), [(["1", "0"], "invalid"), (["1", "1"], "duplicate"), (["1", "3"], "out-of-order")]
)
def test_original_channel_identifiers(channels: list[str], match: str) -> None:
    frame = _markers(marker_name=["A", "B"], channel_number=channels, cycle_number=["1", "1"])
    with pytest.raises(ReaderFormatError, match=match):
        normalize_markers(frame, panel_format="nf_core")


def test_reduced_panel_keeps_gaps_and_repeated_channel_numbers_across_cycles() -> None:
    frame = _markers(marker_name=list("ABC"), channel_number=["2", "2", "5"], cycle_number=["1", "3", "3"])
    panel = normalize_markers(frame, panel_format="nf_core_backsub")
    assert panel.var["channel_number"].tolist() == ["2", "2", "5"]
    assert panel.var["cycle_number"].tolist() == ["1", "3", "3"]


@pytest.mark.parametrize(
    ("markers", "channels", "cycles", "match"),
    [
        ("AA", ["2", "4"], ["1", "1"], "duplicate"),
        ("AB", ["2", "2"], ["1", "1"], "duplicate"),
        ("AB", ["4", "2"], ["1", "1"], "out-of-order"),
        ("AB", ["2", "4"], ["3", "1"], "out-of-order"),
    ],
)
def test_reduced_panel_without_original(markers: str, channels: list[str], cycles: list[str], match: str) -> None:
    frame = _markers(marker_name=list(markers), channel_number=channels, cycle_number=cycles)
    with pytest.raises(ReaderFormatError, match=match):
        normalize_markers(frame, panel_format="nf_core_backsub")


def test_removal_flags_and_order() -> None:

    original = normalize_markers(_markers(marker_name=["A", "B"]))
    reduced = normalize_markers(_markers(marker_name=["B", "A"], channel_number=["1", "2"]))
    with pytest.raises(ReaderFormatError, match="inconsistent reduced"):
        validate_reduction(original, reduced, nf_core=False)
    original = normalize_markers(_markers(marker_name=["A", "B"], remove=["unresolved", "false"]))
    with pytest.raises(ReaderFormatError, match="remove"):
        validate_reduction(original, reduced, nf_core=False)


def test_repeated_markers_need_explicit_removal_flags() -> None:

    original = normalize_markers(_markers(marker_name=["A", "A"]))
    reduced = normalize_markers(_markers(marker_name=["A"], channel_number=["1"]))
    with pytest.raises(ReaderFormatError, match="inconsistent reduced"):
        validate_reduction(original, reduced, nf_core=False)
