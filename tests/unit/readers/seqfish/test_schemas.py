"""seqFISH Arrow types, field contracts, finite coordinates, and lazy point partitions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd
import pyarrow as pa
import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.seqfish import _schemas as seqfish_schemas
from spatialdata_io.readers.seqfish._schemas import (
    boundary_features,
    count_types,
    transcript_types,
    validate_cell_columns,
    validate_cell_ids,
    validate_cell_values,
)

if TYPE_CHECKING:
    from pathlib import Path


class TestCountTypes:
    """Type the positional identity and every feature in exact spelling and order."""

    @pytest.mark.parametrize("first", ["", "label"])
    def test_positional_identity_then_counts(self, tmp_path: Path, first: str) -> None:
        types = count_types((first, "Gene-B", "GeneA"), ArtifactFile(tmp_path / "counts.csv"))
        assert types == pa.schema([(first, pa.uint64()), ("Gene-B", pa.uint64()), ("GeneA", pa.uint64())])

    @pytest.mark.parametrize("header", [(), ("",), ("", ""), ("", "A\x00"), ("x", "Gene")])
    def test_unusable_headers(self, tmp_path: Path, header: tuple[str, ...]) -> None:
        with pytest.raises(ReaderFormatError) as caught:
            count_types(header, ArtifactFile(tmp_path / "counts.csv"))
        assert caught.value.context.artifact == "CellxGene"


class TestValidateCellColumns:
    """Require named metadata independent of input column order."""

    @pytest.mark.parametrize(
        "header", [("extra", "center_y", "area", "label", "center_x"), ("", "label", "area", "center_x", "center_y")]
    )
    def test_order_extras_and_unnamed_index(self, tmp_path: Path, header: tuple[str, ...]) -> None:
        validate_cell_columns(header, ArtifactFile(tmp_path / "cells.csv"))

    @pytest.mark.parametrize("header", [("label", "area"), ("label", "area", "center_x")])
    def test_missing_fields(self, tmp_path: Path, header: tuple[str, ...]) -> None:
        with pytest.raises(ReaderFormatError) as caught:
            validate_cell_columns(header, ArtifactFile(tmp_path / "cells.csv"))
        assert caught.value.context.artifact == "CellCoordinates"


class TestValidateCellValues:
    @pytest.mark.parametrize("field", ["area", "center_x", "center_y"])
    def test_rejects_nonfinite_physical_metadata(self, tmp_path: Path, field: str) -> None:
        valid = {"area": [0.0, 1.0], "center_x": [0.0, 2.0], "center_y": [0.0, 3.0]}
        source = pa.table({**valid, field: [0.0, float("nan")]})
        with pytest.raises(ReaderFormatError, match=f"nonfinite '{field}'"):
            validate_cell_values(source, ArtifactFile(tmp_path / "cells.csv"))

    def test_only_area_must_be_nonnegative(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "cells.csv")
        validate_cell_values(pa.table({"area": [0.0, 1.0], "center_x": [-1.0, 2.0], "center_y": [-2.0, 3.0]}), path)
        with pytest.raises(ReaderFormatError, match="negative cell area"):
            validate_cell_values(pa.table({"area": [-1.0], "center_x": [0.0], "center_y": [0.0]}), path)


class TestTranscriptTypes:
    """Declare optional plane and assignment fields; ignore other annotations."""

    def test_projection_and_types(self, tmp_path: Path) -> None:
        types = transcript_types(("extra", "cell", "name", "y", "z", "x"), ArtifactFile(tmp_path / "tx.csv"))
        assert types == {
            "name": pa.string(),
            "x": pa.float64(),
            "y": pa.float64(),
            "z": pa.uint64(),
            "cell": pa.uint64(),
        }
        # Ignored annotations may have any name, such as the unnamed index pandas writes.
        header = ("", "y", "x", "name", "\x00")
        assert list(transcript_types(header, ArtifactFile(tmp_path / "tx.csv"))) == ["name", "x", "y"]

    def test_required_fields(self, tmp_path: Path) -> None:
        with pytest.raises(ReaderFormatError) as caught:
            transcript_types(("x", "y"), ArtifactFile(tmp_path / "tx.csv"))
        assert caught.value.context.artifact == "TranscriptList"


class TestValidateCellIds:
    """Keep typed source identifiers exact through positive-domain and uniqueness checks."""

    @pytest.mark.parametrize("chunked", [False, True])
    def test_full_uint64_order(self, tmp_path: Path, *, chunked: bool) -> None:
        source = pa.array([2**64 - 1, 1, 2**63, 2**64 - 2], pa.uint64())
        ids = pa.chunked_array([source.slice(0, 2), source.slice(2)]) if chunked else source
        index = validate_cell_ids(
            ids, context=seqfish_schemas.COUNTS_CONTEXT, path=ArtifactFile(tmp_path / "counts.csv")
        )
        assert index.tolist() == [2**64 - 1, 1, 2**63, 2**64 - 2]
        assert index.dtype == pd.ArrowDtype(pa.uint64())

    def test_empty(self, tmp_path: Path) -> None:
        index = validate_cell_ids(
            pa.array([], pa.uint64()), context=seqfish_schemas.CELLS_CONTEXT, path=ArtifactFile(tmp_path / "cells.csv")
        )
        assert index.empty
        assert index.dtype == pd.ArrowDtype(pa.uint64())

    @pytest.mark.parametrize(
        ("values", "found"),
        [([1, 0], "nonpositive cell IDs"), ([2**64 - 1, 2**64 - 1], "duplicate cell IDs")],
    )
    def test_invalid_population(self, tmp_path: Path, values: list[int], found: str) -> None:
        with pytest.raises(ReaderFormatError, match=found) as caught:
            validate_cell_ids(
                pa.array(values, pa.uint64()),
                context=seqfish_schemas.CELLS_CONTEXT,
                path=ArtifactFile(tmp_path / "cells.csv"),
            )
        assert caught.value.context.artifact == "CellCoordinates"


class TestBoundaryFeatures:
    """Validate authoritative Feature IDs and properties; geometry is validated by the shared boundary."""

    def test_exact_large_ids_annotations_and_semantic_property_id(self, tmp_path: Path) -> None:
        document = _boundary_document()
        features = document["features"]
        assert isinstance(features, list)
        features[0]["id"] = 2**64 - 1
        features[0]["properties"] = {"id": str(2**64 - 1), "objectType": "cell", "annotation": "retained"}
        validated, ids = boundary_features(document, ArtifactFile(tmp_path / "boundaries.geojson"))
        assert ids.tolist() == [2**64 - 1]
        assert ids.dtype == pd.ArrowDtype(pa.uint64())
        assert validated[0]["properties"] == {"id": str(2**64 - 1), "objectType": "cell", "annotation": "retained"}
        assert validated is features

    @pytest.mark.parametrize(("identifier", "expected"), [("01", 1), (7, 7), (str(2**64 - 1), 2**64 - 1)])
    def test_ids_are_cast_with_arrow(self, tmp_path: Path, identifier: str | int, expected: int) -> None:
        document = _boundary_document()
        features = document["features"]
        assert isinstance(features, list)
        features[0]["id"] = identifier
        assert boundary_features(document, ArtifactFile(tmp_path / "boundaries.geojson"))[1].tolist() == [expected]

    @pytest.mark.parametrize("identifier", ["1.0", -1, 2**64], ids=["fraction", "negative", "overflow"])
    def test_ids_that_are_not_uint64(self, tmp_path: Path, identifier: str | int) -> None:
        document = _boundary_document()
        features = document["features"]
        assert isinstance(features, list)
        features[0]["id"] = identifier
        with pytest.raises(ReaderFormatError, match="feature ids that are not integers") as caught:
            boundary_features(document, ArtifactFile(tmp_path / "boundaries.geojson"))
        assert caught.value.context.artifact == "Boundaries"

    @pytest.mark.parametrize("patch", [{"type": "Feature"}, {"features": "not a list"}, {"features": []}])
    def test_invalid_collection(self, tmp_path: Path, patch: dict[str, object]) -> None:
        document = _boundary_document()
        document.update(patch)
        with pytest.raises(ReaderFormatError):
            boundary_features(document, ArtifactFile(tmp_path / "boundaries.geojson"))

    @pytest.mark.parametrize(
        "invalid",
        [
            "feature",
            "feature_type",
            "id_missing",
            "id_bool",
            "id_float",
            "id_zero",
            "geometry_missing",
            "property_type",
            "property_geometry",
        ],
    )
    def test_invalid_feature_identity_or_properties(self, tmp_path: Path, invalid: str) -> None:
        document = _boundary_document()
        features = document["features"]
        assert isinstance(features, list)
        feature = features[0]
        if invalid == "feature":
            features[0] = 1
        elif invalid == "feature_type":
            feature["type"] = "not a Feature"
        elif invalid == "id_missing":
            feature.pop("id")
            feature["properties"] = {"id": "1"}
        elif invalid == "id_bool":
            feature["id"] = True
        elif invalid == "id_float":
            feature["id"] = 1.0
        elif invalid == "id_zero":
            feature["id"] = 0
        elif invalid == "geometry_missing":
            feature.pop("geometry")
        elif invalid == "property_type":
            feature["properties"] = "not an object"
        elif invalid == "property_geometry":
            feature["properties"] = {"geometry": None}
        with pytest.raises(ReaderFormatError):
            boundary_features(document, ArtifactFile(tmp_path / "boundaries.geojson"))

    @pytest.mark.parametrize("identifier", [1, 2**64 - 1])
    def test_duplicate_semantic_ids(self, tmp_path: Path, identifier: int) -> None:
        document = _boundary_document()
        features = document["features"]
        assert isinstance(features, list)
        features[0]["id"] = str(identifier)
        duplicate = features[0].copy()
        duplicate["id"] = identifier
        features.append(duplicate)
        with pytest.raises(ReaderFormatError, match="duplicate cell IDs") as caught:
            boundary_features(document, ArtifactFile(tmp_path / "boundaries.geojson"))
        assert caught.value.context.artifact == "Boundaries"

    def test_multipart_null_properties_and_numeric_equivalent_id(self, tmp_path: Path) -> None:
        document = _boundary_document()
        features = document["features"]
        assert isinstance(features, list)
        feature = features[0]
        geometry = feature["geometry"]
        geometry["coordinates"] = [geometry["coordinates"]]
        geometry["type"] = "MultiPolygon"
        feature["properties"] = {"id": "01"}
        validated, ids = boundary_features(document, ArtifactFile(tmp_path / "boundaries.geojson"))
        assert ids.tolist() == [1]
        assert validated[0]["properties"] == {"id": "01"}
        feature["properties"] = None
        assert boundary_features(document, ArtifactFile(tmp_path / "boundaries.geojson"))[0][0]["properties"] is None

    @pytest.mark.parametrize("annotation", ["unrelated", False, None, 2, {"source": "other"}])
    def test_property_id_is_an_independent_annotation(self, tmp_path: Path, annotation: object) -> None:
        document = _boundary_document()
        features = document["features"]
        assert isinstance(features, list)
        features[0]["properties"] = {"id": annotation}
        validated, ids = boundary_features(document, ArtifactFile(tmp_path / "boundaries.geojson"))
        assert ids.tolist() == [1]
        assert validated[0]["properties"] == {"id": annotation}


def _boundary_document() -> dict[str, object]:
    """Return independently owned raw JSON state for schema permutations."""
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "id": "1",
                "properties": {"objectType": "cell"},
                "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]},
            }
        ],
    }
