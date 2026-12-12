"""Complete projected cell footprints, independent IDs and strict geometry failures."""

from __future__ import annotations

from typing import TYPE_CHECKING

import geopandas as gpd
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import shapely
from shapely.geometry import LineString, MultiPolygon, Polygon
from spatialdata.transformations import Identity, get_transformation

import spatialdata_io.readers.merscope._geometry as geometry_module
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.merscope._geometry import CellFootprints, read_boundaries
from spatialdata_io.readers.merscope._schemas import STRING_DTYPE

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal

    from pytest_mock import MockerFixture
    from shapely.geometry.base import BaseGeometry


def _write_boundaries(path: Path, geometries: list[BaseGeometry | None], ids: list[str] | list[int]) -> ArtifactFile:
    """Write WKB primitives and deliberately unprojected annotation payloads."""
    table = pa.table(
        {
            "EntityID": ids,
            "ZIndex": [0] * len(ids),
            "Type": ["Cell"] * len(ids),
            "Geometry": shapely.to_wkb(geometries),
            "unused": ["ignored"] * len(ids),
        }
    )
    pq.write_table(table, path)
    return ArtifactFile(path)


def _read_footprints(path: ArtifactFile, *, policy: Literal["keep", "drop", "raise"]) -> CellFootprints:
    footprints = read_boundaries(path, include_footprints=True, boundary_z_layers=(), policy=policy).footprints
    assert footprints is not None
    return footprints


def _read(path: ArtifactFile) -> gpd.GeoDataFrame:
    return _read_footprints(path, policy="keep").shapes


class TestReadBoundaries:
    """Union all valid components per source identity without inferring a z population."""

    @pytest.mark.parametrize("name", ["EntityID", "Geometry", "Type"])
    def test_arrow_view_encodings_keep_exact_text_and_wkb(self, tmp_path: Path, name: str) -> None:
        shape = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        path = _write_boundaries(tmp_path / "boundaries.parquet", [shape], ["001"])
        source = pq.read_table(path)
        kind = pa.binary_view() if name == "Geometry" else pa.string_view()
        pq.write_table(source.set_column(source.schema.get_field_index(name), name, source[name].cast(kind)), path)

        assert pq.read_schema(path).field(name).type == kind
        result = _read_footprints(path, policy="keep")

        assert result.source_ids.tolist() == ["001"]
        assert shapely.equals_exact(result.shapes.geometry.iloc[0], shape, 0)

    @pytest.mark.parametrize("plane_type", [pa.float16(), pa.float32()])
    def test_nullable_floating_planes_preserve_footprints(self, tmp_path: Path, plane_type: pa.DataType) -> None:
        shape = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        path = _write_boundaries(tmp_path / "boundaries.parquet", [shape, shape], ["001", "NA"])
        source = pq.read_table(path)
        planes = pa.array([None, 2.0], type=plane_type)
        pq.write_table(source.set_column(source.schema.get_field_index("ZIndex"), "ZIndex", planes), path)

        result = _read_footprints(path, policy="keep")

        assert result.source_ids.tolist() == ["001", "NA"]
        assert all(shapely.equals_exact(geometry, shape, 0) for geometry in result.shapes.geometry)

    @pytest.mark.parametrize("name", ["EntityID", "ZIndex", "Geometry", "Type"])
    def test_rejects_bad_physical_types_before_decoding_batches(
        self, tmp_path: Path, mocker: MockerFixture, name: str
    ) -> None:
        shape = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        path = _write_boundaries(tmp_path / "boundaries.parquet", [shape], ["001"])
        table = pq.read_table(path)
        invalid = {"EntityID": [1.0], "ZIndex": [True], "Geometry": [shape.wkb_hex], "Type": [{"kind": "Cell"}]}
        pq.write_table(table.set_column(table.schema.get_field_index(name), name, pa.array(invalid[name])), path)
        read = mocker.spy(geometry_module.pq.ParquetFile, "iter_batches")

        with pytest.raises(ReaderFormatError, match=rf"{name} dtype") as caught:
            _read_footprints(path, policy="keep")

        read.assert_not_called()
        assert caught.value.path == path
        assert caught.value.context.artifact == "cell boundaries"

    def test_keep_preserves_literal_components_vertices_holes_repeats_and_order(self, tmp_path: Path) -> None:
        outer = Polygon([(0, 0), (4, 0), (4, 4), (0, 4)], holes=[[(1, 1), (1, 2), (2, 2), (2, 1)]])
        island = Polygon([(6, 0), (7, 0), (6, 1)])
        invalid = Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])
        other = Polygon([(10, 0), (11, 0), (10, 1)])
        path = _write_boundaries(
            tmp_path / "boundaries.parquet",
            [MultiPolygon([outer, island]), other, invalid, invalid],
            ["bad", "good", "bad", "bad"],
        )

        result = _read_footprints(path, policy="keep")

        assert result.source_ids.tolist() == ["bad", "good"]
        assert result.shapes.index.tolist() == ["bad", "good"]
        assert result.shapes["geometry_representation"].tolist() == ["source_components", "union_footprint"]
        assert result.shapes.index.dtype == STRING_DTYPE
        geometry = result.shapes.geometry.iloc[0]
        assert isinstance(geometry, MultiPolygon)
        assert len(geometry.geoms) == 4
        for actual, expected in zip(geometry.geoms, [outer, island, invalid, invalid], strict=True):
            assert shapely.equals_exact(actual, expected, 0)
        assert not geometry.is_valid

    @pytest.mark.parametrize("policy", ["drop", "raise"])
    def test_invalid_slices_are_classified_as_whole_source_cells(
        self, tmp_path: Path, mocker: MockerFixture, policy: Literal["drop", "raise"]
    ) -> None:
        mocker.patch.object(geometry_module, "_BOUNDARY_BATCH_ROWS", 2)
        valid = Polygon([(0, 0), (2, 0), (0, 2)])
        invalid = Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])
        path = _write_boundaries(
            tmp_path / "boundaries.parquet", [valid, valid, invalid, invalid], ["bad", "good", "bad", "bad"]
        )
        if policy == "raise":
            with pytest.raises(ReaderFormatError, match=r"1 invalid geometries.*bad"):
                _read_footprints(path, policy=policy)
        else:
            result = _read_footprints(path, policy=policy)
            assert result.shapes.index.tolist() == ["good"]
            assert result.source_ids.tolist() == ["bad", "good"]

    def test_only_invalid_cells_keep_literal_components(self, tmp_path: Path) -> None:
        invalid = Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])
        path = _write_boundaries(tmp_path / "boundaries.parquet", [invalid, invalid], ["first", "second"])
        result = _read_footprints(path, policy="keep")
        assert result.shapes["geometry_representation"].tolist() == ["source_components", "source_components"]
        # The index representation does not depend on which cells are invalid.
        assert result.shapes.index.dtype == STRING_DTYPE
        with pytest.raises(ReaderFormatError, match="all cell boundaries dropped"):
            _read_footprints(path, policy="drop")

    @pytest.mark.parametrize("policy", ["keep", "drop", "raise"])
    def test_empty_slices_preserve_owner_order_and_occupied_plane_rows(
        self, tmp_path: Path, mocker: MockerFixture, policy: Literal["keep", "drop", "raise"]
    ) -> None:
        mocker.patch.object(geometry_module, "_BOUNDARY_BATCH_ROWS", 1)
        first = Polygon([(0, 0), (2, 0), (0, 2)])
        second = Polygon([(4, 0), (6, 0), (4, 2)])
        path = _write_boundaries(
            tmp_path / "boundaries.parquet", [MultiPolygon(), second, first, Polygon()], ["001", "002", "001", "002"]
        )
        source = pq.read_table(path).set_column(1, "ZIndex", pa.array([0, 0, 2, 2]))
        pq.write_table(source.append_column("ZLevel", pa.array([1.5, 1.5, 4.5, 4.5])), path)

        result = read_boundaries(path, include_footprints=True, boundary_z_layers=(2, 0), policy=policy)

        assert result.footprints is not None
        assert result.footprints.source_ids.tolist() == result.footprints.shapes.index.tolist() == ["001", "002"]
        assert result.footprints.shapes["geometry_representation"].tolist() == ["union_footprint", "union_footprint"]
        assert shapely.equals(result.footprints.shapes.geometry, [first, second]).all()
        assert list(result.planes) == [2, 0]
        for plane, cell, level, geometry in ((2, "001", 4.5, first), (0, "002", 1.5, second)):
            frame = result.planes[plane]
            assert frame.index.tolist() == [0]
            assert frame["EntityID"].tolist() == [cell]
            assert frame["ZIndex"].tolist() == [plane]
            assert frame["ZLevel"].tolist() == [level]
            assert shapely.equals_exact(frame.geometry.iloc[0], geometry, tolerance=0)

    @pytest.mark.parametrize("policy", ["keep", "drop", "raise"])
    def test_footprints_reject_an_owner_with_only_empty_slices(
        self, tmp_path: Path, policy: Literal["keep", "drop", "raise"]
    ) -> None:
        valid = Polygon([(0, 0), (2, 0), (0, 2)])
        path = _write_boundaries(
            tmp_path / "boundaries.parquet", [MultiPolygon(), valid, Polygon()], ["007", "008", "007"]
        )

        with pytest.raises(ReaderFormatError, match=r"cell IDs without occupied slices.*007") as caught:
            _read_footprints(path, policy=policy)

        assert caught.value.path == path

    @pytest.mark.parametrize("include_footprints", [False, True])
    def test_requested_plane_with_only_empty_rows_raises(self, tmp_path: Path, *, include_footprints: bool) -> None:
        valid = Polygon([(0, 0), (2, 0), (0, 2)])
        path = _write_boundaries(tmp_path / "boundaries.parquet", [MultiPolygon(), valid], ["001", "001"])
        pq.write_table(pq.read_table(path).set_column(1, "ZIndex", pa.array([0, 2])), path)

        with pytest.raises(ReaderFormatError, match="no occupied outlines at polygon z layer 0") as caught:
            read_boundaries(path, include_footprints=include_footprints, boundary_z_layers=(0,), policy="keep")

        assert caught.value.path == path

    def test_invalid_union_from_valid_slices_fails_without_representation_fallback(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        valid = Polygon([(0, 0), (2, 0), (0, 2)])
        invalid = Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])
        path = _write_boundaries(tmp_path / "boundaries.parquet", [valid], ["cell"])
        mocker.patch.object(
            geometry_module.gpd.GeoDataFrame,
            "dissolve",
            return_value=gpd.GeoDataFrame(geometry=[invalid], index=pd.Index(["cell"])),
        )
        with pytest.raises(ReaderFormatError, match="invalid projected footprints"):
            _read_footprints(path, policy="keep")

    def test_all_slices_and_same_plane_parts_preserve_holes_multipart_and_source_order(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        outer = Polygon([(0, 0), (4, 0), (4, 4), (0, 4)], holes=[[(1, 1), (2, 1), (2, 2), (1, 2)]])
        island = Polygon([(6, 0), (7, 0), (7, 1), (6, 1)])
        higher = Polygon([(8, 0), (9, 0), (9, 1), (8, 1)])
        other = Polygon([(10, 0), (11, 0), (11, 1), (10, 1)])
        path = _write_boundaries(
            tmp_path / "boundaries.parquet", [outer, other, island, higher], ["001", "cell-1", "001", "001"]
        )
        table = pq.read_table(path).set_column(1, "ZIndex", pa.array([0, 2, 0, 3]))
        pq.write_table(table, path)
        mocker.patch.object(geometry_module, "_BOUNDARY_BATCH_ROWS", 2)
        read = mocker.spy(geometry_module.pq.ParquetFile, "iter_batches")

        result = _read(path)

        assert result.index.tolist() == ["001", "cell-1"]
        assert result.index.name == "EntityID"
        assert result.geometry.iloc[0].equals(MultiPolygon([outer, island, higher]))
        assert result.geometry.iloc[1].equals(other)
        assert get_transformation(result, to_coordinate_system="global") == Identity()
        assert "ZIndex" not in result
        assert "unused" not in result
        assert read.call_args.kwargs["columns"] == ["EntityID", "ZIndex", "Geometry", "Type"]

    def test_selected_planes_keep_exact_source_rows_and_share_the_decode(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        outer = Polygon([(0, 0), (4, 0), (4, 4), (0, 4)], holes=[[(1, 1), (2, 1), (2, 2), (1, 2)]])
        island = Polygon([(6, 0), (7, 0), (7, 1), (6, 1)])
        path = _write_boundaries(tmp_path / "boundaries.parquet", [outer, island, outer], ["001", "001", "NA"])
        maximum = 2**64 - 1
        table = pq.read_table(path).set_column(1, "ZIndex", pa.array([maximum, maximum, None], type=pa.uint64()))
        pq.write_table(table.append_column("ZLevel", pa.array([4.5, None, 2.0])), path)
        mocker.patch.object(geometry_module, "_BOUNDARY_BATCH_ROWS", 2)
        batches = mocker.spy(pq.ParquetFile, "iter_batches")
        decode = mocker.spy(shapely, "from_wkb")

        result = read_boundaries(path, include_footprints=True, boundary_z_layers=(maximum,), policy="keep")

        assert batches.call_count == 1
        assert sum(len(call.args[0]) for call in decode.call_args_list) == 3
        assert result.footprints is not None
        assert result.footprints.shapes.index.tolist() == ["001", "NA"]
        plane = result.planes[maximum]
        assert plane.index.tolist() == [0, 1]
        assert plane["EntityID"].tolist() == ["001", "001"]
        assert plane["ZIndex"].tolist() == [maximum, maximum]
        assert plane["ZLevel"].iloc[0] == 4.5
        assert pd.isna(plane["ZLevel"].iloc[1])
        assert shapely.equals_exact(plane.geometry.iloc[0], outer, 0)
        assert shapely.equals_exact(plane.geometry.iloc[1], island, 0)

    def test_plane_only_skips_unselected_geometry_and_accepts_single_plane(self, tmp_path: Path) -> None:
        shape = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        path = _write_boundaries(tmp_path / "boundaries.parquet", [None, MultiPolygon(), shape], ["a", "a", "b"])
        table = pq.read_table(path).set_column(1, "ZIndex", pa.array([None, 1, 1]))
        pq.write_table(table, path)

        result = read_boundaries(path, include_footprints=False, boundary_z_layers=(1,), policy="keep")

        assert result.footprints is None
        assert list(result.planes) == [1]
        frame = result.planes[1]
        assert frame["EntityID"].tolist() == ["b"]
        assert "ZLevel" not in frame
        assert shapely.equals_exact(frame.geometry.iloc[0], shape, 0)
        with pytest.raises(
            ReaderFormatError, match=r"expected polygon z layers \[0\].*available polygon z layers \[1\]"
        ):
            read_boundaries(path, include_footprints=False, boundary_z_layers=(0,), policy="keep")

    def test_plane_policy_and_whole_cell_policy_apply_to_their_own_products(self, tmp_path: Path) -> None:
        valid = Polygon([(0, 0), (4, 0), (4, 4), (0, 4)])
        invalid = Polygon([(0, 0), (4, 4), (0, 4), (4, 0)])
        path = _write_boundaries(
            tmp_path / "boundaries.parquet", [MultiPolygon(), valid, invalid, valid], ["a", "a", "a", "b"]
        )
        pq.write_table(pq.read_table(path).set_column(1, "ZIndex", pa.array([2, 1, 2, 1])), path)

        complete = read_boundaries(path, include_footprints=True, boundary_z_layers=(2,), policy="keep")
        assert complete.footprints is not None
        footprint = complete.footprints.shapes.geometry.iloc[0]
        assert shapely.equals_exact(footprint, MultiPolygon([valid, invalid]), tolerance=0)

        result = read_boundaries(path, include_footprints=True, boundary_z_layers=(1,), policy="drop")
        assert result.footprints is not None
        assert result.footprints.shapes.index.tolist() == ["b"]
        assert result.planes[1]["EntityID"].tolist() == ["a", "b"]

        kept = read_boundaries(path, include_footprints=False, boundary_z_layers=(2,), policy="keep")
        assert shapely.equals_exact(kept.planes[2].geometry.iloc[0], invalid, 0)
        with pytest.raises(ReaderFormatError, match="all slices dropped at polygon z layer 2"):
            read_boundaries(path, include_footprints=False, boundary_z_layers=(2,), policy="drop")
        with pytest.raises(ReaderFormatError, match="invalid geometries"):
            read_boundaries(path, include_footprints=False, boundary_z_layers=(2,), policy="raise")

    def test_drop_removes_only_invalid_rows_from_a_plane_with_valid_slices(self, tmp_path: Path) -> None:
        shape = Polygon([(0, 0), (4, 0), (4, 4), (0, 4)])
        invalid = Polygon([(0, 0), (4, 4), (0, 4), (4, 0)])
        path = _write_boundaries(tmp_path / "boundaries.parquet", [shape, invalid, shape], ["a", "a", "b"])
        plane = read_boundaries(path, include_footprints=False, boundary_z_layers=(0,), policy="drop").planes[0]
        assert plane["EntityID"].tolist() == ["a", "b"]

    def test_decoding_batches_preserve_order(self, tmp_path: Path, mocker: MockerFixture) -> None:
        shape = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        path = _write_boundaries(
            tmp_path / "boundaries.parquet", [shape] * 7, ["007", "NA", "007", "0", "NA", "0", "007"]
        )
        mocker.patch.object(geometry_module, "_BOUNDARY_BATCH_ROWS", 2)

        result = _read_footprints(path, policy="keep")

        assert result.source_ids.tolist() == ["007", "NA", "0"]
        assert result.shapes.index.tolist() == ["007", "NA", "0"]
        assert all(value.equals(shape) for value in result.shapes.geometry)

    def test_empty_projected_population_fails(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.parquet"
        pq.write_table(
            pa.table(
                {
                    "EntityID": pa.array([], pa.string()),
                    "ZIndex": pa.array([], pa.uint64()),
                    "Geometry": pa.array([], pa.binary()),
                }
            ),
            path,
        )
        with pytest.raises(ReaderFormatError, match="no cell boundaries"):
            _read_footprints(ArtifactFile(path), policy="keep")

    @pytest.mark.parametrize("invalid", ["geometry", "id", "plane", "type"])
    def test_later_batch_failure_closes_parquet(self, tmp_path: Path, mocker: MockerFixture, invalid: str) -> None:
        shape = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        path = _write_boundaries(tmp_path / "boundaries.parquet", [shape] * 3, ["first", "second", "last"])
        table = pq.read_table(path)
        name, values = {
            "geometry": ("Geometry", pa.array([shapely.to_wkb(shape), shapely.to_wkb(shape), b"invalid"])),
            "id": ("EntityID", pa.array(["first", "second", None])),
            "plane": ("ZIndex", pa.array([0, 0, -1])),
            "type": ("Type", pa.array(["Cell", "Cell", "Nucleus"])),
        }[invalid]
        pq.write_table(table.set_column(table.schema.get_field_index(name), name, values), path)
        mocker.patch.object(geometry_module, "_BOUNDARY_BATCH_ROWS", 2)
        with pq.ParquetFile(path) as source:
            close = mocker.spy(source, "close")
            mocker.patch.object(geometry_module.pq, "ParquetFile", return_value=source)
            with pytest.raises(ReaderFormatError):
                _read_footprints(path, policy="keep")
            close.assert_called_once()

    def test_large_integer_ids_never_pass_through_float(self, tmp_path: Path) -> None:
        shape = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        path = _write_boundaries(tmp_path / "boundaries.parquet", [shape, shape], [2**53 + 1, 2**63 - 1])
        result = _read(path)
        assert result.index.tolist() == [str(2**53 + 1), str(2**63 - 1)]

    @pytest.mark.parametrize("invalid", ["missing", "empty-line", "3d", "line", "infinite", "wkb"])
    def test_malformed_geometry_is_never_repaired_or_dropped(self, tmp_path: Path, invalid: str) -> None:
        shape: BaseGeometry | None = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
        if invalid == "missing":
            shape = None
        elif invalid == "empty-line":
            shape = LineString()
        elif invalid == "3d":
            shape = Polygon([(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])
        elif invalid == "line":
            shape = LineString([(0, 0), (1, 1)])
        elif invalid == "infinite":
            shape = Polygon([(0, 0), (float("inf"), 0), (1, 1), (0, 1)])
        path = _write_boundaries(tmp_path / "boundaries.parquet", [shape], ["cell-1"])
        if invalid == "wkb":
            table = pq.read_table(path)
            pq.write_table(
                table.set_column(table.schema.get_field_index("Geometry"), "Geometry", pa.array([b"not WKB"])), path
            )
        with pytest.raises(ReaderFormatError, match="geometry"):
            _read(path)

    def test_parquet_failures_keep_context(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "bad.parquet")
        path.write_bytes(b"not Parquet")
        with pytest.raises(ValueError, match="Parquet") as caught:
            _read(path)
        assert any("merscope" in note and str(path) in note for note in caught.value.__notes__)

    def test_format_errors_are_not_annotated_twice(self, tmp_path: Path) -> None:
        path = _write_boundaries(tmp_path / "boundaries.parquet", [LineString([(0, 0), (1, 1)])], ["cell-1"])
        with pytest.raises(ReaderFormatError, match="nonplanar geometry") as caught:
            _read(path)
        assert not getattr(caught.value, "__notes__", [])

    def test_union_numerical_failure_keeps_source_context(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = _write_boundaries(
            tmp_path / "boundaries.parquet", [Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])], ["cell-1"]
        )
        error = shapely.errors.GEOSException("injected topology failure")
        mocker.patch.object(geometry_module.gpd.GeoDataFrame, "dissolve", side_effect=error)
        with pytest.raises(ReaderFormatError, match="footprint union failed") as caught:
            _read(path)
        assert caught.value.__cause__ is error
        assert caught.value.path == path

    @pytest.mark.parametrize("fail", [False, True])
    def test_parquet_owner_closes_before_return_or_read_failure(
        self, tmp_path: Path, mocker: MockerFixture, *, fail: bool
    ) -> None:
        path = _write_boundaries(
            tmp_path / "boundaries.parquet", [Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])], ["cell-1"]
        )
        with pq.ParquetFile(path) as source:
            close = mocker.spy(source, "close")
            mocker.patch.object(geometry_module.pq, "ParquetFile", return_value=source)
            if fail:
                mocker.patch.object(source, "iter_batches", side_effect=RuntimeError("injected"))
                with pytest.raises(RuntimeError, match="injected"):
                    _read(path)
            else:
                result = _read(path)
                assert result.geometry.iloc[0].area == 1
            close.assert_called_once()


@pytest.mark.parametrize("bad_height", [float("inf"), 2**53 + 1])
def test_heights_stay_with_selected_rows_across_batches(
    tmp_path: Path, mocker: MockerFixture, bad_height: float
) -> None:
    mocker.patch.object(geometry_module, "_BOUNDARY_BATCH_ROWS", 2)
    shapes = [shapely.box(i, 0, i + 1, 1) for i in range(6)]
    shapes[3] = Polygon()
    path = ArtifactFile(tmp_path / "boundaries.parquet")
    pq.write_table(
        pa.table(
            {
                "EntityID": ["a", "b", "a", "b", "a", "b"],
                "ZIndex": [2, 0, None, 0, 0, 0],
                "ZLevel": [bad_height, 3, bad_height, 7, None, 9],
                "Geometry": shapely.to_wkb(shapes),
            }
        ),
        path,
    )
    for combined in (False, True):
        result = read_boundaries(path, include_footprints=combined, boundary_z_layers=(0,), policy="keep")
        plane = result.planes[0]
        assert plane["EntityID"].tolist() == ["b", "a", "b"]
        assert plane["ZIndex"].tolist() == [0, 0, 0]
        assert pa.array(plane["ZLevel"]).to_pylist() == [3.0, None, 9.0]
        assert plane.geometry.to_wkb().tolist() == [shapes[i].wkb for i in (1, 4, 5)]
        with pytest.raises(ReaderFormatError, match="ZLevel"):
            read_boundaries(path, include_footprints=combined, boundary_z_layers=(2,), policy="keep")
