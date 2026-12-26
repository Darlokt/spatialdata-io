"""Verify MERSCOPE footprint and slice geometry against the original cell population."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal
from scipy import sparse
from shapely.geometry import MultiPolygon, Polygon
from spatialdata import read_zarr
from spatialdata.models import get_table_keys
from spatialdata.testing import assert_spatial_data_objects_are_identical
from spatialdata.transformations import Identity, get_transformation

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.merscope import _geometry as merscope_geometry
from spatialdata_io.readers.merscope import merscope
from tests._assertions import json_object
from tests.integration.readers.merscope._fixtures import write_merscope_dataset

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


class TestFootprints:
    def test_boundary_batches_preserve_complete_products(self, tmp_path: Path, mocker: MockerFixture) -> None:
        fixture = write_merscope_dataset(
            tmp_path, profile="cellpose", invalid_first_cell=True, reassigned_transcripts=True
        )
        expected = merscope(fixture.root, vpt_directory=fixture.analysis)
        # One boundary row per decoding batch.
        mocker.patch.object(merscope_geometry, "_BOUNDARY_BATCH_ROWS", 1)

        actual = merscope(fixture.root, vpt_directory=fixture.analysis)

        assert_spatial_data_objects_are_identical(actual, expected)

    @pytest.mark.parametrize(("profile", "plane_dtype"), [("standard", "Int64"), ("cellpose", "float64")])
    def test_nullable_planes_preserve_xy_footprints(
        self,
        tmp_path: Path,
        profile: Literal["standard", "cellpose", "watershed"],
        plane_dtype: Literal["Int64", "float64"],
    ) -> None:
        fixture = write_merscope_dataset(tmp_path, profile=profile)
        expected = merscope(fixture.root, vpt_directory=fixture.vpt_directory)
        path = fixture.boundaries
        boundaries = gpd.read_parquet(path)
        planes = [None, 2, None, 0]
        boundaries["ZIndex"] = pd.array(planes, dtype="Int64") if plane_dtype == "Int64" else planes
        assert str(boundaries["ZIndex"].dtype) == plane_dtype
        boundaries.to_parquet(path)
        actual = merscope(fixture.root, vpt_directory=fixture.vpt_directory)
        name = "cell_boundaries"
        assert actual.shapes[name].index.equals(expected.shapes[name].index)
        assert actual.shapes[name].geometry.geom_equals_exact(expected.shapes[name].geometry, tolerance=0).all()
        actual_x = actual.tables["table"].X
        expected_x = expected.tables["table"].X
        assert isinstance(actual_x, sparse.csr_array)
        assert isinstance(expected_x, sparse.csr_array)
        assert_array_equal(actual_x.data, expected_x.data)

    def test_footprints_are_independent_of_selected_image_z_layers(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path, incomplete_z0=True)
        at_zero = merscope(fixture.root, mosaic_z_layers=(0,))
        at_two = merscope(fixture.root, mosaic_z_layers=(2,))
        zero_shapes = at_zero.shapes["cell_boundaries"]
        two_shapes = at_two.shapes["cell_boundaries"]
        assert zero_shapes.index.tolist() == ["1001", "2002", "3003"]
        assert all(zero_shapes.geometry.geom_equals(two_shapes.geometry))
        assert_array_equal(zero_shapes.geometry.area, [19, 4, 4])

    @pytest.mark.parametrize("profile", ["standard", "cellpose"])
    def test_boundaries_only_needs_no_count_header_or_cell_metadata(
        self, tmp_path: Path, profile: Literal["standard", "cellpose", "watershed"]
    ) -> None:
        fixture = write_merscope_dataset(tmp_path, profile=profile, incomplete_z0=True)
        for folder in {fixture.root, fixture.analysis}:
            for artifact in folder.glob("*.csv"):
                artifact.unlink()
        result = merscope(
            fixture.root,
            elements=("cell_boundaries",),
            vpt_directory=fixture.vpt_directory,
        )
        assert result.shapes["cell_boundaries"].index.tolist() == list(fixture.cell_ids)
        assert_array_equal(result.shapes["cell_boundaries"].geometry.area, [19, 4, 4])
        assert not result.tables

    def test_geometry_disabled_does_not_filter_or_require_polygons(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path, invalid_first_cell=True)
        fixture.boundaries.unlink()
        result = merscope(fixture.root, elements=("table", "transcripts", "mosaics"))
        assert result.tables["table"].obs_names.tolist() == list(fixture.cell_ids)
        assert not result.shapes


class TestInvalidGeometry:
    def test_invalid_geometry_fails_without_dropping_a_linked_cell(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path, invalid_first_cell=True)
        with pytest.raises(ReaderFormatError, match="invalid"):
            merscope(fixture.root, elements=("table", "cell_boundaries"), invalid_geometries="raise")

    @pytest.mark.parametrize(("profile", "current"), [("standard", False), ("cellpose", True), ("watershed", False)])
    def test_drop_whole_cell_keeps_original_transcript_population(
        self, tmp_path: Path, profile: Literal["standard", "cellpose", "watershed"], *, current: bool
    ) -> None:
        fixture = write_merscope_dataset(
            tmp_path, profile=profile, invalid_first_cell=True, reassigned_transcripts=current
        )
        result = merscope(fixture.root, vpt_directory=fixture.vpt_directory, invalid_geometries="drop")

        shapes = result.shapes["cell_boundaries"]
        table = result.tables["table"]
        assert shapes.index.tolist() == list(fixture.cell_ids[1:])
        assert table.obs_names.tolist() == list(fixture.cell_ids[1:])
        assert isinstance(table.X, sparse.csr_array)
        increment = 0 if profile == "standard" else 100
        assert_array_equal(table.X.data, [4 + increment, 3 + increment, 1 + increment])
        blank = table.obsm["blank"]
        assert isinstance(blank, sparse.csr_array)
        assert_array_equal(blank.data, [5 + increment])
        events = result.points["transcripts"].compute()
        column = "cell_id" if profile == "standard" or current else "original_cell_id"
        assert events[column].tolist() == (
            [*fixture.cell_ids, "-1"] if column == "cell_id" else ["1001", "2002", "3003", "-1"]
        )

    @pytest.mark.parametrize("profile", ["standard", "cellpose"])
    def test_keep_marks_invalid_cell_source_components(
        self, tmp_path: Path, profile: Literal["standard", "cellpose", "watershed"]
    ) -> None:
        fixture = write_merscope_dataset(tmp_path, profile=profile, invalid_first_cell=True)
        result = merscope(fixture.root, vpt_directory=fixture.vpt_directory)

        shapes = result.shapes["cell_boundaries"]
        assert shapes.index.tolist() == list(fixture.cell_ids)
        assert shapes["geometry_representation"].tolist() == ["source_components", "union_footprint", "union_footprint"]
        geometry = shapes.geometry.iloc[0]
        assert isinstance(geometry, MultiPolygon)
        assert len(geometry.geoms) == 3

    def test_invalid_components_and_marker_survive_zarr(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path / "source", invalid_first_cell=True)
        result = merscope(fixture.root)
        output = tmp_path / "output.zarr"
        result.write(output)
        restored = read_zarr(output).shapes["cell_boundaries"]
        expected = result.shapes["cell_boundaries"]
        assert restored.geometry.to_wkb().tolist() == expected.geometry.to_wkb().tolist()
        # Zarr restores the Arrow-backed string index with pandas' default string dtype.
        pd.testing.assert_series_equal(
            restored["geometry_representation"], expected["geometry_representation"], check_index_type=False
        )

    def test_all_cells_dropped_fails_as_requested_element(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path)
        path = fixture.boundaries
        frame = gpd.read_parquet(path)
        invalid = MultiPolygon([Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])])
        frame.geometry = gpd.GeoSeries([invalid] * len(frame), index=frame.index)
        frame.to_parquet(path)
        with pytest.raises(ReaderFormatError, match="all cell boundaries dropped"):
            merscope(fixture.root, invalid_geometries="drop")


class TestBoundarySlices:
    def test_polygon_planes_use_source_slices_and_leave_whole_cell_linkage(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path, incomplete_z0=True)
        result = merscope(
            fixture.root,
            elements=("table", "cell_boundaries", "cell_boundary_slices", "transcripts", "mosaics"),
            mosaic_z_layers=(0,),
            boundary_z_layers=(2, 0),
        )
        assert list(result.images) == ["mosaic_z0"]
        assert list(result.shapes) == ["cell_boundaries", "cell_boundaries_z2", "cell_boundaries_z0"]
        plane = result.shapes["cell_boundaries_z2"]
        assert plane["EntityID"].tolist() == ["1001", "2002"]
        assert plane["ZIndex"].tolist() == [2, 2]
        assert plane["ZLevel"].tolist() == [4.5, 4.5]
        assert_array_equal(plane.geometry.area, [12, 4])
        assert get_transformation(plane, to_coordinate_system="global") == Identity()
        table = result.tables["table"]
        assert get_table_keys(table) == ("cell_boundaries", "cells_region", "EntityID")
        assert table.obs_names.tolist() == ["1001", "2002", "3003"]
        assert_array_equal(result.shapes["cell_boundaries"].geometry.area, [19, 4, 4])

    @pytest.mark.parametrize("include_footprints", [False, True])
    def test_empty_slice_keeps_complete_table_and_transcript_population(
        self, tmp_path: Path, *, include_footprints: bool
    ) -> None:
        fixture = write_merscope_dataset(tmp_path, profile="cellpose2", incomplete_z0=True, reassigned_transcripts=True)
        path = fixture.boundaries
        boundaries = gpd.read_parquet(path)
        empty = boundaries.iloc[[-1]].copy()
        empty["ID"] = len(boundaries)
        empty["ZIndex"] = 2
        empty["ZLevel"] = 4.5
        empty["Geometry"] = gpd.GeoSeries([MultiPolygon()], index=empty.index)
        gpd.GeoDataFrame(pd.concat([empty, boundaries], ignore_index=True), geometry="Geometry").to_parquet(path)

        result = merscope(
            fixture.root,
            elements=("table", "cell_boundaries", "cell_boundary_slices", "transcripts")
            if include_footprints
            else ("table", "cell_boundary_slices", "transcripts"),
            vpt_directory=fixture.analysis,
            boundary_z_layers=(2,),
        )
        table = result.tables["table"]
        if include_footprints:
            footprints = result.shapes["cell_boundaries"]
            assert footprints.index.tolist() == [fixture.cell_ids[2], *fixture.cell_ids[:2]]
            assert_array_equal(footprints.geometry.area, [4, 19, 4])
            assert get_table_keys(table) == ("cell_boundaries", "cells_region", "EntityID")
        else:
            assert list(result.shapes) == ["cell_boundaries_z2"]
            assert "spatialdata_attrs" not in table.uns
        assert result.shapes["cell_boundaries_z2"]["EntityID"].tolist() == list(fixture.cell_ids[:2])
        assert table.obs_names.tolist() == list(fixture.cell_ids)
        assert result.points["transcripts"].compute()["cell_id"].tolist() == [*fixture.cell_ids, "-1"]

    def test_watershed_slice_only_geoarrow_roundtrip(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path, profile="watershed")
        path = fixture.boundaries
        frame = gpd.read_parquet(path)
        original = frame.geometry.tolist()
        polygon = original[2]
        assert isinstance(polygon, MultiPolygon)
        original[2] = polygon.geoms[0]
        frame.geometry = gpd.GeoSeries(original, index=frame.index)
        frame.to_parquet(path)
        for file in fixture.analysis.glob("*.csv"):
            file.unlink()
        slices = merscope(fixture.root, elements=("cell_boundary_slices",), boundary_z_layers=(0,), vpt_directory="vpt")
        assert set(slices.shapes) == {"cell_boundaries_z0"}
        expected = slices.shapes["cell_boundaries_z0"]
        assert isinstance(expected.geometry.iloc[1], Polygon)
        assert json_object(slices.attrs, "spatialdata_io", "dataset", "source")["segmentation"] == "watershed"
        store = tmp_path / "planes.zarr"
        slices.write(store, shapes_geometry_encoding="geoarrow")
        plane = read_zarr(store).shapes["cell_boundaries_z0"]
        assert plane["EntityID"].tolist() == list(fixture.cell_ids)
        assert plane["ZIndex"].tolist() == [0, 0, 0]
        assert pd.isna(plane["ZLevel"].iloc[2])
        assert plane.geometry.geom_equals(expected.geometry).all()


class TestOriginalPopulations:
    def test_invalid_geometry_drop_does_not_hide_original_foreign_identity(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path, invalid_first_cell=True)
        path = fixture.boundaries
        frame = gpd.read_parquet(path)
        frame.loc[frame["EntityID"] == 1001, "EntityID"] = 9999
        frame.to_parquet(path)
        with pytest.raises(ReaderFormatError, match=r"original.*populations"):
            merscope(fixture.root, invalid_geometries="drop")

    def test_drop_cannot_hide_extra_invalid_foreign_boundary(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path)
        path = fixture.boundaries
        frame = gpd.read_parquet(path)
        extra = frame.iloc[:1].copy()
        extra["EntityID"] = 9999
        extra.geometry = gpd.GeoSeries([Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])], index=extra.index)
        gpd.GeoDataFrame(pd.concat([frame, extra], ignore_index=True)).to_parquet(path)
        with pytest.raises(ReaderFormatError, match=r"original.*populations"):
            merscope(fixture.root, invalid_geometries="drop")

    def test_geometry_drop_does_not_hide_conflicting_source_annotations(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path, invalid_first_cell=True)
        path = fixture.root / "cell_metadata.csv"
        frame = pd.read_csv(path, index_col=0)
        frame["dataset_id"] = ["other", "slide_region", "slide_region"]
        frame.to_csv(path)
        with pytest.raises(ReaderFormatError, match=r"conflicting source.*dataset_id"):
            merscope(fixture.root, invalid_geometries="drop")

    @pytest.mark.parametrize("kind", ["occupied", "invalid", "empty"])
    def test_foreign_slice_owner_precedes_filtering(self, tmp_path: Path, kind: str) -> None:
        fixture = write_merscope_dataset(tmp_path, invalid_first_cell=kind == "invalid")
        path = fixture.boundaries
        frame = gpd.read_parquet(path)
        frame.loc[1, "EntityID"] = 9999
        if kind == "empty":
            frame.geometry = frame.geometry.where(frame.index != 1, MultiPolygon())
        frame.to_parquet(path)
        subset = merscope(fixture.root, elements=("table", "cell_boundary_slices"), boundary_z_layers=(0,))
        assert subset.tables["table"].obs_names.tolist() == list(fixture.cell_ids)
        assert "cells_region" not in subset.tables["table"].obs
        with pytest.raises(ReaderFormatError, match="9999") as caught:
            merscope(
                fixture.root,
                elements=("table", "cell_boundary_slices"),
                boundary_z_layers=(0, 2),
                invalid_geometries="drop",
            )
        assert any(str(path) in note for note in caught.value.__notes__)
        with pytest.raises(ReaderFormatError, match="9999"):
            merscope(
                fixture.root,
                elements=("table", "cell_boundary_slices", "cell_boundaries"),
                boundary_z_layers=(0,),
                invalid_geometries="drop",
            )

    def test_missing_footprint_and_repeated_slice_owners(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path)
        path = fixture.boundaries
        frame = gpd.read_parquet(path)
        frame.loc[3, "EntityID"] = 2002
        frame.to_parquet(path)
        subset = merscope(fixture.root, elements=("table", "cell_boundary_slices"), boundary_z_layers=(0,))
        assert subset.shapes["cell_boundaries_z0"]["EntityID"].tolist() == ["1001", "2002", "2002"]
        assert subset.tables["table"].obs_names.tolist() == list(fixture.cell_ids)
        with pytest.raises(ReaderFormatError, match="3003"):
            merscope(fixture.root, elements=("table", "cell_boundaries"))

    def test_drop_preserves_valid_sibling_and_original_events(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(
            tmp_path, profile="cellpose", invalid_first_cell=True, reassigned_transcripts=True
        )
        counts = fixture.analysis / "cell_by_gene.csv"
        counts.write_text(counts.read_text().replace("9001,101,", f"9001,{2**24 + 1},"))
        meta = fixture.analysis / "cell_metadata.csv"
        frame = pd.read_csv(meta, dtype=str, keep_default_na=False)
        frame["fov"] = ["", "9007199254740993", "12.0"]
        frame.iloc[::-1].to_csv(meta, index=False)
        path = fixture.boundaries
        gpd.read_parquet(path).iloc[[0, 2, 1, 3]].to_parquet(path)
        data = merscope(
            fixture.root,
            elements=("table", "cell_boundaries", "cell_boundary_slices", "transcripts"),
            vpt_directory="vpt",
            boundary_z_layers=(0,),
            invalid_geometries="drop",
        )
        table = data.tables["table"]
        assert table.obs_names.tolist() == ["9002", "9003"]
        assert table.obs["fov"].dtype == np.dtype("uint64")
        assert table.obs["fov"].tolist() == [9007199254740993, 12]
        assert isinstance(table.X, sparse.csr_array)
        assert table.X.dtype == np.dtype("float32")
        assert_array_equal(table.obsm["spatial"], [[10, 1], [21, 1]])
        blanks = table.obsm["blank"]
        assert isinstance(blanks, sparse.csr_array | sparse.csr_matrix)
        assert_array_equal(blanks.data, [105])
        assert data.shapes["cell_boundaries_z0"]["EntityID"].tolist() == list(fixture.cell_ids)
        assert data.shapes["cell_boundaries"].index.tolist() == ["9002", "9003"]
        table.obs["EntityID"] = "modified"
        assert data.points["transcripts"].compute()["cell_id"].tolist() == [*fixture.cell_ids, "-1"]
        without_table = merscope(
            fixture.root, elements=("cell_boundaries", "transcripts"), vpt_directory="vpt", invalid_geometries="drop"
        )
        assert without_table.points["transcripts"].compute()["cell_id"].tolist() == [*fixture.cell_ids, "-1"]

    def test_slices_do_not_define_event_population(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path, incomplete_z0=True)
        events = fixture.root / "detected_transcripts.csv"
        events.write_text("gene,global_x,global_y,cell_id\nGeneA,1,2,2002\nGeneA,2,1,unknown\n")
        partial_cells = merscope(fixture.root, elements=("transcripts", "cell_boundary_slices"), boundary_z_layers=(0,))
        assert partial_cells.points["transcripts"].compute()["cell_id"].tolist() == ["2002", "unknown"]
        for complete in ("table", "cell_boundaries"):
            result = merscope(fixture.root, elements=("transcripts", complete))
            with pytest.raises(ReaderFormatError, match="unknown assigned cells"):
                result.points["transcripts"].compute()


def test_unindexed_boundaries_have_the_same_footprints_in_all_mode(tmp_path: Path) -> None:
    fixture = write_merscope_dataset(tmp_path)
    boundaries = gpd.read_parquet(fixture.boundaries)
    boundaries["ZIndex"] = pd.array([None] * len(boundaries), dtype="UInt64")
    boundaries.to_parquet(fixture.boundaries)

    expected = merscope(fixture.root, elements=("cell_boundaries",))
    discovered = merscope(fixture.root, elements="all")
    assert list(discovered.shapes) == ["cell_boundaries"]
    footprints = discovered.shapes["cell_boundaries"]
    assert_array_equal(footprints.geometry.area, [19, 4, 4])
    pd.testing.assert_frame_equal(footprints, expected.shapes["cell_boundaries"])
