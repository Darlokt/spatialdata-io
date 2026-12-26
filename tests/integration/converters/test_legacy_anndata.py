"""Exercise explicit coordinate selection and owned legacy imports."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import dask.array as da
import numpy as np
import pandas as pd
import pytest
from anndata import AnnData, read_h5ad, settings
from anndata import read_zarr as read_anndata_zarr
from anndata.tests.helpers import assert_equal
from dask.callbacks import Callback
from scipy.sparse import csr_array
from spatialdata import SpatialData, read_zarr
from spatialdata.models import Labels2DModel, PointsModel, ShapesModel, TableModel
from spatialdata.transformations import (
    Affine,
    BaseTransformation,
    Scale,
    Translation,
    get_transformation,
    set_transformation,
)

from spatialdata_io import codex, cosmx, curio
from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.converters.legacy_anndata import from_legacy_anndata, to_legacy_anndata
from tests._assertions import numeric_array
from tests.integration._coordinates import before_and_after, check_grid, check_mapping
from tests.integration.readers.codex._fixtures import write_csv
from tests.integration.readers.cosmx._fixtures import write_cosmx_dataset
from tests.integration.readers.curio._fixtures import write_curio

if TYPE_CHECKING:
    from pytest_mock import MockerFixture

    from tests.integration._docstrings import RunDocstring


def _table() -> AnnData:
    counts = csr_array([[1, 0], [0, 2], [3, 4]], dtype=np.int16)
    table = AnnData(
        counts,
        obs=pd.DataFrame(
            {
                "annotation": pd.Categorical(["a", "b", "a"]),
                "region": pd.Categorical(["cells"] * 3),
                "instance_id": [9, 3, 5],
            },
            index=["cell9", "cell3", "cell5"],
        ),
        var=pd.DataFrame({"feature_kind": ["gene", "control"]}, index=["GeneB", "GeneA"]),
    )
    table.layers["counts"] = counts.copy()
    table.layers["dense_annotation"] = np.arange(6, dtype=np.float32).reshape(3, 2)
    table.raw = table.copy()
    table.obsm["spatial"] = np.array([[100.0, 101.0], [200.0, 201.0], [300.0, 301.0]])
    table.obsm["spatial_pixels"] = np.array([[10, 11], [20, 21], [30, 31]], dtype=np.int64)
    table.uns["experiment"] = {"name": "synthetic", "settings": [1, 2]}
    _declare(table, "spatial", "micrometer", "global")
    return table


def _declare(table: AnnData, key: str, units: str, frame: str) -> None:
    description: dict[str, object] = {
        "axes": ["x", "y"],
        "units": units,
        "frame": frame,
        "position": "source_cell_center",
    }
    if units == "micrometer":
        description["calibration"] = {frame: "synthetic: source coordinates calibrated in micrometres"}
    table.uns[POSITIONS_KEY] = {"schema_version": 1, "coordinates": {key: description}}


def _linked(kind: Literal["shapes", "labels", "points"] = "shapes") -> SpatialData:
    table = _table()
    table = TableModel.parse(table, region="cells", region_key="region", instance_key="instance_id")
    transform = Affine(
        np.array([[2.0, 0.0, 10.0], [0.0, -3.0, 20.0], [0.0, 0.0, 1.0]]), input_axes=("x", "y"), output_axes=("x", "y")
    )
    if kind == "shapes":
        shapes = ShapesModel.parse(
            np.array([[2.0, 1.0], [8.0, 4.0], [5.0, 3.0]]),
            geometry=0,
            radius=2.0,
            index=pd.Index([3, 9, 5]),
            transformations={"global": transform},
        )
        return SpatialData(shapes={"cells": shapes}, tables={"table": table})
    if kind == "points":
        points = PointsModel.parse(
            pd.DataFrame({"x": [2.0, 8.0, 5.0], "y": [1.0, 4.0, 3.0]}, index=pd.Index([3, 9, 5])),
            transformations={"global": transform},
        )
        return SpatialData(points={"cells": points}, tables={"table": table})
    pixels = np.zeros((6, 10), dtype=np.uint16)
    pixels[1:3, 2:4] = 3
    pixels[3:5, 7:10] = 9
    pixels[5, 5] = 5
    # Compatibility TODO (SpatialData)
    # Pass pixels directly once Labels2DModel.parse accepts integer NumPy arrays in its overloads.
    labels = Labels2DModel.parse(
        da.from_array(pixels), dims=("y", "x"), chunks=(3, 5), transformations={"global": transform}
    )
    return SpatialData(labels={"cells": labels}, tables={"table": table})


def _integrated() -> SpatialData:
    shapes = _linked().shapes["cells"].loc[[9]].copy()
    set_transformation(shapes, {"scan_a": Translation([10, 20], axes=("x", "y"))}, set_all=True)
    set_transformation(shapes, Translation([100, 30], axes=("x", "y")), to_coordinate_system="integrated")
    points = PointsModel.parse(
        pd.DataFrame({"x": [5.0, 2.0], "y": [3.0, 1.0]}, index=pd.Index([5, 9])),
        transformations={
            "scan_b": Translation([40, 50], axes=("x", "y")),
            "integrated": Scale([2.0, 3.0], axes=("x", "y")),
        },
    )
    table = _table()
    table.obs["region"] = pd.Categorical(["detections", "cells", "detections"])
    table.obs["instance_id"] = [9, 9, 5]
    table.obs["spatial_frame"] = pd.Categorical(["scan_b", "scan_a", "scan_b"])
    declaration = table.uns[POSITIONS_KEY]["coordinates"]["spatial"]
    declaration.pop("frame")
    declaration["frame_key"] = "spatial_frame"
    declaration["calibration"] = {"scan_a": "scan a calibration", "scan_b": "scan b calibration"}
    table = TableModel.parse(table, region=["cells", "detections"], region_key="region", instance_key="instance_id")
    return SpatialData(shapes={"cells": shapes}, points={"detections": points}, tables={"table": table})


def _assert_expression(actual: AnnData, expected: AnnData) -> None:
    assert isinstance(actual.X, csr_array)
    assert actual.X.dtype == np.int16
    assert actual.obs_names.tolist() == expected.obs_names.tolist()
    assert actual.var_names.tolist() == expected.var_names.tolist()
    assert_equal(actual.X, expected.X)
    assert_equal(actual.layers, expected.layers)
    assert_equal(actual.raw, expected.raw)


class TestToLegacyAnndata:
    def test_default_copies_a_table_without_consuming_absent_targets(self) -> None:
        table = _linked().tables["table"]
        with pytest.warns(UserWarning, match="not present"):
            source = SpatialData(tables={"table": table})

        actual = to_legacy_anndata(source)

        assert_equal(actual, table)
        assert actual is not table

    def test_default_preserves_physical_table_with_no_spatial_tasks(self) -> None:
        source = _linked("labels")
        original = source.tables["table"].copy()
        tasks: list[object] = []
        with Callback(posttask=lambda key, *_args: tasks.append(key)):
            actual = to_legacy_anndata(source)

        assert not tasks
        assert_equal(actual, original)
        assert actual is not source.tables["table"]
        assert isinstance(actual.X, csr_array)
        actual.X.data[0] = 90
        numeric_array(actual.obsm["spatial"])[0, 0] = 90
        actual.uns["experiment"]["settings"][0] = 90
        assert_equal(source.tables["table"], original)

    @pytest.mark.parametrize("kind", ["shapes", "labels", "points"])
    def test_centroids_apply_complete_transform_and_align_original_ids(
        self, tmp_path: Path, kind: Literal["shapes", "labels", "points"]
    ) -> None:
        source = _linked(kind)
        original = source.tables["table"].copy()

        expected = (
            [[27.0, 8.0], [16.0, 14.0], [21.0, 3.5]] if kind == "labels" else [[26.0, 8.0], [14.0, 17.0], [20.0, 11.0]]
        )
        for data in before_and_after(source, tmp_path / "linked.zarr"):
            if kind == "labels":
                check_grid(data.labels["cells"], "global", first=(11, 18.5), spacing=(2, -3))
            actual = to_legacy_anndata(data, position_source="centroids", coordinate_system="global")
            np.testing.assert_array_equal(actual.obsm["spatial"], expected)
            np.testing.assert_array_equal(actual.obsm["spatial_original"], original.obsm["spatial"])
            np.testing.assert_array_equal(actual.obsm["spatial_pixels"], original.obsm["spatial_pixels"])
            assert_equal(
                actual.uns[POSITIONS_KEY]["coordinates"]["spatial_original"],
                original.uns[POSITIONS_KEY]["coordinates"]["spatial"],
            )
            _assert_expression(actual, original)
        assert_equal(source.tables["table"], original)

    @pytest.mark.parametrize(
        ("units", "destination"), [("pixel", "spatial"), ("grid", "spatial_grid"), ("unknown", "spatial_source")]
    )
    def test_only_pixels_become_active_among_nonphysical_positions(self, units: str, destination: str) -> None:
        table = _table()
        del table.obsm["spatial_pixels"]
        xy = np.array([[2**53 + 1, 2], [3, 4], [5, 6]], dtype=np.int64)
        table.obsm["spatial"] = xy
        _declare(table, "spatial", units, "source")

        actual = to_legacy_anndata(SpatialData(tables={"table": table}))

        assert ("spatial" in actual.obsm) == (units == "pixel")
        np.testing.assert_array_equal(actual.obsm[destination], xy)
        assert numeric_array(actual.obsm[destination]).dtype == np.int64
        assert actual.uns[POSITIONS_KEY]["coordinates"][destination]["units"] == units
        assert actual.uns[POSITIONS_KEY]["coordinates"][destination]["frame"] == "source"

    def test_undeclared_coordinates_remain_unknown_and_native_only_tables_remain_native(self) -> None:
        table = _table()
        del table.uns[POSITIONS_KEY]
        actual = to_legacy_anndata(SpatialData(tables={"table": table}))
        assert "spatial" not in actual.obsm
        np.testing.assert_array_equal(actual.obsm["spatial_source"], table.obsm["spatial"])
        del table.obsm["spatial"]
        native = to_legacy_anndata(SpatialData(tables={"table": table}))
        assert "spatial" not in native.obsm
        np.testing.assert_array_equal(native.obsm["spatial_pixels"], table.obsm["spatial_pixels"])

    def test_native_centroids_do_not_replace_source_positions(self) -> None:
        source = _linked()
        table = source.tables["table"]
        del table.obsm["spatial"]
        _declare(table, "spatial_pixels", "pixel", "global")

        actual = to_legacy_anndata(source, position_source="centroids", coordinate_system="global")

        with pytest.raises(ValueError, match="spatial_pixels"):
            from_legacy_anndata(actual)
        np.testing.assert_array_equal(actual.obsm["spatial"], [[26, 8], [14, 17], [20, 11]])
        np.testing.assert_array_equal(actual.obsm["spatial_pixels"], table.obsm["spatial_pixels"])

    def test_centroids_combine_shapes_and_points_by_region_and_instance(self) -> None:
        source = _linked()
        shapes = source.shapes["cells"].loc[[9]].copy()
        transform = get_transformation(shapes, "global")
        assert isinstance(transform, BaseTransformation)
        points = PointsModel.parse(
            pd.DataFrame({"x": [5.0, 2.0], "y": [3.0, 1.0]}, index=pd.Index([5, 3])),
            transformations={"global": transform},
        )
        table = _table()
        table.obs["region"] = pd.Categorical(["cells", "detections", "detections"])
        table = TableModel.parse(table, region=["cells", "detections"], region_key="region", instance_key="instance_id")
        source = SpatialData(shapes={"cells": shapes}, points={"detections": points}, tables={"table": table})

        actual = to_legacy_anndata(source, position_source="centroids", coordinate_system="global")

        np.testing.assert_array_equal(actual.obsm["spatial"], [[26, 8], [14, 17], [20, 11]])
        assert actual.obs_names.tolist() == ["cell9", "cell3", "cell5"]
        _assert_expression(actual, table)

    def test_exports_integrated_centroids_with_prior_snapshots_and_provenance(self, tmp_path: Path) -> None:
        source = _integrated()
        original = source.tables["table"].copy()

        actual = to_legacy_anndata(
            source, position_source="centroids", coordinate_system="integrated", coordinate_system_units="micrometer"
        )

        _assert_expression(actual, original)
        assert_equal(actual.obs, original.obs)
        np.testing.assert_array_equal(actual.obsm["spatial"], [[4, 3], [108, 34], [10, 9]])
        np.testing.assert_array_equal(actual.obsm["spatial_original"], original.obsm["spatial"])
        np.testing.assert_array_equal(actual.obsm["spatial_pixels"], original.obsm["spatial_pixels"])
        assert numeric_array(actual.obsm["spatial"]).dtype == np.float64
        descriptions = actual.uns[POSITIONS_KEY]["coordinates"]
        assert descriptions["spatial_original"] == original.uns[POSITIONS_KEY]["coordinates"]["spatial"]
        assert descriptions["spatial"]["frame"] == "integrated"
        assert descriptions["spatial"]["units"] == "micrometer"
        assert descriptions["spatial"]["position"] == "linked_element_centroid: detections, cells"
        assert "caller" in descriptions["spatial"]["calibration"]["integrated"].lower()
        assert_equal(source.tables["table"], original)

        path = tmp_path / "integrated.h5ad"
        actual.write_h5ad(path)
        restored = from_legacy_anndata(read_h5ad(path)).tables["table"]
        _assert_expression(restored, original)
        np.testing.assert_array_equal(restored.obsm["spatial"], actual.obsm["spatial"])
        assert restored.uns[POSITIONS_KEY] == actual.uns[POSITIONS_KEY]

    @pytest.mark.parametrize("units", ["pixel", "grid"])
    def test_exports_integrated_native_centroids_without_table_unit_declarations(
        self, units: Literal["pixel", "grid"]
    ) -> None:
        source = _integrated()
        table = source.tables["table"]
        del table.uns[POSITIONS_KEY]

        actual = to_legacy_anndata(
            source, position_source="centroids", coordinate_system="integrated", coordinate_system_units=units
        )

        _assert_expression(actual, table)
        destination = "spatial" if units == "pixel" else "spatial_centroids"
        assert ("spatial" in actual.obsm) == (units == "pixel")
        np.testing.assert_array_equal(actual.obsm[destination], [[4, 3], [108, 34], [10, 9]])
        np.testing.assert_array_equal(actual.obsm["spatial_source"], table.obsm["spatial"])
        np.testing.assert_array_equal(actual.obsm["spatial_pixels"], table.obsm["spatial_pixels"])
        assert actual.uns[POSITIONS_KEY]["coordinates"][destination] == {
            "axes": ["x", "y"],
            "frame": "integrated",
            "units": units,
            "position": "linked_element_centroid: detections, cells",
        }

    def test_integrated_centroids_require_explicit_units(self) -> None:
        with pytest.raises(ValueError, match=r"integrated.*coordinate_system_units"):
            to_legacy_anndata(_integrated(), position_source="centroids", coordinate_system="integrated")

    @pytest.mark.parametrize("mapping", ["missing", "singular"])
    def test_integrated_centroids_validate_every_mapping_before_lazy_reads(self, mapping: str) -> None:
        source = _integrated()
        shapes = source.shapes["cells"]
        if mapping == "singular":
            set_transformation(shapes, Scale([1.0, 0.0], axes=("x", "y")), to_coordinate_system="integrated")
        else:
            set_transformation(shapes, {"scan_a": Translation([10, 20], axes=("x", "y"))}, set_all=True)
        tasks: list[object] = []
        expected = "invertible" if mapping == "singular" else "no transformation"
        with (
            Callback(pretask=lambda key, *_args: tasks.append(key)),
            pytest.raises(ValueError, match=f"cells.*{expected}.*integrated"),
        ):
            to_legacy_anndata(
                source,
                position_source="centroids",
                coordinate_system="integrated",
                coordinate_system_units="micrometer",
            )
        assert tasks == []

    def test_centroids_in_established_row_frame_select_its_original_population(self, tmp_path: Path) -> None:
        source = _integrated()

        actual = to_legacy_anndata(source, position_source="centroids", coordinate_system="scan_b")

        actual.write_h5ad(tmp_path / "scan.h5ad")
        for table in (actual, read_h5ad(tmp_path / "scan.h5ad")):
            TableModel.validate(table)
            assert table.uns[TableModel.ATTRS_KEY]["region"] == "detections"
            assert table.obs["instance_id"].tolist() == [9, 5]
        original = source.tables["table"][[0, 2]].copy()
        _assert_expression(actual, original)
        np.testing.assert_array_equal(actual.obsm["spatial"], [[42, 51], [45, 53]])
        np.testing.assert_array_equal(actual.obsm["spatial_original"], original.obsm["spatial"])

    def test_independent_physical_frames_require_explicit_population_selection(self) -> None:
        table = _table()
        table.obs["spatial_frame"] = pd.Categorical(["a", "b", "a"])
        declaration = table.uns[POSITIONS_KEY]["coordinates"]["spatial"]
        declaration.pop("frame")
        declaration["frame_key"] = "spatial_frame"
        declaration["calibration"] = {"a": "independent field a calibration", "b": "independent field b calibration"}
        source = SpatialData(tables={"table": table})
        with pytest.raises(ValueError, match=r"frame|coordinate_system"):
            to_legacy_anndata(source)

        actual = to_legacy_anndata(source, coordinate_system="a")

        assert actual.obs_names.tolist() == ["cell9", "cell5"]
        np.testing.assert_array_equal(actual.obsm["spatial"], table.obsm["spatial"][[0, 2]])
        _assert_expression(actual, table[["cell9", "cell5"]].copy())

    @pytest.mark.parametrize("collision", ["spatial_original", "spatial_centroids"])
    def test_centroid_destination_collisions_fail(self, collision: str) -> None:
        source = _linked()
        table = source.tables["table"]
        if collision == "spatial_centroids":
            del table.obsm["spatial"]
            _declare(table, "spatial_grid", "grid", "global")
            table.obsm["spatial_grid"] = np.zeros((3, 2))
        table.obsm[collision] = np.ones((3, 2))
        with pytest.raises(ValueError, match=collision):
            to_legacy_anndata(source, position_source="centroids", coordinate_system="global")

    def test_missing_referenced_target_id_fails_without_dropping_rows(self) -> None:
        source = _linked()
        observations = source.tables["table"].obs
        assert isinstance(observations, pd.DataFrame)
        observations.loc["cell9", "instance_id"] = 99
        original = source.tables["table"].copy()
        with pytest.raises(ValueError, match=r"99|missing|target"):
            to_legacy_anndata(source, position_source="centroids", coordinate_system="global")
        assert_equal(source.tables["table"], original)


class TestFromLegacyAnndata:
    def test_complete_conversions_keep_large_expression_sparse(self, mocker: MockerFixture) -> None:
        observations, features = 4000, 10_000
        values = np.arange(1, observations * 2 + 1, dtype=np.int32)
        indices = np.tile([0, features - 1], observations)
        indptr = np.arange(0, observations * 2 + 1, 2)
        counts = csr_array((values, indices, indptr), shape=(observations, features))
        source = AnnData(counts)
        source.obsm["spatial"] = np.column_stack((np.arange(observations), np.arange(observations) * 2))
        mocker.patch.object(csr_array, "toarray", side_effect=AssertionError("Expression must remain sparse"))
        mocker.patch.object(csr_array, "todense", side_effect=AssertionError("Expression must remain sparse"))

        imported = from_legacy_anndata(source, coordinate_system_units="pixel")
        exported = to_legacy_anndata(imported)

        for table in (imported.tables["table"], exported):
            assert isinstance(table.X, csr_array)
            assert table.X.shape == (observations, features)
            np.testing.assert_array_equal(table.X.data, values)
            np.testing.assert_array_equal(table.X.indices, indices)
            np.testing.assert_array_equal(table.X.indptr, indptr)

    def test_plain_legacy_pixels_preserve_vendor_fields_and_generate_points(self) -> None:
        source = _table()
        del source.obsm["spatial_pixels"]
        del source.uns[POSITIONS_KEY]
        original = source.copy()

        result = from_legacy_anndata(source, coordinate_system_units="pixel")

        assert list(result.points) == ["locations"]
        assert not result.shapes
        table = result.tables["table"]
        assert "spatial" not in table.obsm
        np.testing.assert_array_equal(table.obsm["spatial_pixels"], original.obsm["spatial"])
        assert table.obs["region"].tolist() == original.obs["region"].tolist()
        assert table.obs["instance_id"].tolist() == [9, 3, 5]
        assert table.obs["spatialdata_region"].tolist() == ["locations"] * 3
        assert table.obs["spatialdata_instance_id"].tolist() == [0, 1, 2]
        points = result.points["locations"].compute()
        np.testing.assert_array_equal(points[["x", "y"]].to_numpy(), original.obsm["spatial"])
        _assert_expression(table, original)
        assert isinstance(table.X, csr_array)
        table.X.data[0] = 90
        numeric_array(table.obsm["spatial_pixels"])[0, 0] = 90
        assert_equal(source, original)

    def test_declared_physical_positions_without_images_keep_their_units(self) -> None:
        source = _table()
        original = source.copy()
        result = from_legacy_anndata(source)
        table = result.tables["table"]
        np.testing.assert_array_equal(table.obsm["spatial"], original.obsm["spatial"])
        assert table.uns[POSITIONS_KEY]["coordinates"]["spatial"]["units"] == "micrometer"
        np.testing.assert_array_equal(result.points["locations"].compute()[["x", "y"]], original.obsm["spatial"])
        _assert_expression(table, original)
        assert_equal(source, original)

    def test_selected_library_subsets_original_rows_and_imports_only_its_images(self, tmp_path: Path) -> None:
        source = _table()
        del source.obsm["spatial_pixels"]
        del source.uns[POSITIONS_KEY]
        source.obs["library"] = pd.Categorical(["b", "a", "b"])
        image = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
        source.uns["spatial"] = {
            name: {"images": {"hires": image + i}, "scalefactors": {"tissue_hires_scalef": 0.5}}
            for i, name in enumerate(("a", "b"))
        }
        original = source.copy()

        result = from_legacy_anndata(source, library_id="b", library_key="library")

        table = result.tables["table"]
        assert table.obs_names.tolist() == ["cell9", "cell5"]
        assert table.obs["spatialdata_instance_id"].tolist() == [0, 2]
        assert set(result.images) == {"hires_image"}
        imported = result.images["hires_image"]
        np.testing.assert_array_equal(imported.data.compute(), (image + 1).transpose(2, 0, 1))
        for data in before_and_after(result, tmp_path / "library.zarr"):
            assert "spatialdata_io" not in data.attrs
            # Hires is half resolution. Legacy image indices start at the first pixel centre.
            check_grid(data.images["hires_image"], "legacy_b_pixels", first=(0, 0), spacing=(2, 2))
            points = data.points["locations"]
            xy = points.compute().loc[[0, 2], ["x", "y"]].to_numpy()
            check_mapping(get_transformation(points, "legacy_b_pixels"), xy, [[100, 101], [300, 301]])
        _assert_expression(table, original[["cell9", "cell5"]].copy())
        assert_equal(source, original)

    def test_selected_view_copies_aligned_slots_and_skips_unused_library(self, mocker: MockerFixture) -> None:
        source = _table()
        source.obs["library"] = pd.Categorical(["b", "a", "b"])
        source.uns["annotation_colors"] = np.array(["red", "blue"])
        source.obsp["distance"] = np.arange(9).reshape(3, 3)
        source.varp["similarity"] = np.arange(4).reshape(2, 2)
        source.varm["loading"] = np.array([[11], [13]])
        source.raw = source.copy()
        unused = mocker.MagicMock()
        unused.__deepcopy__ = mocker.Mock(side_effect=AssertionError("Unselected pixel buffer was copied"))
        source.uns["spatial"] = {"a": {"images": {"hires": unused}}, "b": {"metadata": {"value": [7]}}}

        view = source[[2, 1, 0], :1]
        selected = from_legacy_anndata(view, library_id="b", library_key="library").tables["table"]
        assert selected.obs_names.tolist() == ["cell5", "cell9"]
        assert selected.obs["spatialdata_instance_id"].tolist() == [0, 2]
        assert selected.obs["annotation"].cat.categories.tolist() == ["a"]
        np.testing.assert_array_equal(selected.uns["annotation_colors"], ["red"])
        np.testing.assert_array_equal(selected.obsp["distance"], [[8, 6], [2, 0]])
        np.testing.assert_array_equal(selected.varp["similarity"], [[0]])
        np.testing.assert_array_equal(selected.varm["loading"], [[11]])
        np.testing.assert_array_equal(selected.layers["dense_annotation"], [[4], [0]])
        assert selected.raw is not None
        assert isinstance(selected.raw.X, csr_array)
        assert selected.raw.var_names.tolist() == ["GeneB", "GeneA"]
        np.testing.assert_array_equal(selected.raw.X.data, [3, 4, 1])
        np.testing.assert_array_equal(selected.raw.to_adata().varm["loading"], [[11], [13]])
        selected.uns["spatial"]["b"]["metadata"]["value"][0] = 9
        selected.raw.X.data[0] = 6
        numeric_array(source.obsp["distance"])[2, 2] = 0
        assert source.uns["spatial"]["b"]["metadata"]["value"] == [7]
        assert source.raw is not None
        assert isinstance(source.raw.X, csr_array)
        np.testing.assert_array_equal(source.raw.X.data, [1, 2, 3, 4])
        assert selected.obsp["distance"][0, 0] == 8
        assert view.is_view

    def test_membership_only_selection_without_expression(self) -> None:
        source = AnnData(shape=(3, 1))
        source.obs["fov"] = ["3", "2", "3"]
        source.obsm["spatial"] = np.array([[3, 4], [8, 9], [5, 6]])
        result = from_legacy_anndata(source, library_id="3", library_key="fov", coordinate_system_units="pixel")
        table = result.tables["table"]
        assert table.X is None
        assert "spatial" not in table.uns
        assert table.obs["spatialdata_instance_id"].tolist() == [0, 2]
        np.testing.assert_array_equal(table.obsm["spatial_pixels"], [[3, 4], [5, 6]])

    def test_no_positions_retains_an_owned_unlinked_table_and_none_expression(self, tmp_path: Path) -> None:
        source = AnnData(obs=pd.DataFrame(index=["a", "b"]))
        source.obs["vendor_id"] = [17, 29]
        source.uns[TableModel.ATTRS_KEY] = {"region": ["old"], "region_key": "region", "instance_key": "id"}
        result = from_legacy_anndata(source)
        for data in before_and_after(result, tmp_path / "unlinked.zarr"):
            table = data.tables["table"]
            assert table.X is None
            assert not data.points
            assert not data.shapes
            assert TableModel.ATTRS_KEY not in table.uns
            assert POSITIONS_KEY not in table.uns
            assert not table.obsm
            assert table.obs["vendor_id"].tolist() == [17, 29]
        assert TableModel.ATTRS_KEY in source.uns

    @pytest.mark.parametrize("storage", ["h5ad", "anndata_zarr", "spatialdata_zarr"])
    def test_actual_import_persists_coordinates_linkage_and_payload(self, tmp_path: Path, storage: str) -> None:
        source = _table()
        result = from_legacy_anndata(source)
        table = result.tables["table"]
        path = tmp_path / storage
        if storage == "h5ad":
            table.write_h5ad(path)
            with settings.override(use_sparse_array_on_read=True):
                actual = read_h5ad(path)
        elif storage == "anndata_zarr":
            table.write_zarr(path)
            with settings.override(use_sparse_array_on_read=True):
                actual = read_anndata_zarr(path)
        else:
            result.write(path)
            with settings.override(use_sparse_array_on_read=True):
                restored = read_zarr(path)
            assert list(restored.points) == ["locations"]
            np.testing.assert_array_equal(
                restored.points["locations"].compute()[["x", "y"]], result.points["locations"].compute()[["x", "y"]]
            )
            actual = restored.tables["table"]
        _assert_expression(actual, table)
        np.testing.assert_array_equal(actual.obsm["spatial"], table.obsm["spatial"])
        assert actual.obs["spatialdata_instance_id"].tolist() == [0, 1, 2]
        assert isinstance(actual.obs["spatialdata_region"].dtype, pd.CategoricalDtype)
        declaration = actual.uns[POSITIONS_KEY]["coordinates"]["spatial"]
        assert declaration["units"] == "micrometer"
        assert declaration["frame"] == "global"
        assert declaration["calibration"]["global"]


class TestDirectReaderTableUse:
    def test_cosmx_pixel_frames_require_explicit_selection_after_storage(self, tmp_path: Path) -> None:
        data = write_cosmx_dataset(tmp_path, rasters=False)
        source = cosmx(data.root, elements=["table"], pixel_size_um=None)
        path = tmp_path / "cosmx.zarr"
        source.write(path)
        h5ad = tmp_path / "cosmx.h5ad"
        source.tables["table"].write_h5ad(h5ad)

        for result in (source, read_zarr(path), SpatialData(tables={"table": read_h5ad(h5ad)})):
            with pytest.raises(ValueError, match="coordinate_system"):
                to_legacy_anndata(result)
            local = to_legacy_anndata(result, coordinate_system="fov_2_pixels")
            np.testing.assert_array_equal(local.obsm["spatial"], [[2, 5], [6, 2]])
            exported = to_legacy_anndata(result, coordinate_system="global_pixels")
            with pytest.raises(ValueError, match="spatial_pixels"):
                from_legacy_anndata(exported)
            np.testing.assert_array_equal(
                exported.obsm["spatial"], [[1002, 5005.5], [1006, 5002.5], [3002.25, 7005], [3006.25, 7002]]
            )
            np.testing.assert_array_equal(exported.obsm["spatial_pixels"], [[2, 5], [6, 2], [2, 5], [6, 2]])

    @pytest.mark.parametrize("reader", ["curio", "calibrated_codex", "native_codex"])
    def test_table_access_copy_and_default_export_preserve_reader_output(self, tmp_path: Path, reader: str) -> None:
        if reader == "curio":
            write_curio(tmp_path)
            source = curio(tmp_path)
        else:
            write_csv(tmp_path / "cells.csv")
            source = codex(tmp_path, table_pixel_size_um=0.5 if reader == "calibrated_codex" else None)
        borrowed = source.tables["table"]
        original = borrowed.copy()
        assert borrowed is source.tables["table"]
        assert isinstance(borrowed.X, csr_array)
        assert isinstance(borrowed.obs, pd.DataFrame)
        borrowed.obs["analysis_group"] = pd.Categorical(["selected"] * borrowed.n_obs)
        assert "analysis_group" in source.tables["table"].obs
        owned = borrowed.copy()
        assert isinstance(owned.obs, pd.DataFrame)
        owned.obs["analysis_group"] = "changed"
        assert borrowed.obs["analysis_group"].tolist() == ["selected"] * borrowed.n_obs

        actual = to_legacy_anndata(source)

        assert_equal(actual, borrowed)
        assert actual.obs_names.tolist() == original.obs_names.tolist()
        assert actual.var_names.tolist() == original.var_names.tolist()
        assert_equal(actual.X, original.X)
        assert_equal(actual.layers, original.layers)
        if reader == "native_codex":
            assert "spatial" not in actual.obsm
            assert not actual.obsm
            assert isinstance(actual.obs, pd.DataFrame)
            assert isinstance(original.obs, pd.DataFrame)
            np.testing.assert_array_equal(actual.obs[["x", "y"]].to_numpy(), original.obs[["x", "y"]].to_numpy())
        else:
            np.testing.assert_array_equal(actual.obsm["spatial"], original.obsm["spatial"])
            declaration = actual.uns[POSITIONS_KEY]["coordinates"]["spatial"]
            assert declaration["units"] == "micrometer"
            assert declaration["calibration"]


def _legacy_example(*, with_image: bool) -> AnnData:
    adata = _table()
    del adata.obsm["spatial_pixels"]
    del adata.uns[POSITIONS_KEY]
    if with_image:
        adata.uns["spatial"] = {
            "sample": {
                "images": {"hires": np.zeros((4, 5, 3), dtype=np.uint8)},
                "scalefactors": {"tissue_hires_scalef": 0.5, "spot_diameter_fullres": 6.0},
            }
        }
    return adata


class TestDocumentationExamples:
    def test_docstring_from_legacy_anndata(self, run_docstring: RunDocstring) -> None:
        run_docstring(from_legacy_anndata, adata=_legacy_example(with_image=True))

    def test_docstring_to_legacy_anndata(self, run_docstring: RunDocstring) -> None:
        run_docstring(to_legacy_anndata, sdata=_linked())

    def test_guide_examples_execute_on_their_documented_input_kinds(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        guide = Path(__file__).parents[3] / "docs" / "user-guide" / "spatialdata" / "legacy_anndata.md"
        snippets = re.findall(r"```python\n(.*?)```", guide.read_text(encoding="utf-8"), flags=re.DOTALL)
        assert snippets
        monkeypatch.chdir(tmp_path)
        for snippet in snippets:
            source = _integrated() if 'coordinate_system="integrated"' in snippet else _linked()
            legacy = _legacy_example(with_image="from_legacy_anndata(adata)" in snippet)
            if 'library_id="sample_a"' in snippet:
                legacy.obs["library_id"] = pd.Categorical(["sample_a", "sample_b", "sample_a"])
                legacy.uns["spatial"] = {
                    "sample_a": {"metadata": {"source": "synthetic a"}},
                    "sample_b": {"metadata": {"source": "synthetic b"}},
                }
            table = source.tables["table"]
            if 'description["frame_key"]' in snippet:
                table.obs["frame"] = pd.Categorical(["a", "b", "a"])
                description = table.uns[POSITIONS_KEY]["coordinates"]["spatial"]
                description.pop("frame")
                description["frame_key"] = "frame"
                description["calibration"] = {"a": "field a calibration", "b": "field b calibration"}
            namespace: dict[str, object] = {
                "sdata": source,
                "adata": legacy,
                "table": table,
                "to_legacy_anndata": to_legacy_anndata,
                "from_legacy_anndata": from_legacy_anndata,
            }
            # Repository-owned executable examples are trusted source text.
            exec(compile(snippet, str(guide), "exec"), namespace)  # noqa: S102
        assert (tmp_path / "table.h5ad").is_file()


class TestLegacyCycles:
    @pytest.mark.parametrize("storage", ["h5ad", "anndata_zarr", "spatialdata_zarr"])
    def test_selected_pixel_library_preserves_reordered_locations(self, tmp_path: Path, storage: str) -> None:
        source = _table()
        del source.obsm["spatial_pixels"]
        del source.uns[POSITIONS_KEY]
        source.obs["library"] = pd.Categorical(["b", "a", "b"])
        image = np.arange(60, dtype=np.uint8).reshape(4, 5, 3)
        source.uns["spatial"] = {
            k: {
                "images": {"hires": image + i},
                "scalefactors": {"tissue_hires_scalef": 0.5, "spot_diameter_fullres": 6},
            }
            for i, k in enumerate(("a", "b"))
        }
        original = from_legacy_anndata(source, library_id="b", library_key="library")
        path = tmp_path / storage
        if storage == "spatialdata_zarr":
            original.write(path)
            original = read_zarr(path)
        exported = to_legacy_anndata(original)[[1, 0]].copy()
        assert list(exported.uns["spatial"]) == ["b"]
        if storage == "h5ad":
            exported.write_h5ad(path)
            exported = read_h5ad(path)
        elif storage == "anndata_zarr":
            exported.write_zarr(path)
            exported = read_anndata_zarr(path)
        restored = from_legacy_anndata(exported)
        table = restored.tables["table"]
        TableModel.validate(table)
        assert table.obs_names.tolist() == ["cell5", "cell9"]
        assert table.obs["spatialdata_instance_id"].tolist() == [2, 0]
        points = restored.points["locations"].compute()
        expected = [[300, 301], [100, 101]]
        np.testing.assert_array_equal(points.loc[[2, 0], ["x", "y"]].to_numpy(), expected)
        np.testing.assert_array_equal(table.obsm["spatial_pixels"], expected)
        np.testing.assert_array_equal(restored.images["hires_image"].values, (image + 1).transpose(2, 0, 1))
        assert isinstance(table.X, csr_array)
        np.testing.assert_array_equal(table.X.data, [3, 4, 1])

    def test_vizgen_style_physical_cycle(self) -> None:
        source = AnnData(csr_array([[5], [6], [7]]))
        source.obs["sample"] = pd.Categorical(["a", "b", "a"])
        source.obsm["spatial"] = np.array([[12.5, 31], [0, 1], [9.5, 22]])
        matrix = np.array([[2, 0, 20], [0, 2, 10], [0, 0, 1]])
        source.uns["spatial"] = {
            "a": {"scalefactors": {"transformation_matrix": matrix}},
            "b": {"metadata": {"sample": "other"}},
        }

        imported = from_legacy_anndata(
            source, library_id="a", library_key="sample", coordinate_system_units="micrometer"
        )
        table = to_legacy_anndata(imported)[[1, 0]].copy()
        declaration = table.uns[POSITIONS_KEY]["coordinates"]["spatial"]
        assert declaration["units"] == "micrometer"
        assert declaration["frame"] in declaration["calibration"]
        np.testing.assert_array_equal(table.uns["spatial"]["a"]["scalefactors"]["transformation_matrix"], matrix)

        restored = from_legacy_anndata(table)
        points = restored.points["locations"].compute()
        np.testing.assert_array_equal(points.loc[[2, 0], ["x", "y"]], [[9.5, 22], [12.5, 31]])
        actual = restored.tables["table"]
        assert actual.obs["spatialdata_instance_id"].tolist() == [2, 0]
        assert isinstance(actual.X, csr_array)
        np.testing.assert_array_equal(actual.X.data, [7, 5])
        assert_equal(actual, imported.tables["table"][[1, 0]].copy())
