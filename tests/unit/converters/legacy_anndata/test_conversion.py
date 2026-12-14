"""Check public selection, calibration and mutation boundaries."""

from __future__ import annotations

import inspect
from typing import Literal

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from anndata.tests.helpers import assert_equal
from dask.callbacks import Callback
from scipy.sparse import csr_array, csr_matrix
from spatialdata import SpatialData
from spatialdata.models import ShapesModel
from spatialdata.transformations import Identity

from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.converters import legacy_anndata
from spatialdata_io.converters.legacy_anndata import from_legacy_anndata, to_legacy_anndata
from tests._assertions import numeric_array


def _table(*, units: Literal["micrometer", "pixel", "grid", "unknown"] = "micrometer") -> AnnData:
    table = AnnData(csr_array([[1], [2]], dtype=np.int16), obs=pd.DataFrame(index=["first", "second"]))
    table.obsm["spatial"] = np.asarray([[10.0, 20.0], [30.0, 40.0]])
    description: dict[str, object] = {
        "axes": ["x", "y"],
        "units": units,
        "frame": "sample",
        "position": "vendor_centre",
    }
    if units == "micrometer":
        description["calibration"] = {"sample": "verified acquisition calibration"}
    table.uns[POSITIONS_KEY] = {"schema_version": 1, "coordinates": {"spatial": description}}
    return table


def _linked(*, units: Literal["micrometer", "pixel", "grid", "unknown"] = "micrometer") -> SpatialData:
    table = _table(units=units)
    table.obs["region"] = pd.Categorical(["cells", "cells"])
    table.obs["id"] = [11, 8]
    table.uns["spatialdata_attrs"] = {"region": "cells", "region_key": "region", "instance_key": "id"}
    shapes = ShapesModel.parse(
        np.asarray([[2.0, 3.0], [4.0, 5.0]]),
        geometry=0,
        radius=1.0,
        index=pd.Index([8, 11]),
        transformations={"sample": Identity()},
    )
    return SpatialData(tables={"table": table}, shapes={"cells": shapes})


class TestToLegacyAnndata:
    @pytest.mark.parametrize("names", [(), ("one", "two")])
    def test_requires_unambiguous_table(self, names: tuple[str, ...]) -> None:
        sdata = SpatialData(tables={name: _table() for name in names})
        with pytest.raises(ValueError, match="table_name"):
            to_legacy_anndata(sdata)

    @pytest.mark.parametrize("name", ["", "missing"])
    def test_rejects_unknown_table(self, name: str) -> None:
        with pytest.raises(ValueError, match="Unknown table_name"):
            to_legacy_anndata(SpatialData(tables={"table": _table()}), table_name=name)

    @pytest.mark.parametrize("frame", ["", 3, False])
    def test_rejects_invalid_frame_option(self, frame: str | int) -> None:
        with pytest.raises(TypeError, match="coordinate_system"):
            to_legacy_anndata(SpatialData(tables={"table": _table()}), coordinate_system=frame)  # pyrefly: ignore[bad-argument-type] - Exercise untrusted public options.

    @pytest.mark.parametrize("mode", ["", "geometry", True])
    def test_rejects_unknown_position_source(self, *, mode: str | bool) -> None:
        with pytest.raises(ValueError, match="position_source"):
            to_legacy_anndata(SpatialData(tables={"table": _table()}), position_source=mode)  # pyrefly: ignore[bad-argument-type] - Exercise untrusted public options.

    def test_rejects_unestablished_frame(self) -> None:
        with pytest.raises(ValueError, match="No table position declaration"):
            to_legacy_anndata(SpatialData(tables={"table": _table()}), coordinate_system="unknown")

    @pytest.mark.parametrize("units", ["", "um", "unknown", True])
    def test_rejects_unsupported_coordinate_system_units(self, *, units: str | bool) -> None:
        with pytest.raises(ValueError, match="coordinate_system_units"):
            to_legacy_anndata(_linked(), position_source="centroids", coordinate_system_units=units)  # pyrefly: ignore[bad-argument-type] - Exercise untrusted public options.

    def test_table_export_does_not_accept_destination_units(self) -> None:
        with pytest.raises(ValueError, match="only with position_source='centroids'"):
            to_legacy_anndata(_linked(), coordinate_system="sample", coordinate_system_units="micrometer")

    def test_rejects_conflicting_units_for_same_frame(self) -> None:
        table = _table()
        table.obsm["native"] = np.ones((2, 2))
        table.uns[POSITIONS_KEY]["coordinates"]["native"] = {
            "axes": ["x", "y"],
            "units": "pixel",
            "frame": "sample",
            "position": "native_index",
        }
        with pytest.raises(ValueError, match="Conflicting position units"):
            to_legacy_anndata(SpatialData(tables={"table": table}))

    def test_centroid_units_cannot_override_existing_declaration(self) -> None:
        with pytest.raises(ValueError, match=r"Conflicting position units.*sample"):
            to_legacy_anndata(_linked(), position_source="centroids", coordinate_system_units="pixel")

    def test_centroid_units_can_confirm_existing_declaration(self) -> None:
        sdata = _linked()
        expected = to_legacy_anndata(sdata, position_source="centroids")
        actual = to_legacy_anndata(sdata, position_source="centroids", coordinate_system_units="micrometer")
        assert_equal(actual, expected)

    def test_selects_explicit_native_frame_while_preserving_physical_positions(self) -> None:
        table = _table()
        table.obsm["spatial_grid"] = np.ones((2, 2), dtype=np.int16)
        table.uns[POSITIONS_KEY]["coordinates"]["spatial_grid"] = {
            "axes": ["x", "y"],
            "units": "grid",
            "frame": "capture",
            "position": "capture_grid",
        }
        table.obsm["X_spatial"] = np.zeros((2, 2))
        exported = to_legacy_anndata(SpatialData(tables={"table": table}), coordinate_system="capture")
        assert "spatial" not in exported.obsm
        np.testing.assert_array_equal(exported.obsm["spatial_original"], table.obsm["spatial"])
        for key in ("spatial_grid", "X_spatial"):
            np.testing.assert_array_equal(exported.obsm[key], table.obsm[key])

    def test_requires_established_units_for_centroids(self) -> None:
        sdata = _linked(units="unknown")
        with pytest.raises(ValueError, match="units are unknown"):
            to_legacy_anndata(sdata, position_source="centroids")

    def test_does_not_infer_centroid_frame_from_global_name(self) -> None:
        sdata = _linked()
        del sdata.tables["table"].uns[POSITIONS_KEY]
        with pytest.raises(ValueError, match="established coordinate frame"):
            to_legacy_anndata(sdata, position_source="centroids")

    @pytest.mark.parametrize(
        ("units", "destination"), [("micrometer", "spatial_original"), ("grid", "spatial_centroids")]
    )
    def test_rejects_occupied_centroid_destinations(
        self, units: Literal["micrometer", "grid"], destination: str
    ) -> None:
        sdata = _linked(units=units)
        sdata.tables["table"].obsm[destination] = np.zeros((2, 2))
        before = sdata.tables["table"].copy()
        with pytest.raises(ValueError, match="occupied"):
            to_legacy_anndata(sdata, position_source="centroids")
        assert_equal(sdata.tables["table"], before)

    def test_centroids_preserve_separate_verified_physical_embedding(self) -> None:
        sdata = _linked()
        table = sdata.tables["table"]
        table.obsm["verified_centres"] = table.obsm.pop("spatial")
        table.uns[POSITIONS_KEY]["coordinates"]["verified_centres"] = table.uns[POSITIONS_KEY]["coordinates"].pop(
            "spatial"
        )
        exported = to_legacy_anndata(sdata, position_source="centroids")
        np.testing.assert_array_equal(exported.obsm["spatial"], [[4.0, 5.0], [2.0, 3.0]])
        assert "spatial_original" not in exported.obsm
        np.testing.assert_array_equal(exported.obsm["verified_centres"], [[10.0, 20.0], [30.0, 40.0]])

    def test_positionless_output_is_owned_and_sparse(self) -> None:
        table = AnnData(csr_matrix([[2], [7]], dtype=np.int32))
        output = to_legacy_anndata(SpatialData(tables={"table": table}))
        assert "spatial" not in output.obsm
        assert isinstance(output.X, csr_array)
        output.X.data[0] = 99
        assert isinstance(table.X, csr_matrix)
        assert table.X.data[0] == 2


class TestFromLegacyAnndata:
    @pytest.mark.parametrize("rgb", [0, "rgb", np.bool_(1)])
    def test_rejects_invalid_rgb_option(self, rgb: int | str | np.bool_) -> None:
        with pytest.raises(TypeError, match="rgb"):
            from_legacy_anndata(_table(), rgb=rgb)  # pyrefly: ignore[bad-argument-type] - Exercise untrusted RGB options.

    @pytest.mark.parametrize("units", ["grid", "unknown"])
    def test_rejects_unsupported_declared_legacy_units(self, units: Literal["grid", "unknown"]) -> None:
        with pytest.raises(ValueError, match="pixel or micrometer"):
            from_legacy_anndata(_table(units=units))

    def test_rejects_legacy_scale_as_physical_calibration(self) -> None:
        table = _table()
        table.uns["spatial"] = {
            "sample": {
                "images": {"hires": np.zeros((2, 3, 3), dtype=np.uint8)},
                "scalefactors": {"tissue_hires_scalef": 1.0},
            }
        }
        with pytest.raises(ValueError, match="physical image mapping"):
            from_legacy_anndata(table)

    @pytest.mark.parametrize("key", ["spatialdata_region", "spatialdata_instance_id"])
    def test_rejects_occupied_generated_linkage_columns(self, key: str) -> None:
        table = _table()
        table.obs[key] = [1, 2]
        with pytest.raises(ValueError, match="occupied"):
            from_legacy_anndata(table)

    @pytest.mark.parametrize("units", ["micrometer", "pixel"])
    def test_empty_row_frame_positions_remain_unlinked(self, units: Literal["micrometer", "pixel"]) -> None:
        table = _table(units=units)[:0].copy()
        description = table.uns[POSITIONS_KEY]["coordinates"]["spatial"]
        del description["frame"]
        description["frame_key"] = "sample_frame"
        table.obs["sample_frame"] = pd.Categorical([], categories=["sample"])
        imported = from_legacy_anndata(table)
        key = "spatial" if units == "micrometer" else "spatial_pixels"
        assert imported.tables["table"].obsm[key].shape == (0, 2)
        assert not imported.points
        assert "spatialdata_attrs" not in imported.tables["table"].uns
        exported = to_legacy_anndata(imported)
        assert exported.obsm[key].shape == (0, 2)

    def test_empty_row_frame_cannot_assign_an_image_to_an_unknown_frame(self) -> None:
        table = _table(units="pixel")[:0].copy()
        description = table.uns[POSITIONS_KEY]["coordinates"]["spatial"]
        del description["frame"]
        description["frame_key"] = "sample_frame"
        table.obs["sample_frame"] = pd.Categorical([], categories=["sample"])
        table.uns["spatial"] = {
            "sample": {
                "images": {"hires": np.zeros((2, 3, 3), dtype=np.uint8)},
                "scalefactors": {"tissue_hires_scalef": 1.0},
            }
        }
        with pytest.raises(ValueError, match="do not establish an image frame"):
            from_legacy_anndata(table)

    def test_native_only_and_positionless_inputs_clear_stale_linkage(self) -> None:
        table = _linked().tables["table"]
        table.obsm["spatial_pixels"] = table.obsm.pop("spatial")
        table.uns[POSITIONS_KEY]["coordinates"]["spatial_pixels"] = table.uns[POSITIONS_KEY]["coordinates"].pop(
            "spatial"
        )
        result = from_legacy_anndata(table)
        assert "spatialdata_attrs" not in result.tables["table"].uns
        assert not result.points
        assert "spatialdata_attrs" in table.uns


class TestPackage:
    def test_exports_and_keyword_only_signature(self) -> None:
        assert set(legacy_anndata.__all__) == {"from_legacy_anndata", "to_legacy_anndata"}
        assert legacy_anndata.from_legacy_anndata is from_legacy_anndata
        assert legacy_anndata.to_legacy_anndata is to_legacy_anndata
        options = inspect.signature(from_legacy_anndata).parameters
        assert tuple(options) == ("adata", "library_id", "library_key", "coordinate_system_units", "rgb")
        assert all(
            param.kind == inspect.Parameter.KEYWORD_ONLY and param.default is None
            for name, param in options.items()
            if name != "adata"
        )
        signature = inspect.signature(to_legacy_anndata)
        assert tuple(signature.parameters) == (
            "sdata",
            "table_name",
            "coordinate_system",
            "position_source",
            "coordinate_system_units",
        )
        assert signature.parameters["position_source"].default == "table"
        assert signature.parameters["coordinate_system_units"].default is None
        assert all(
            value.kind == inspect.Parameter.KEYWORD_ONLY
            for key, value in signature.parameters.items()
            if key != "sdata"
        )


class TestLocationImport:
    def test_requires_units_without_images_and_rejects_mismatches(self) -> None:
        table = _table()
        with pytest.raises(ValueError, match="conflict"):
            from_legacy_anndata(table, coordinate_system_units="pixel")

        del table.uns[POSITIONS_KEY]
        with pytest.raises(ValueError, match="coordinate_system_units"):
            from_legacy_anndata(table)
        with pytest.raises(ValueError, match="coordinate_system_units"):
            from_legacy_anndata(table, coordinate_system_units="grid")  # pyrefly: ignore[bad-argument-type] - Invalid user input.
        del table.obsm["spatial"]
        with pytest.raises(ValueError, match="spatial"):
            from_legacy_anndata(table, coordinate_system_units="pixel")

    @pytest.mark.parametrize("dtype", [np.uint16, np.int16, np.float16, np.uint64, np.int32, np.int64])
    def test_native_precision_and_model_dtypes(self, dtype: type[np.generic]) -> None:
        table = _table(units="pixel")
        xy = np.array([[2**53 + 1 if dtype == np.int64 else 7, 2], [6, 8]], dtype=dtype)
        table.obsm["spatial"] = xy
        result = from_legacy_anndata(table)
        native = numeric_array(result.tables["table"].obsm["spatial_pixels"])
        assert native.dtype == dtype
        np.testing.assert_array_equal(native, xy)
        points = result.points["locations"].compute()
        expected = np.float32 if dtype == np.float16 else np.int32 if dtype == np.int32 else np.int64
        np.testing.assert_array_equal(points[["x", "y"]].to_numpy(), xy.astype(expected), strict=True)

    def test_rejects_unrepresentable_point(self) -> None:
        table = _table(units="pixel")
        table.obsm["spatial"] = np.full((2, 2), 2**63, dtype=np.uint64)
        with pytest.raises(ValueError, match="int64"):
            from_legacy_anndata(table)

    @pytest.mark.parametrize("ids", [[0, 0], [1, -1], [1, 2**63], ["1", "2"]])
    def test_reimport_rejects_invalid_original_ids(self, ids: list[int] | list[str]) -> None:
        table = from_legacy_anndata(_table()).tables["table"]
        table.obs["spatialdata_instance_id"] = ids
        with pytest.raises(ValueError, match=r"instance|ID"):
            from_legacy_anndata(table)

    def test_secondary_pixel_basis_is_ambiguous(self) -> None:
        table = _table(units="pixel")
        table.obsm["other"] = np.ones((2, 2))
        coords = table.uns[POSITIONS_KEY]["coordinates"]
        coords["other"] = dict(coords["spatial"])
        sdata = from_legacy_anndata(table)
        with pytest.raises(ValueError, match="other"):
            to_legacy_anndata(sdata)
        derived = to_legacy_anndata(sdata, position_source="centroids")
        np.testing.assert_array_equal(derived.obsm["spatial"], table.obsm["spatial"])

    def test_requires_agreement_on_population_and_calibration(self) -> None:
        table = _table()
        table.obsm["other"] = numeric_array(table.obsm["spatial"]).copy()
        coords = table.uns[POSITIONS_KEY]["coordinates"]
        coords["other"] = dict(coords["spatial"], calibration={"sample": "different"})
        sdata = SpatialData(tables={"table": table})
        with pytest.raises(ValueError, match="calibration"):
            to_legacy_anndata(sdata)

        table.obs["field"] = pd.Categorical(["sample", "another"])
        coords["other"].pop("frame")
        coords["other"]["frame_key"] = "field"
        coords["other"]["calibration"] = {"sample": "verified acquisition calibration", "another": "declared"}
        with pytest.raises(ValueError, match="population"):
            to_legacy_anndata(sdata)

    def test_rejects_partial_or_unrelated_generated_link(self) -> None:
        table = from_legacy_anndata(_table()).tables["table"]
        table.uns["spatialdata_attrs"]["region"] = "cells"
        table.obs["spatialdata_region"] = pd.Categorical(["cells", "cells"])
        with pytest.raises(ValueError, match="unrelated"):
            from_legacy_anndata(table)
        assert isinstance(table.obs, pd.DataFrame)
        del table.obs["spatialdata_region"]
        del table.obs["spatialdata_instance_id"]
        with pytest.raises(ValueError, match="existing"):
            from_legacy_anndata(table)

    def test_removes_generated_link_on_export_without_active_positions(self) -> None:
        result = from_legacy_anndata(_table())
        table = result.tables["table"]
        del table.obsm["spatial"]
        del table.uns[POSITIONS_KEY]
        exported = to_legacy_anndata(result)
        assert "spatialdata_attrs" not in exported.uns
        assert exported.obs["spatialdata_instance_id"].tolist() == [0, 1]


def _preview() -> AnnData:
    table = _table(units="pixel")
    table.uns["spatial"] = {
        "library": {"images": {"hires": np.ones((4, 6), dtype=np.uint8)}, "scalefactors": {"tissue_hires_scalef": 0.5}}
    }
    return table


class TestEmbeddedImages:
    def test_image_only_and_empty_fixed_frame_survive_without_linkage(self) -> None:
        table = _preview()
        for source in (table[:0].copy(), AnnData(shape=(2, 0), uns={"spatial": table.uns["spatial"]})):
            imported = from_legacy_anndata(source)
            assert list(imported.images) == ["hires_image"]
            assert not imported.points
            exported = to_legacy_anndata(imported)
            assert "spatialdata_attrs" not in exported.uns
            assert set(exported.obsm) == set(source.obsm)
            np.testing.assert_array_equal(exported.uns["spatial"]["library"]["images"]["hires"], np.ones((4, 6)))

    def test_centroids_require_established_pixel_mapping(self) -> None:
        result = from_legacy_anndata(_preview())
        derived = to_legacy_anndata(result, position_source="centroids")
        np.testing.assert_array_equal(derived.obsm["spatial"], [[10, 20], [30, 40]])
        tasks: list[str] = []
        with (
            Callback(pretask=lambda key, _graph, _state: tasks.append(str(key))),
            pytest.raises(ValueError, match="spatial_pixels"),
        ):
            to_legacy_anndata(
                result, position_source="centroids", coordinate_system="another", coordinate_system_units="pixel"
            )
        assert tasks == []

    def test_external_table_requires_complete_locations_link(self) -> None:
        table = _preview()
        table.obsm["spatial_pixels"] = table.obsm.pop("spatial")
        coords = table.uns[POSITIONS_KEY]["coordinates"]
        coords["spatial_pixels"] = coords.pop("spatial")
        with pytest.raises(ValueError, match="linked locations"):
            to_legacy_anndata(SpatialData(tables={"table": table}))

    def test_secondary_basis_requires_explicit_selection_and_only_one_pixel_frame(self) -> None:
        result = from_legacy_anndata(_preview())
        table = result.tables["table"]
        coords = table.uns[POSITIONS_KEY]["coordinates"]
        table.obsm["other"] = np.ones((2, 2))
        coords["other"] = dict(coords["spatial_pixels"], frame="another", units="grid")
        with pytest.raises(ValueError, match="coordinate_system"):
            to_legacy_anndata(result)
        assert "spatial" in to_legacy_anndata(result, coordinate_system="sample").obsm
        coords["other"]["units"] = "pixel"
        with pytest.raises(ValueError, match="spatial_pixels"):
            to_legacy_anndata(result, coordinate_system="sample")

    def test_revalidates_exported_library_and_scales(self) -> None:
        result = from_legacy_anndata(_preview())
        libraries = result.tables["table"].uns["spatial"]
        libraries["another"] = {}
        with pytest.raises(ValueError, match="single associated library"):
            to_legacy_anndata(result)
        del libraries["another"]
        libraries["library"]["scalefactors"]["extra_hires_scalef"] = 0.7
        with pytest.raises(ValueError, match="extra_hires_scalef"):
            to_legacy_anndata(result)
