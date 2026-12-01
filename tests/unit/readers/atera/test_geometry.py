"""Verify Atera's padded ring encoding and shapes-only half-pixel origin."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import pytest
import zarr
from shapely import Polygon
from spatialdata.transformations import BaseTransformation, get_transformation
from zarr.storage import ZipStore

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths import ArtifactFile
from spatialdata_io.readers.atera._geometry import BoundarySource, read_boundaries
from spatialdata_io.readers.atera._schemas import open_group
from spatialdata_io.readers.atera._version import store_version
from tests.integration.readers.atera import cells_fixture as fx

if TYPE_CHECKING:
    from pathlib import Path

    from geopandas import GeoDataFrame
    from numpy.typing import NDArray
    from zarr.core.common import JSON


def _read(
    path: Path,
    *,
    kind: Literal["cell", "nucleus"] = "cell",
    policy: Literal["keep", "drop", "raise"] = "keep",
    require_complete: bool = False,
) -> GeoDataFrame:
    artifact = ArtifactFile(path)
    with open_group(artifact) as group:
        version = store_version(group, artifact)
        source = BoundarySource.from_group(group, artifact=artifact, version=version, pixel_sizes=(0.25, 0.25))
        ids = pd.Index(fx.CELL_IDS, dtype=np.int64, name="cell_id")
        return read_boundaries(group, source, kind=kind, cell_ids=ids, policy=policy, require_complete=require_complete)


class TestReadBoundaries:
    @pytest.mark.parametrize("invalid_cell", [False, True])
    def test_native_fixture_pins_closed_rings_and_mask_landmarks(self, tmp_path: Path, *, invalid_cell: bool) -> None:
        path = tmp_path / "cells.zarr.zip"
        fx.write_cells(path, invalid_cell=invalid_cell)
        with ZipStore(path, mode="r") as store:
            open_array = partial(zarr.open_array, store, mode="r")
            np.testing.assert_array_equal(open_array(path="polygon_sets/1/num_vertices")[:], [5, 5, 5])
            np.testing.assert_array_equal(open_array(path="polygon_sets/0/num_vertices")[:], [5, 5, 0, 5])
            np.testing.assert_array_equal(open_array(path="polygon_sets/0/cell_index")[:], [0, 0, 1, 1])
            np.testing.assert_array_equal(open_array(path="polygon_sets/1/method")[:], [0, 1, 0])
            np.testing.assert_array_equal(open_array(path="polygon_sets/0/method")[:], [2, 2, 2, 2])

            vertices = np.asarray(open_array(path="polygon_sets/1/vertices")[:]).reshape(3, 6, 2)
            assert vertices.dtype == np.float32
            np.testing.assert_array_equal(vertices[:, 0], vertices[:, 4])
            np.testing.assert_array_equal(vertices[:, 0], vertices[:, 5])
            assert Polygon(vertices[2, :5]).is_valid is not invalid_cell
            cell_mask = open_array(path="masks/1")
            nucleus_mask = open_array(path="masks/0")
            # The first rings start on an edge. A +half-pixel shift on shapes
            # places both sampled vertices inside the corresponding label.
            np.testing.assert_array_equal(vertices[0, 0], [0.1875, 0.4375])
            np.testing.assert_array_equal(open_array(path="polygon_sets/0/vertices")[0, :2], [0.1875, 0.1875])
            assert np.asarray(cell_mask[1, 0]) == np.asarray(nucleus_mask[0, 0]) == 0
            assert np.asarray(cell_mask[2, 1]) == np.asarray(nucleus_mask[1, 1]) == 1

    @pytest.mark.parametrize(
        ("kind", "first_vertex", "first_pixel"),
        [("cell", (0.1875, 0.4375), (1, 2)), ("nucleus", (0.1875, 0.1875), (1, 1))],
    )
    def test_retains_vertices_and_registers_shapes_by_half_pixel(
        self,
        tmp_path: Path,
        kind: Literal["cell", "nucleus"],
        first_vertex: tuple[float, float],
        first_pixel: tuple[int, int],
    ) -> None:
        path = tmp_path / "cells.zarr.zip"
        fx.write_cells(path)
        shapes = _read(path, kind=kind, policy="raise")
        first = shapes.geometry.iloc[0]
        assert isinstance(first, Polygon)
        assert first.exterior.coords[0] == first_vertex
        assert len(first.exterior.coords) == 5
        transform = get_transformation(shapes, to_coordinate_system="global")
        assert isinstance(transform, BaseTransformation)
        matrix = transform.to_affine_matrix(("x", "y"), ("x", "y"))
        np.testing.assert_array_equal(matrix, [[1.0, 0, 0.125], [0, 1, 0.125], [0, 0, 1]])
        shifted = matrix @ np.array([*first_vertex, 1])
        assert tuple(np.floor(shifted[:2] * 4).astype(np.int32)) == first_pixel

    def test_retains_cell_index_and_nucleus_ordinals(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.zarr.zip"
        fx.write_cells(path)
        cells = _read(path)
        assert tuple(cells.index) == fx.CELL_IDS
        assert cells.index.name == "cell_id"
        assert cells["label_id"].tolist() == [1, 2, 3]
        assert cells["label_id"].dtype == np.uint32
        method = cells["segmentation_method"].array
        assert isinstance(method, pd.Categorical)
        assert method.ordered
        assert tuple(method.categories) == fx.METHODS
        assert method.tolist() == ["Boundary stain", "Interior stain", "Boundary stain"]
        nuclei = _read(path, kind="nucleus", policy="drop")
        assert nuclei.index.tolist() == [1, 2, 4]
        assert nuclei.index.dtype == np.uint32
        assert nuclei.index.name == "label_id"
        assert nuclei["cell_id"].dtype == np.int64
        assert nuclei["cell_id"].tolist() == [fx.CELL_IDS[0], fx.CELL_IDS[0], fx.CELL_IDS[1]]
        assert nuclei["segmentation_method"].tolist() == ["DAPI"] * 3

    def test_polygon_roles_follow_native_names(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.zarr.zip"
        fx.write_cells(path, attrs={"polygon_set_names": ["cell", "nucleus"]})
        actual = _read(path, kind="nucleus")
        assert actual.index.tolist() == [1, 2, 3]
        assert tuple(actual["cell_id"]) == fx.CELL_IDS
        assert actual["segmentation_method"].tolist() == ["Boundary stain", "Interior stain", "Boundary stain"]

    def test_linkable_invalid_outline_can_be_preserved_or_dropped(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.zarr.zip"
        fx.write_cells(path, invalid_cell=True)
        result = _read(path, require_complete=True)
        assert tuple(result.index) == fx.CELL_IDS
        assert result.geometry.is_valid.tolist() == [True, True, False]

        result = _read(path, policy="drop", require_complete=True)
        assert tuple(result.index) == fx.CELL_IDS[:2]
        assert result["label_id"].tolist() == [1, 2]
        with pytest.raises(ReaderFormatError, match=r"invalid geometries.*8589934600"):
            _read(path, policy="raise")

    def test_absence_does_not_renumber_labels_or_count_as_invalid_geometry(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.zarr.zip"
        fx.write_cells(path, overrides={"polygon_sets/1/num_vertices": np.array([5, 0, 5], dtype=np.int32)})
        result = _read(path, policy="raise")
        assert tuple(result.index) == (fx.CELL_IDS[0], fx.CELL_IDS[2])
        assert result["label_id"].tolist() == [1, 3]
        with pytest.raises(ReaderFormatError, match="a source cell outline for every cell"):
            _read(path, policy="drop", require_complete=True)

    def test_no_outlines_reports_the_empty_shape_product(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.zarr.zip"
        fx.write_cells(path, overrides={"polygon_sets/1/num_vertices": np.zeros(3, dtype=np.int32)})
        with pytest.raises(ReaderFormatError, match=r"cell boundaries.*no polygons"):
            _read(path)

    @pytest.mark.parametrize(
        ("key", "value", "message"),
        [
            ("polygon_set_names", "cell", "polygon_set_names.*unique"),
            ("polygon_set_names", ["nucleus", 0], "polygon_set_names.*unique"),
            ("polygon_set_names", ["nucleus"], "expected a 'cell' polygon set"),
            ("segmentation_methods", [], "segmentation_methods.*unique"),
            ("segmentation_methods", ["DAPI", "DAPI"], "segmentation_methods.*unique"),
        ],
    )
    def test_boundary_vocabularies(self, tmp_path: Path, key: str, value: JSON, message: str) -> None:
        path = tmp_path / "cells.zarr.zip"
        fx.write_cells(path, attrs={key: value})
        with pytest.raises(ReaderFormatError, match=message):
            _read(path)

    @pytest.mark.parametrize(
        ("key", "values", "message"),
        [
            ("vertices", np.zeros((3, 11), dtype=np.float32), "padded XY pairs"),
            ("vertices", np.zeros((3, 12), dtype=np.float64), "padded XY pairs"),
            ("vertices", np.zeros((3, 0), dtype=np.float32), "padded XY pairs"),
            ("vertices", np.zeros(3, dtype=np.float32), "padded XY pairs"),
            ("num_vertices", np.zeros(2, dtype=np.int32), "num_vertices.*shape"),
            ("num_vertices", np.zeros(3, dtype=np.uint32), "num_vertices.*dtype"),
            ("num_vertices", np.array([2, 5, 5], dtype=np.int32), "unrepresentable ring"),
            ("num_vertices", np.array([7, 5, 5], dtype=np.int32), "unrepresentable ring"),
            ("cell_index", np.array([0, 3, 2], dtype=np.uint32), "out-of-range owner"),
            ("cell_index", np.array([0, 0, 2], dtype=np.uint32), "duplicate cell owners"),
            ("method", np.array([0, 3, 0], dtype=np.uint32), "out-of-range code"),
        ],
    )
    def test_malformed_polygon_arrays_fail_even_when_dropping(
        self, tmp_path: Path, key: str, values: NDArray[np.generic], message: str
    ) -> None:
        path = tmp_path / "cells.zarr.zip"
        fx.write_cells(path, overrides={f"polygon_sets/1/{key}": values})
        with pytest.raises(ReaderFormatError, match=message):
            _read(path, policy="drop")

    def test_ignores_padding_but_validates_active_vertices_and_closure(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.zarr.zip"
        fx.write_cells(path)
        with ZipStore(path, mode="r") as store:
            vertices = np.asarray(zarr.open_array(store, path="polygon_sets/1/vertices", mode="r")[:], dtype=np.float32)
        vertices[0, 10:12] = [np.nan, np.inf]
        fx.write_cells(path, overrides={"polygon_sets/1/vertices": vertices})
        assert _read(path).geometry.is_valid.all()
        vertices[0, 2] = np.inf
        fx.write_cells(path, overrides={"polygon_sets/1/vertices": vertices})
        with pytest.raises(ReaderFormatError, match="nonfinite vertex"):
            _read(path)
        vertices[0, 2] = 0.8125
        vertices[0, 8] = 0.25
        fx.write_cells(path, overrides={"polygon_sets/1/vertices": vertices})
        with pytest.raises(ReaderFormatError, match="unclosed ring"):
            _read(path)
