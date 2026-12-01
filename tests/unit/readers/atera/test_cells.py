"""Verify Atera mask ordinals, native chunks and spatial registration."""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest
import zarr
from dask.callbacks import Callback
from spatialdata.transformations import BaseTransformation, get_transformation
from xarray import DataArray, DataTree
from zarr.storage import ZipStore

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.image import make_raster_options
from spatialdata_io.readers._utils.paths import ArtifactFile
from spatialdata_io.readers.atera._cells import Cells, read_cells
from tests.integration.readers.atera import cells_fixture as fx

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray
    from pytest_mock import MockerFixture
    from zarr.core.common import JSON


def _read(  # noqa: PLR0913 - Independent fixture selections.
    path: Path,
    *,
    labels: tuple[bool, bool] = (False, False),
    boundaries: tuple[bool, bool] = (False, False),
    table_target: Literal["cell_labels", "cell_boundaries"] | None = None,
    pixel_size: float = fx.PIXEL_SIZE,
    scale_factors: tuple[int, ...] = (),
) -> Cells:
    return read_cells(
        ArtifactFile(path),
        pixel_size=pixel_size,
        cell_labels=labels[0],
        nucleus_labels=labels[1],
        cell_boundaries=boundaries[0],
        nucleus_boundaries=boundaries[1],
        table_target=table_target,
        invalid_geometries="keep",
        raster=make_raster_options(scale_factors),
    )


class TestReadCells:
    def test_native_fixture_has_independent_cell_and_nucleus_ids(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.zarr.zip"
        fx.write_cells(path)
        with ZipStore(path, mode="r") as store:
            pairs = zarr.open_array(store, path="cell_id", mode="r")
            assert pairs.dtype == np.uint32
            assert pairs.shape == (3, 2)
            assert tuple(2**32 * int(suffix) + int(prefix) for prefix, suffix in np.asarray(pairs[:])) == fx.CELL_IDS

            cell = zarr.open_array(store, path="masks/1", mode="r")
            nucleus = zarr.open_array(store, path="masks/0", mode="r")
            assert cell.dtype == nucleus.dtype == np.uint32
            assert cell.shape == nucleus.shape == (8, 10)
            assert cell.chunks == nucleus.chunks == (3, 4)
            assert np.unique(cell[:]).tolist() == [0, 1, 2, 3]
            assert np.unique(nucleus[:]).tolist() == [0, 1, 2, 4]
            transform = np.asarray(zarr.open_array(store, path="masks/homogeneous_transform", mode="r")[:])
            # Physical landmark (x,y) = (1.5, 1.25) falls on cell 2 and its nucleus 4.
            np.testing.assert_array_equal(transform @ np.array([1.5, 1.25, 0, 1]), [6, 5, 0, 1])
            assert np.asarray(cell[5, 6]) == 2
            assert np.asarray(nucleus[5, 6]) == 4
            assert np.asarray(cell[6, 5]) == 2
            assert np.asarray(nucleus[6, 5]) == 0

    def test_mask_chunks_are_lazy_and_serializable(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = tmp_path / "cells.zarr.zip"
        fx.write_cells(path, overrides={"cell_id": None, "polygon_sets/0/vertices": None})
        close = mocker.spy(ZipStore, "close")
        tasks: list[object] = []
        with Callback(pretask=lambda *args: tasks.append(args)):
            result = _read(path, labels=(True, True))
        assert tasks == []
        assert close.call_count == 1
        assert result.cell_ids is None
        assert not result.shapes
        assert list(result.labels) == ["cell_labels", "nucleus_labels"]
        for label in result.labels.values():
            assert isinstance(label, DataArray)
            assert label.dims == ("y", "x")
            assert label.shape == fx.MASK_SHAPE
            assert label.dtype == np.uint32
            assert label.data.chunks == ((3, 3, 2), (4, 4, 2))
            transform = get_transformation(label, to_coordinate_system="global")
            assert isinstance(transform, BaseTransformation)
            np.testing.assert_array_equal(transform.to_affine_matrix(("x", "y"), ("x", "y")), np.diag([0.25, 0.25, 1]))
        label = result.labels["cell_labels"]
        assert isinstance(label, DataArray)
        data = pickle.loads(pickle.dumps(label.data))  # noqa: S301 - Own process-built graph.
        np.testing.assert_array_equal(data[4:6, 5:7].compute(), [[2, 2], [2, 2]])
        assert close.call_count == 2

    def test_generated_label_level_preserves_uint32_values_and_native_chunks(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.zarr.zip"
        coarse_values = np.arange(20, dtype=np.uint32).reshape(4, 5) + np.uint32(2**32 - 20)
        labels = np.repeat(np.repeat(coarse_values, 2, axis=0), 2, axis=1)
        fx.write_cells(path, overrides={"masks/1": labels})
        tasks: list[object] = []
        with Callback(pretask=lambda *args: tasks.append(args)):
            element = _read(path, labels=(True, False), scale_factors=(2,)).labels["cell_labels"]
        assert not tasks
        assert isinstance(element, DataTree)
        base = element["scale0"]["image"]
        coarse = element["scale1"]["image"]
        assert base.data.chunks == ((3, 3, 2), (4, 4, 2))
        np.testing.assert_array_equal(base.data.compute(), labels)
        assert coarse.dtype == np.uint32
        np.testing.assert_array_equal(coarse.data.compute(), coarse_values)

    def test_independent_cell_index_requires_no_mask_metadata(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.zarr.zip"
        fx.write_cells(path, overrides={"masks/homogeneous_transform": None})
        result = _read(path, table_target="cell_labels")
        assert result.cell_ids is not None
        assert result.cell_ids.dtype == np.int64
        assert tuple(result.cell_ids) == fx.CELL_IDS
        assert not result.labels
        assert not result.shapes

    @pytest.mark.parametrize(
        ("selection", "expected"),
        [
            ((True, True), {"cell_boundaries", "nucleus_boundaries"}),
            ((True, False), {"cell_boundaries"}),
            ((False, True), {"nucleus_boundaries"}),
        ],
    )
    def test_shapes_only_uses_transform_and_cell_ids_without_mask_pixels(
        self, tmp_path: Path, selection: tuple[bool, bool], expected: set[str]
    ) -> None:
        path = tmp_path / "cells.zarr.zip"
        fx.write_cells(path, overrides={"masks/0": None, "masks/1": None})
        result = _read(path, boundaries=selection)
        assert result.cell_ids is not None
        assert tuple(result.cell_ids) == fx.CELL_IDS
        assert not result.labels
        assert set(result.shapes) == expected

    def test_only_a_boundary_linked_table_requires_every_source_outline(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.zarr.zip"
        fx.write_cells(path, overrides={"polygon_sets/1/num_vertices": np.array([5, 0, 5], dtype=np.int32)})
        result = _read(path, boundaries=(True, False), table_target="cell_labels")
        assert result.shapes["cell_boundaries"].index.tolist() == [fx.CELL_IDS[0], fx.CELL_IDS[2]]
        with pytest.raises(ReaderFormatError, match="a source cell outline for every cell"):
            _read(path, boundaries=(True, False), table_target="cell_boundaries")

    def test_mask_spacing_uses_inverse_of_rounded_float32_source_gain(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.zarr.zip"
        native = np.diag(np.array([4.71875, 4.71875, 1.0, 1.0], dtype=np.float32))
        fx.write_cells(path, overrides={"masks/0": None, "masks/homogeneous_transform": native})
        result = _read(path, labels=(True, False), pixel_size=0.21192053)
        transform = get_transformation(result.labels["cell_labels"], to_coordinate_system="global")
        assert isinstance(transform, BaseTransformation)
        np.testing.assert_array_equal(
            transform.to_affine_matrix(("x", "y"), ("x", "y")), np.diag([1 / 4.71875, 1 / 4.71875, 1])
        )

    @pytest.mark.parametrize(
        ("key", "value", "message"),
        [
            ("name", "RnaDataset", "CellSegmentationDataset"),
            ("major_version", -1, "version"),
            ("major_version", "6", "version"),
            ("minor_version", 3.0, "version"),
            ("number_cells", True, "integer number_cells"),
            ("number_cells", 2**32, "integer number_cells"),
            ("spatial_units", "pixels", "spatial_units='microns'"),
        ],
    )
    def test_cells_attrs(self, tmp_path: Path, key: str, value: JSON, message: str) -> None:
        path = tmp_path / "cells.zarr.zip"
        fx.write_cells(path, attrs={key: value})
        with pytest.raises(ReaderFormatError, match=message):
            _read(path, labels=(True, False))

    def test_reads_other_versions_with_compatible_selected_fields(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.zarr.zip"
        version = {"major_version": 12, "minor_version": 11}
        fx.write_cells(path, attrs={**version, "future_metadata": {"ignored": True}})
        result = _read(path, labels=(True, True), boundaries=(True, True))
        assert set(result.labels) == {"cell_labels", "nucleus_labels"}
        assert set(result.shapes) == {"cell_boundaries", "nucleus_boundaries"}
        fx.write_cells(
            path,
            attrs=version,
            overrides={"polygon_sets/0/cell_index": np.array([3, 0, 1, 1], dtype=np.uint32)},
        )
        with pytest.raises(ReaderFormatError, match=r"12\.11.*out-of-range owner"):
            _read(path, boundaries=(False, True))

    @pytest.mark.parametrize(
        ("pairs", "message"),
        [
            (np.zeros((2, 2), dtype=np.uint32), "uint32 cell_id array"),
            (np.zeros((3, 2), dtype=np.int32), "uint32 cell_id array"),
            (np.array([[1, 1], [1, 1], [2, 2]], dtype=np.uint32), "duplicate or unassigned"),
            (
                np.array([[1, 1], [2, 2], [2**32 - 1, 2**32 - 1]], dtype=np.uint32),
                "duplicate or unassigned",
            ),
        ],
    )
    def test_invalid_cell_id_payload(self, tmp_path: Path, pairs: NDArray[np.generic], message: str) -> None:
        path = tmp_path / "cells.zarr.zip"
        fx.write_cells(path, overrides={"cell_id": pairs})
        with pytest.raises(ReaderFormatError, match=message):
            _read(path, table_target="cell_labels")

    def test_preserves_signed_bit_and_valid_maximum_low_word(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.zarr.zip"
        pairs = np.array([[2**32 - 1, 1], [1, 2**31], [8, 2]], dtype=np.uint32)
        fx.write_cells(path, overrides={"cell_id": pairs})
        ids = _read(path, table_target="cell_labels").cell_ids
        assert ids is not None
        assert tuple(ids) == (8_589_934_591, -9_223_372_036_854_775_807, 8_589_934_600)

    @pytest.mark.parametrize(
        ("matrix", "message"),
        [
            (np.eye(3, dtype=np.float32), "4 x 4 float32"),
            (np.eye(4, dtype=np.float64), "4 x 4 float32"),
            (np.diag(np.array([4, np.inf, 1, 1], dtype=np.float32)), "physical-to-mask diagonal"),
            (np.diag(np.array([4, 3, 1, 1], dtype=np.float32)), "physical-to-mask diagonal"),
            (
                np.array([[4, 0.5, 0, 0], [0, 4, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32),
                "physical-to-mask diagonal",
            ),
        ],
    )
    def test_rejects_malformed_mask_calibration(
        self, tmp_path: Path, matrix: NDArray[np.generic], message: str, mocker: MockerFixture
    ) -> None:
        path = tmp_path / "cells.zarr.zip"
        fx.write_cells(path, overrides={"masks/homogeneous_transform": matrix})
        close = mocker.spy(ZipStore, "close")
        with pytest.raises(ReaderFormatError, match=message):
            _read(path, labels=(True, False))
        assert close.call_count == 1

    @pytest.mark.parametrize(
        ("mask", "message"),
        [
            (np.zeros((1, 8, 10), dtype=np.uint32), "nonempty YX uint32"),
            (np.zeros((0, 10), dtype=np.uint32), "nonempty YX uint32"),
            (np.zeros((8, 10), dtype=np.int32), "nonempty YX uint32"),
            (np.zeros((7, 10), dtype=np.uint32), "same YX grid"),
        ],
    )
    def test_validates_selected_mask_metadata(self, tmp_path: Path, mask: NDArray[np.generic], message: str) -> None:
        path = tmp_path / "cells.zarr.zip"
        fx.write_cells(path, overrides={"masks/0": mask})
        with pytest.raises(ReaderFormatError, match=message):
            _read(path, labels=(True, True))
        assert set(_read(path, labels=(True, False)).labels) == {"cell_labels"}
