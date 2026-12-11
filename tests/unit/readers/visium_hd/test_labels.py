"""Exact table-ordered bin labels in the physical slide frame."""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING

import numpy as np
from spatialdata.transformations import Affine, get_transformation

from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers.visium_hd import _labels
from spatialdata_io.readers.visium_hd._labels import make_bin_labels
from spatialdata_io.readers.visium_hd._transforms import SlideFrame

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


class TestMakeBinLabels:
    """Labels and square boundaries share exactly the same physical frame."""

    def test_table_order_background_chunks_and_corners(self) -> None:
        matrix = np.array([[0.0, 1, 3], [1, 0, -5], [0, 0, 1]])
        frame = SlideFrame(np.eye(3), matrix, np.eye(3), 0, 0)
        rows, cols = np.array([2, 0, 1], np.uint32), np.array([2, 1, 0], np.uint32)
        ids = np.array([9, 4, 2], dtype=np.uint32)
        labels = make_bin_labels(
            frame, rows, cols, (3, 3), 16, instance_ids=ids, options=make_raster_options(chunks=(1, 2, 2))
        )
        np.testing.assert_array_equal(labels.data.compute(), [[0, 4, 0], [2, 0, 0], [0, 0, 9]])
        assert labels.dtype == np.uint32
        assert labels.dims == ("y", "x")
        np.testing.assert_array_equal(labels.coords["x"], [0.5, 1.5, 2.5])
        np.testing.assert_array_equal(labels.coords["y"], [0.5, 1.5, 2.5])
        assert labels.data.chunks == ((2, 1), (2, 1))
        transform = get_transformation(labels, "global")
        assert isinstance(transform, Affine)
        actual = transform.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))
        np.testing.assert_array_equal(actual, matrix @ np.diag([16, 16, 1]))
        np.testing.assert_array_equal(actual @ [2.5, 2.5, 1], matrix @ [40, 40, 1])

    def test_empty(self) -> None:
        frame = SlideFrame(np.eye(3), np.eye(3), np.eye(3), 0, 0)
        empty = np.array([], dtype=np.uint32)
        result = make_bin_labels(frame, empty, empty, (2, 3), 2, instance_ids=empty, options=make_raster_options())
        np.testing.assert_array_equal(result.data.compute(), np.zeros((2, 3), dtype=np.uint32))

    def test_crop_scatters_only_intersecting_chunk(self, mocker: MockerFixture) -> None:
        frame = SlideFrame(np.eye(3), np.eye(3), np.eye(3), 0, 0)
        rows = np.array([16, 0, 16, 1000, 15], dtype=np.uint32)
        cols = np.array([32, 0, 33, 999, 32], dtype=np.uint32)
        ids = np.array([7, 3, 5, 6, 9], dtype=np.uint32)
        scatter = mocker.spy(_labels, "_scatter")
        labels = make_bin_labels(
            frame, rows, cols, (1001, 1001), 2, instance_ids=ids, options=make_raster_options(chunks=(1, 16, 32))
        )
        scatter.assert_not_called()
        np.testing.assert_array_equal(
            labels.data[16:18, 32:35].compute(scheduler="synchronous"), [[7, 5, 0], [0, 0, 0]]
        )
        assert scatter.call_count == 1
        shape, [(offsets, instance_ids)] = scatter.call_args.args
        assert shape == (16, 32)
        np.testing.assert_array_equal(offsets, [0, 1])
        np.testing.assert_array_equal(instance_ids, [7, 5])

    def test_scatter_combines_bins_from_separate_input_batches(self, mocker: MockerFixture) -> None:
        mocker.patch.object(_labels, "_BATCH_SIZE", 2)
        frame = SlideFrame(np.eye(3), np.eye(3), np.eye(3), 0, 0)
        rows = np.array([3, 0, 1, 2, 0], dtype=np.uint32)
        cols = np.array([1, 0, 2, 0, 1], dtype=np.uint32)
        ids = np.array([3, 8, 41, 5, 6], dtype=np.uint32)
        labels = make_bin_labels(
            frame, rows, cols, (4, 3), 2, instance_ids=ids, options=make_raster_options(chunks=(1, 2, 2))
        )
        np.testing.assert_array_equal(labels.data.compute(), [[8, 6, 0], [0, 0, 41], [5, 0, 0], [0, 3, 0]])

    def test_sparse_grid_has_no_stored_pixel_array(self) -> None:
        frame = SlideFrame(np.eye(3), np.eye(3), np.eye(3), 0, 0)
        positions = np.array([16, 0, 1000], dtype=np.uint32)
        ids = np.array([2, 1, 3], dtype=np.uint32)
        labels = make_bin_labels(
            frame,
            positions,
            positions,
            (1001, 1001),
            2,
            instance_ids=ids,
            options=make_raster_options(chunks=(1, 16, 32)),
        )
        # A dense uint32 grid here would serialize more than 4 MB of pixels.
        assert len(pickle.dumps(labels.data.__dask_graph__())) < 1_000_000

    def test_complete_row_major_grid_has_no_stored_id_array(self) -> None:
        frame = SlideFrame(np.eye(3), np.eye(3), np.eye(3), 0, 0)
        height, width = 400, 501
        linear = np.arange(height * width, dtype=np.uint32)
        rows, cols = divmod(linear, width)
        labels = make_bin_labels(
            frame,
            rows,
            cols,
            (height, width),
            2,
            instance_ids=linear + 1,
            options=make_raster_options(chunks=(1, 32, 64)),
        )
        assert len(pickle.dumps(labels.data.__dask_graph__())) < 50_000
        np.testing.assert_array_equal(labels.data[-5:, -5:].compute(), (linear + 1).reshape(height, width)[-5:, -5:])

    def test_complete_reordered_grid_uses_table_order(self) -> None:
        frame = SlideFrame(np.eye(3), np.eye(3), np.eye(3), 0, 0)
        linear = np.array([4, 0, 5, 3, 1, 2], dtype=np.uint32)
        rows, cols = divmod(linear, 3)
        labels = make_bin_labels(
            frame,
            rows,
            cols,
            (2, 3),
            2,
            instance_ids=np.arange(1, 7, dtype=np.uint32),
            options=make_raster_options(chunks=(1, 1, 2)),
        )
        np.testing.assert_array_equal(labels.data.compute(), [[2, 5, 6], [4, 1, 3]])

    def test_ordered_partial_grid_preserves_large_ids_and_offsets(self) -> None:
        frame = SlideFrame(np.eye(3), np.eye(3), np.eye(3), 0, 0)
        rows = np.array([0, 1, 2], dtype=np.uint32)
        cols = np.array([0, 65535, 65536], dtype=np.uint32)
        ids = np.array([2**32 - 1, 2**32 - 2, 1], dtype=np.uint32)
        labels = make_bin_labels(
            frame,
            rows,
            cols,
            (3, 65537),
            2,
            instance_ids=ids,
            options=make_raster_options(chunks=(1, 1, 65536)),
        )
        values = labels.data.compute()
        np.testing.assert_array_equal(values[rows, cols], ids)
        assert np.count_nonzero(values) == len(ids)
