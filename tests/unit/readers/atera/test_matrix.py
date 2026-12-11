from __future__ import annotations

import json
from typing import TYPE_CHECKING
from zipfile import ZipFile

import numpy as np
import pytest
from scipy.sparse import csr_array

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import require_file
from spatialdata_io.readers.atera import _matrix
from spatialdata_io.readers.atera._matrix import read_expression, read_matrix_source
from spatialdata_io.readers.atera._schemas import open_group
from tests.integration.readers.atera.matrix_fixture import COUNTS, rewrite_member, write_matrices

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray

_CONTEXT = ReaderErrorContext("atera", "matrix fixture")
_SHAPE = (3, 4)


class TestReadMatrixSource:
    @pytest.mark.parametrize(
        ("member", "attrs", "shape", "message"),
        [
            (".zattrs", {"matrix_properties": True}, _SHAPE, "matrix_properties"),
            (
                ".zattrs",
                {"matrix_properties": {"major_axis": "cell", "num_cells": True, "num_features": 4}},
                (1, 4),
                "matrix_properties",
            ),
            ("X/.zattrs", {"shape": [3.0, 4]}, _SHAPE, "X encoding"),
            ("X/.zattrs", {"shape": 3}, _SHAPE, "X encoding"),
            ("X/.zattrs", {"encoding-type": "csc_matrix"}, _SHAPE, "X encoding"),
        ],
    )
    def test_requires_integer_shape_metadata(
        self, tmp_path: Path, member: str, attrs: dict[str, object], shape: tuple[int, int], message: str
    ) -> None:
        csr, _ = write_matrices(tmp_path, include_csc=False, include_optional_annotations=False)
        with ZipFile(csr) as archive:
            source_attrs = json.loads(archive.read(member))
        rewrite_member(csr, member, json.dumps(source_attrs | attrs))
        artifact = require_file(csr, context=_CONTEXT)
        with open_group(artifact) as root, pytest.raises(ReaderFormatError, match=message):
            read_matrix_source(root, artifact, shape, axis="cell")

    @pytest.mark.parametrize(
        ("name", "values", "message"),
        [
            ("indptr", np.asarray([0, 5, 4, 8], np.int64), "indptr"),
            ("indptr", np.asarray([0, 3, 5, 9], np.int64), "indptr"),
            ("indptr", np.asarray([0, 0, 3, 8], np.int64), "duplicate coordinates"),
            ("indptr", np.asarray([0, 3, 8], np.int64), "4 indptr entries"),
            ("data", np.asarray([11, 3, 1, 5, 13, 17, 19, 7], np.float32), "integer"),
            ("data", np.asarray([11, 3, 1, 5, 13, 17, 19], np.int32), "equal data and index lengths"),
        ],
    )
    def test_rejects_bad_buffer_metadata(
        self, tmp_path: Path, name: str, values: NDArray[np.generic], message: str
    ) -> None:
        csr, _ = write_matrices(
            tmp_path, include_csc=False, csr_overrides={name: values}, include_optional_annotations=False
        )
        artifact = require_file(csr, context=_CONTEXT)
        with open_group(artifact) as root, pytest.raises(ReaderFormatError, match=message):
            read_matrix_source(root, artifact, _SHAPE, axis="cell")


class TestReadExpression:
    @pytest.mark.parametrize("columns", [(0, 1, 2, 3), (0, 2)])
    @pytest.mark.parametrize(
        ("name", "values", "message"),
        [
            ("indices", np.asarray([0, 1, 4, 1, 2, 0, 2, 3], np.int64), "indices"),
            ("data", np.asarray([11, -3, 1, 5, 13, 17, 19, 7], np.int32), "nonnegative"),
        ],
    )
    def test_rejects_invalid_values_before_projection(
        self, tmp_path: Path, name: str, values: NDArray[np.generic], message: str, columns: tuple[int, ...]
    ) -> None:
        csr, _ = write_matrices(
            tmp_path, include_csc=False, csr_overrides={name: values}, include_optional_annotations=False
        )
        artifact = require_file(csr, context=_CONTEXT)
        with open_group(artifact) as root:
            source = read_matrix_source(root, artifact, _SHAPE, axis="cell")
            with pytest.raises(ReaderFormatError, match=message):
                read_expression(source, np.asarray(columns, dtype=np.intp))

    @pytest.mark.parametrize("columns", [(0, 1, 2, 3), (0, 2)])
    def test_rejects_equal_sum_unselected_duplicate(self, tmp_path: Path, columns: tuple[int, ...]) -> None:
        # Two contributions of 1 and 2 at row 0 / column 1 sum to its original 3.
        csr, _ = write_matrices(
            tmp_path,
            include_csc=False,
            include_optional_annotations=False,
            csr_overrides={
                "indptr": np.asarray([0, 4, 6, 9], np.int64),
                "indices": np.asarray([0, 1, 1, 3, 1, 2, 0, 2, 3], np.int64),
                "data": np.asarray([11, 1, 2, 1, 5, 13, 17, 19, 7], np.int32),
            },
        )
        artifact = require_file(csr, context=_CONTEXT)
        with open_group(artifact) as root:
            source = read_matrix_source(root, artifact, _SHAPE, axis="cell")
            with pytest.raises(ReaderFormatError, match="duplicate X coordinates"):
                read_expression(source, np.asarray(columns, dtype=np.intp))

    @pytest.mark.parametrize("columns", [(0, 1, 2, 3), (0, 2)])
    def test_sorts_each_slice_and_preserves_wide_nonnegative_counts(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, columns: tuple[int, ...]
    ) -> None:
        max_count = np.iinfo(np.uint32).max
        csr, _ = write_matrices(
            tmp_path,
            include_csc=False,
            include_optional_annotations=False,
            csr_overrides={
                "indices": np.asarray([3, 1, 0, 2, 1, 3, 2, 0], np.int64),
                "data": np.asarray([1, 3, max_count, 13, 5, 7, 19, 17], np.uint32),
            },
        )
        monkeypatch.setattr(_matrix, "_NNZ_BATCH", 3)
        monkeypatch.setattr(_matrix, "_ROW_BATCH", 2)
        artifact = require_file(csr, context=_CONTEXT)
        with open_group(artifact) as root:
            source = read_matrix_source(root, artifact, _SHAPE, axis="cell")
            counts = read_expression(source, np.asarray(columns, dtype=np.intp))
        expected = np.asarray(COUNTS, np.uint32)
        expected[0, 0] = max_count
        assert isinstance(counts, csr_array)
        assert counts.has_canonical_format
        assert counts.dtype == np.dtype(np.uint32)
        np.testing.assert_array_equal(counts.toarray(), expected[:, columns])
