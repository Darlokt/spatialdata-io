"""Sparse expression, position annotations and the independent centroid target."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_array_equal
from scipy.sparse import csr_array
from spatialdata.models import TableModel
from spatialdata.transformations import Identity, get_transformation

from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.experimental.pyxa import _tables as tables
from spatialdata_io.experimental.pyxa._schemas import bind_counts, bind_metadata, bind_studio
from spatialdata_io.experimental.pyxa._tables import _read_cell_metadata, read_cells
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture

_METADATA_HEADER = "cell_id,FOV,ROI,X_pixels,Y_pixels,Z_pixels,X_um,Y_um,Z_um,Volume_um3,ignored\n"
_METADATA_CELLS = [
    "10,001,007,16,6,9,8,3,9,32,1\n",
    "007,002,007,4,8,-2,2,4,-2,21,2\n",
    "2,003,007,8,2,0,4,1,0,13,3\n",
]
_COUNT_CELLS = "GeneB,cell_id,Blank1,GeneA\n2,007,0,1\n0,2,0,0\n0,10,1,0\n"


@pytest.fixture
def paths(tmp_path: Path) -> tuple[ArtifactFile, ArtifactFile]:
    counts = ArtifactFile(tmp_path / "counts.csv")
    metadata = ArtifactFile(tmp_path / "metadata.csv")
    counts.write_text(_COUNT_CELLS, encoding="utf-8")
    metadata.write_text(_METADATA_HEADER + "".join(_METADATA_CELLS), encoding="utf-8")
    return counts, metadata


class TestReadCellMetadata:
    def test_keeps_the_owned_annotations_arrow_backed(self, paths: tuple[ArtifactFile, ArtifactFile]) -> None:
        metadata = _read_cell_metadata(bind_metadata(paths[1]))
        assert metadata.index.tolist() == ["10", "007", "2"]
        assert str(metadata.index.dtype) == "string[pyarrow]"
        assert metadata["FOV"].tolist() == ["001", "002", "003"]
        assert metadata["Z_pixels"].tolist() == [9, -2, 0]
        assert "ignored" not in metadata
        assert all(isinstance(dtype, pd.ArrowDtype) for dtype in metadata.dtypes)

    @pytest.mark.parametrize(
        ("record", "message"),
        [
            ("", "no cell metadata rows"),
            ("10,001,007,16,6,9,8,3,inf,32,1\n", "finite numbers.*Z_um"),
            ("10,001,007,16,6,9,8,3,9,-1,1\n", "negative Volume_um3"),
            ("10,,007,16,6,9,8,3,9,32,1\n", "nonempty text.*FOV"),
            ("10,001,007,16,6,9,8,3,9,,1\n", "malformed CSV"),
        ],
    )
    def test_rejects_invalid_cell_annotations(self, tmp_path: Path, record: str, message: str) -> None:
        metadata = ArtifactFile(tmp_path / "metadata.csv")
        metadata.write_text(_METADATA_HEADER + record, encoding="utf-8")
        with pytest.raises(ReaderFormatError, match=message):
            _read_cell_metadata(bind_metadata(metadata))


class TestReadCells:
    def test_linkage_keeps_count_order_and_source_centroids(self, paths: tuple[ArtifactFile, ArtifactFile]) -> None:
        counts, metadata = paths
        cells = read_cells(bind_counts(counts), bind_metadata(metadata))
        table = cells.table
        expression = table.X
        assert isinstance(expression, csr_array)
        assert expression.has_canonical_format
        assert expression.dtype == np.dtype(np.float32)
        assert_array_equal(expression.indptr, [0, 2, 2, 3])
        assert_array_equal(expression.indices, [0, 2, 1])
        assert_array_equal(expression.data, [2, 1, 1])
        assert table.obs_names.tolist() == ["007", "2", "10"]
        assert table.var_names.tolist() == list(cells.features) == ["GeneB", "Blank1", "GeneA"]
        assert table.obs["cell_id"].tolist() == table.obs_names.tolist()
        assert table.obs["region"].tolist() == ["cell_centroids"] * 3
        assert table.obs["Z_um"].tolist() == [-2, 0, 9]
        assert table.obs["X_pixels"].tolist() == [4, 8, 16]
        assert table.obs["FOV"].tolist() == ["002", "003", "001"]
        assert "region" not in cells.metadata
        assert "Z_um" in cells.metadata
        assert_array_equal(table.obsm["spatial"], [[2, 4], [4, 1], [8, 3]])
        assert table.uns[POSITIONS_KEY]["coordinates"]["spatial"]["axes"] == ["x", "y"]
        assert table.uns[TableModel.ATTRS_KEY]["region"] == "cell_centroids"
        assert table.uns[TableModel.ATTRS_KEY]["instance_key"] == "cell_id"
        assert get_transformation(cells.centroids, to_coordinate_system="global") == Identity()
        points = cells.centroids.compute()
        assert points.index.tolist() == ["10", "007", "2"]
        assert points.columns.tolist() == ["x", "y", "z"]
        assert_array_equal(points, [[8, 3, 9], [2, 4, -2], [4, 1, 0]])
        assert all(dtype == np.dtype(np.float64) for dtype in points.dtypes)

    def test_label_ids_rank_literal_cell_ids_independently_of_count_order(
        self, paths: tuple[ArtifactFile, ArtifactFile]
    ) -> None:
        counts, metadata = paths
        cells = read_cells(bind_counts(counts), bind_metadata(metadata), with_label_ids=True)
        assert cells.instance_ids.tolist() == ["007", "10", "2"]
        assert cells.table.obs["label_id"].dtype == np.uint32
        assert_array_equal(cells.table.obs["label_id"], [1, 3, 2])

    def test_label_capacity(self, paths: tuple[ArtifactFile, ArtifactFile], mocker: MockerFixture) -> None:
        counts, metadata = paths
        mocker.patch.object(tables, "_MAX_LABEL_ID", 2)
        with pytest.raises(ReaderFormatError, match="positive uint32 labels"):
            read_cells(bind_counts(counts), bind_metadata(metadata), with_label_ids=True)

    @pytest.mark.parametrize(("large", "dtype"), [(2**24, np.float32), (2**24 + 1, np.float64), (2**53, np.float64)])
    def test_exact_precision_with_late_wide_values(
        self,
        paths: tuple[ArtifactFile, ArtifactFile],
        mocker: MockerFixture,
        large: int,
        dtype: type[np.float32 | np.float64],
    ) -> None:
        counts, metadata = paths
        zero_count_cells = "".join(f"0,cell_{i},0,0\n" for i in range(10))
        counts.write_text(
            f"GeneB,cell_id,Blank1,GeneA\n2,007,0,1\n0,2,0,0\n{zero_count_cells}0,10,{large},0\n", encoding="utf-8"
        )
        with metadata.open("a", encoding="utf-8") as handle:
            handle.writelines(f"cell_{i},001,007,16,6,9,8,3,9,32,1\n" for i in range(10))
        mocker.patch.object(tables, "_COUNT_BATCH_BYTES", 32)
        parsed = mocker.spy(tables, "count_batch_to_csr")
        expression = read_cells(bind_counts(counts), bind_metadata(metadata)).table.X
        assert isinstance(expression, csr_array)
        assert expression.dtype == np.dtype(dtype)
        assert_array_equal(expression.data, [2, 1, large])
        assert parsed.call_count >= 2

    @pytest.mark.parametrize(
        ("value", "message"), [(str(2**53 + 1), r"above 2\*\*53"), ("-1", "uint64"), ("2.0", "uint64"), ("", "uint64")]
    )
    def test_rejects_nonrepresentable_counts(
        self, paths: tuple[ArtifactFile, ArtifactFile], value: str, message: str
    ) -> None:
        counts, metadata = paths
        counts.write_text(f"cell_id,GeneB\n007,{value}\n", encoding="utf-8")
        with pytest.raises(ReaderFormatError, match=message):
            read_cells(bind_counts(counts), bind_metadata(metadata))

    def test_rejects_empty_counts_source(self, paths: tuple[ArtifactFile, ArtifactFile]) -> None:
        counts, metadata = paths
        counts.write_text("cell_id,GeneB\n", encoding="utf-8")
        with pytest.raises(ReaderFormatError, match="no count rows"):
            read_cells(bind_counts(counts), bind_metadata(metadata))

    def test_wide_sparse_counts_use_bounded_blocks(
        self, paths: tuple[ArtifactFile, ArtifactFile], mocker: MockerFixture
    ) -> None:
        count_path, metadata_path = paths
        rows, columns = 1_100, 1_020
        with count_path.open("w", encoding="utf-8") as handle:
            handle.write("cell_id," + ",".join(f"Gene{i}" for i in range(columns)) + "\n")
            for i in range(rows):
                handle.write(f"cell_{i},2{',0' * (columns - 1)}\n")
        metadata_path.write_text(
            _METADATA_HEADER + "".join(f"cell_{i},001,007,16,6,9,8,3,9,32,1\n" for i in range(rows)),
            encoding="utf-8",
        )
        parser = mocker.spy(tables, "count_batch_to_csr")
        table = read_cells(bind_counts(count_path), bind_metadata(metadata_path)).table
        assert table.shape == (rows, columns)
        assert isinstance(table.X, csr_array)
        assert table.X.nnz == rows
        assert_array_equal(table.X.data, np.full(rows, 2, dtype=np.float32))
        assert_array_equal(table.X.indices, np.zeros(rows, dtype=np.int32))
        assert all(call.args[0].num_rows < rows for call in parser.call_args_list)
        assert sum(call.args[0].num_rows for call in parser.call_args_list) == rows

    def test_closes_count_stream_on_conversion_failure(
        self, paths: tuple[ArtifactFile, ArtifactFile], mocker: MockerFixture
    ) -> None:
        count_path, metadata_path = paths
        count_path.write_text(f"cell_id,GeneB\n007,{2**53 + 1}\n", encoding="utf-8")
        counts, metadata = bind_counts(count_path), bind_metadata(metadata_path)
        opened = mocker.spy(type(count_path), "open")
        with pytest.raises(ReaderFormatError, match=r"above 2\*\*53"):
            read_cells(counts, metadata)
        assert opened.spy_return.closed

    @pytest.mark.parametrize("records", [_METADATA_CELLS[:2], [*_METADATA_CELLS[:2], "3" + _METADATA_CELLS[2][1:]]])
    def test_rejects_distinct_source_populations(
        self, paths: tuple[ArtifactFile, ArtifactFile], records: list[str]
    ) -> None:
        counts, metadata = paths
        metadata.write_text(_METADATA_HEADER + "".join(records), encoding="utf-8")
        with pytest.raises(ReaderFormatError, match="different count and metadata cell populations"):
            read_cells(bind_counts(counts), bind_metadata(metadata))

    def test_aligns_studio_subset_and_preserves_lexical_clusters(
        self, paths: tuple[ArtifactFile, ArtifactFile], tmp_path: Path
    ) -> None:
        counts, metadata = paths
        studio = ArtifactFile(tmp_path / "studio.csv")
        studio.write_text(
            "X_UMAP,Z_UMAP,Y_UMAP,Cluster,cell_id,X_pixels\n1,3,2,007,10,999\n4,6,5,7,007,999\n",
            encoding="utf-8",
        )
        table = read_cells(bind_counts(counts), bind_metadata(metadata), bind_studio(studio)).table
        clusters = table.obs["Cluster"]
        assert clusters.cat.categories.tolist() == ["007", "7"]
        assert clusters.iloc[0] == "7"
        assert pd.isna(clusters.iloc[1])
        assert clusters.iloc[2] == "007"
        assert_array_equal(table.obsm["X_umap"], [[4, 5, 6], [np.nan, np.nan, np.nan], [1, 2, 3]])
        assert table.obs["X_pixels"].tolist() == [4, 8, 16]

    @pytest.mark.parametrize(
        ("rows", "message"),
        [
            ("020,001,1,2,3\n", "absent from counts"),
            ("007,001,1,2,3\n007,002,2,3,4\n", "duplicate cell IDs"),
            ("007,,1,2,3\n", "nonempty text.*Cluster"),
            ("007,001,1,NaN,3\n", "finite numbers.*Y_UMAP"),
        ],
    )
    def test_rejects_malformed_studio_subset(
        self, paths: tuple[ArtifactFile, ArtifactFile], tmp_path: Path, rows: str, message: str
    ) -> None:
        counts, metadata = paths
        studio = ArtifactFile(tmp_path / "studio.csv")
        studio.write_text("cell_id,Cluster,X_UMAP,Y_UMAP,Z_UMAP\n" + rows, encoding="utf-8")
        with pytest.raises(ReaderFormatError, match=message):
            read_cells(bind_counts(counts), bind_metadata(metadata), bind_studio(studio))
