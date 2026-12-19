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
from spatialdata_io.experimental.pyxa._counts import read_counts
from spatialdata_io.experimental.pyxa._schemas import (
    METADATA_TYPES,
    STUDIO_TYPES,
    bind_counts,
    bind_projected,
)
from spatialdata_io.experimental.pyxa._tables import align_cells, build_cells, label_ranks, read_metadata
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
        metadata = read_metadata(bind_projected(paths[1], METADATA_TYPES))
        assert metadata.index.tolist() == ["10", "007", "2"]
        assert str(metadata.index.dtype) == "string[pyarrow]"
        assert metadata["FOV"].tolist() == ["001", "002", "003"]
        assert metadata["Z_pixels"].tolist() == [9, -2, 0]
        assert "ignored" not in metadata
        assert all(isinstance(dtype, pd.ArrowDtype) for dtype in metadata.dtypes)


class TestReadCells:
    def test_linkage_keeps_count_order_and_source_centroids(self, paths: tuple[ArtifactFile, ArtifactFile]) -> None:
        counts, metadata = paths
        source = bind_projected(metadata, METADATA_TYPES)
        frame = read_metadata(source)
        matrix, ids = read_counts(bind_counts(counts), expression=True)
        assert matrix is not None
        table, centroids = build_cells(
            matrix,
            pd.Index(["GeneB", "Blank1", "GeneA"]),
            frame,
            order=align_cells(frame.index, ids),
            studio=None,
            ranks=label_ranks(frame.index),
        )
        assert_array_equal(table.obs["label_id"], [1, 3, 2])
        expression = table.X
        assert isinstance(expression, csr_array)
        assert expression.has_canonical_format
        assert expression.dtype == np.dtype(np.float32)
        assert_array_equal(expression.indptr, [0, 2, 2, 3])
        assert_array_equal(expression.indices, [0, 2, 1])
        assert_array_equal(expression.data, [2, 1, 1])
        assert table.obs_names.tolist() == ["007", "2", "10"]
        assert table.var_names.tolist() == ["GeneB", "Blank1", "GeneA"]
        assert table.obs["cell_id"].tolist() == table.obs_names.tolist()
        assert table.obs["region"].tolist() == ["cell_centroids"] * 3
        assert table.obs["Z_um"].tolist() == [-2, 0, 9]
        assert table.obs["X_pixels"].tolist() == [4, 8, 16]
        assert table.obs["FOV"].tolist() == ["002", "003", "001"]
        assert "region" not in frame
        assert "Z_um" in frame
        assert_array_equal(table.obsm["spatial"], [[2, 4], [4, 1], [8, 3]])
        assert table.uns[POSITIONS_KEY]["coordinates"]["spatial"]["axes"] == ["x", "y"]
        assert table.uns[TableModel.ATTRS_KEY]["region"] == "cell_centroids"
        assert table.uns[TableModel.ATTRS_KEY]["instance_key"] == "cell_id"
        assert get_transformation(centroids, to_coordinate_system="global") == Identity()
        points = centroids.compute()
        assert points.index.tolist() == ["10", "007", "2"]
        assert points.columns.tolist() == ["x", "y", "z"]
        assert_array_equal(points, [[8, 3, 9], [2, 4, -2], [4, 1, 0]])
        assert all(dtype == np.dtype(np.float64) for dtype in points.dtypes)

    def test_label_capacity(self, paths: tuple[ArtifactFile, ArtifactFile], mocker: MockerFixture) -> None:
        source = bind_projected(paths[1], METADATA_TYPES)
        mocker.patch.object(tables, "_MAX_LABEL_ID", 2)
        with pytest.raises(ReaderFormatError, match="positive uint32 labels"):
            label_ranks(read_metadata(source).index)

    @pytest.mark.parametrize("records", [_METADATA_CELLS[:2], [*_METADATA_CELLS[:2], "3" + _METADATA_CELLS[2][1:]]])
    def test_rejects_distinct_source_populations(
        self, paths: tuple[ArtifactFile, ArtifactFile], records: list[str]
    ) -> None:
        counts, metadata = paths
        metadata.write_text(_METADATA_HEADER + "".join(records), encoding="utf-8")
        source = bind_projected(metadata, METADATA_TYPES)
        with pytest.raises(ReaderFormatError, match="different count and metadata cell populations"):
            align_cells(read_metadata(source).index, read_counts(bind_counts(counts), expression=False)[1])

    def test_aligns_studio_subset_and_preserves_lexical_clusters(self, tmp_path: Path) -> None:
        studio = ArtifactFile(tmp_path / "studio.csv")
        studio.write_text(
            "X_UMAP,Z_UMAP,Y_UMAP,Cluster,cell_id,X_pixels\n1,3,2,007,10,999\n4,6,5,7,007,999\n",
            encoding="utf-8",
        )
        clusters, embedding = tables.read_studio(bind_projected(studio, STUDIO_TYPES), pd.Index(["007", "2", "10"]))
        assert clusters.categories.tolist() == ["007", "7"]
        assert clusters[0] == "7"
        assert clusters.isna()[1]
        assert clusters[2] == "007"
        assert_array_equal(embedding, [[4, 5, 6], [np.nan, np.nan, np.nan], [1, 2, 3]])

    @pytest.mark.parametrize(
        ("rows", "message"),
        [
            ("020,001,1,2,3\n", "absent from counts"),
            ("007,001,1,2,3\n007,002,2,3,4\n", "duplicate cell IDs"),
            ("007,,1,2,3\n", "nonempty text.*Cluster"),
            ("007,001,1,NaN,3\n", "finite numbers.*Y_UMAP"),
        ],
    )
    def test_rejects_malformed_studio_subset(self, tmp_path: Path, rows: str, message: str) -> None:
        studio = ArtifactFile(tmp_path / "studio.csv")
        studio.write_text("cell_id,Cluster,X_UMAP,Y_UMAP,Z_UMAP\n" + rows, encoding="utf-8")
        with pytest.raises(ReaderFormatError, match=message):
            tables.read_studio(bind_projected(studio, STUDIO_TYPES), pd.Index(["007", "2", "10"]))
