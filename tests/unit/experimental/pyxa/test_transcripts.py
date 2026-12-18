"""Source-ordered path-backed transcript points and lazy validation."""

from __future__ import annotations

import pickle
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from dask.callbacks import Callback
from numpy.testing import assert_array_equal
from spatialdata.transformations import Identity, get_transformation

from spatialdata_io.experimental.pyxa import _transcripts as transcripts
from spatialdata_io.experimental.pyxa._schemas import (
    STRING_DTYPE,
    TRANSCRIPT_TYPES,
    bind_counts,
    bind_projected,
)
from spatialdata_io.experimental.pyxa._transcripts import read_transcripts
from spatialdata_io.readers._utils.csv.blocks import read_csv_blocks
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture

    from spatialdata_io.experimental.pyxa._schemas import TabularSource

_HEADER = "Gene,FOV,cell_id,ROI,Z_pixels,Z_um,X_pixels,Y_pixels,X_um,Y_um,extra\n"
_FEATURES = ("GeneB", "Gene,C", "Undetected")
_CELL_IDS = pd.Index(["007", "9007199254740993"], dtype=STRING_DTYPE)
_UNASSIGNED = '"Gene,C",001,Region_-1,000,-2,-1,3.5,2,7,-4,ignore\n'


@pytest.fixture
def setup_blocks(mocker: MockerFixture) -> None:
    mocker.patch.object(transcripts, "read_csv_blocks", partial(read_csv_blocks, block_bytes=500))


def _counts(root: Path) -> TabularSource:
    path = ArtifactFile(root / "cell_by_gene_v1.csv")
    path.write_text('cell_id,GeneB,"Gene,C",Undetected\n')
    return bind_counts(path)


def _write_source(path: Path, last_record: str = _UNASSIGNED) -> TabularSource:
    path.write_text(
        _HEADER + "GeneB,009,007,000,-1,-0.5,1.25,2,1.5,2.5,ignore\n" * 23 + last_record,
        encoding="utf-8",
    )
    return bind_projected(ArtifactFile(path), TRANSCRIPT_TYPES)


class TestReadTranscripts:
    @pytest.mark.usefixtures("setup_blocks")
    def test_known_categories_and_exact_values_without_eager_work(self, tmp_path: Path, mocker: MockerFixture) -> None:
        source = _write_source(tmp_path / "transcripts.csv")
        tasks = mocker.Mock()
        with Callback(pretask=tasks):
            points = read_transcripts(source, counts=_counts(tmp_path), cell_ids=_CELL_IDS, version="1.0")
        tasks.assert_not_called()
        assert points.npartitions == 2
        assert points["Gene"].cat.known
        assert points["Gene"].cat.categories.tolist() == list(_FEATURES)
        assert get_transformation(points, to_coordinate_system="global") == Identity()

        restored = pickle.loads(pickle.dumps(points))  # noqa: S301, RUF100 - Test-owned graph.
        result = restored.compute()
        assert result.index.is_unique
        assert tuple(result.columns) == (
            "x",
            "y",
            "z",
            "Gene",
            "cell_id",
            "FOV",
            "ROI",
            "X_pixels",
            "Y_pixels",
            "Z_pixels",
            "assigned",
        )
        assert result["Gene"].tolist() == ["GeneB"] * 23 + ["Gene,C"]
        assert result["cell_id"].tolist() == ["007"] * 23 + ["Region_-1"]
        assert result["assigned"].tolist() == [True] * 23 + [False]
        assert result["FOV"].tolist() == ["009"] * 23 + ["001"]
        assert result["ROI"].tolist() == ["000"] * 24
        assert result["Z_pixels"].tolist() == [-1] * 23 + [-2]
        assert str(result["Z_pixels"].dtype) == "int64[pyarrow]"
        assert_array_equal(result.loc[:, ["x", "y", "z"]], [[1.5, 2.5, -0.5]] * 23 + [[7, -4, -1]])
        assert all(result[axis].dtype == np.dtype(np.float64) for axis in ("x", "y", "z"))

    @pytest.mark.usefixtures("setup_blocks")
    @pytest.mark.parametrize(
        ("last_record", "message"),
        [
            ("Unknown,001,Region_-1,000,-2,-1,3,2,7,-4,ignore\n", r"unknown Gene values \['Unknown'\]"),
            ("GeneB,001,7,000,-2,-1,3,2,7,-4,ignore\n", "unknown assigned cell IDs"),
            ("GeneB,001,,000,-2,-1,3,2,7,-4,ignore\n", "nonempty text.*cell_id"),
            ("GeneB,001,007,000,-2,-1,3,2,inf,-4,ignore\n", "finite numbers.*X_um"),
            ("GeneB,001,007,000,-2,-1,nan,2,7,-4,ignore\n", "finite numbers.*X_pixels"),
            ("GeneB,001,007,000,2.0,-1,3,2,7,-4,ignore\n", "malformed CSV"),
            ("GeneB,001,007,000,-2,-1,3,2,7,-4\n", "malformed CSV"),
        ],
    )
    def test_late_errors_are_limited_to_their_computed_partition(
        self, tmp_path: Path, last_record: str, message: str
    ) -> None:
        source = _write_source(tmp_path / "transcripts.csv", last_record)
        points = read_transcripts(source, counts=_counts(tmp_path), cell_ids=_CELL_IDS, version="1.0")
        assert points.npartitions == 2
        first = points.partitions[0].compute()
        assert not first.empty
        assert first["cell_id"].eq("007").all()
        with pytest.raises(ReaderFormatError, match=message) as caught:
            points.partitions[1].compute()
        assert any(str(source.path) in note for note in caught.value.__notes__)

    @pytest.mark.parametrize("record", ["", _UNASSIGNED])
    def test_zero_assigned_ids(self, tmp_path: Path, record: str) -> None:
        path = ArtifactFile(tmp_path / "transcripts.csv")
        path.write_text(_HEADER + record, encoding="utf-8")
        points = read_transcripts(
            bind_projected(path, TRANSCRIPT_TYPES), counts=_counts(tmp_path), cell_ids=_CELL_IDS, version="1.0"
        )
        result = points.compute()
        assert result["assigned"].tolist() == ([False] if record else [])
        assert points["Gene"].cat.categories.tolist() == list(_FEATURES)
