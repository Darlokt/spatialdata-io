"""Check Explorer level-zero discovery and lazy, isolated reads."""

from __future__ import annotations

import json
import pickle
import zipfile
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from dask.callbacks import Callback

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.xenium import _explorer_transcripts as explorer
from tests.integration.readers.xenium import _fixtures as fx

if TYPE_CHECKING:
    from pathlib import Path

    import dask.dataframe as dd
    from pytest_mock import MockerFixture

    from spatialdata_io.readers._utils.metadata.json import JsonValue

CONTEXT = SourceIdentity("xenium", "Explorer transcripts", "6.0")


def _read(path: Path) -> tuple[dd.DataFrame, dict[str, JsonValue]]:
    return explorer.read_explorer_transcripts(
        ArtifactFile(path), features=pd.Index(["GeneA", "GeneB", "GeneC"]), context=CONTEXT
    )


@pytest.mark.parametrize(
    ("version", "codeword_dtype"),
    [("4.2", "<u2"), ("4.3", "<u2"), ("5.0", "<u2"), ("5.1", "<u2"), ("5.2", "<u4"), ("5.3", "<u4"), ("5.3", "<u2")],
)
def test_declared_order_and_native_precision(tmp_path: Path, version: str, codeword_dtype: str) -> None:
    path = fx.write_explorer(tmp_path, version, codeword_dtype=codeword_dtype)
    tasks = []
    with Callback(pretask=lambda *_: tasks.append(1)):
        points, facts = _read(path)
    assert not tasks
    assert facts == {
        "archive_version": version,
        "encoding": "explorer",
        "dataset_uuid": "00000000-0000-0000-0000-000000000001",
        "coordinate_space": "refined-final_global_micron",
        "spatial_units": "micron",
        "number_rnas": 4,
    }
    assert points.divisions == (0, 3)
    frame = pickle.loads(pickle.dumps(points)).compute()  # noqa: S301 - Own in-memory graph.
    assert frame.index.tolist() == [0, 1, 2, 3]
    assert frame.feature_name.cat.categories.tolist() == ["GeneC", "GeneA"]
    assert frame.feature_name.tolist() == ["GeneA", "GeneC"] * 2
    assert frame.fov_name.tolist() == ["F02", "F01"] * 2
    assert frame.transcript_id.tolist() == [2**63 + 9, 2**32 + 2, 2**63 + 10, 2**32 + 3]
    assert frame.codeword_index.tolist() == [2, 1] * 2
    assert str(frame.codeword_index.dtype) == "uint32[pyarrow]"
    assert str(frame.transcript_id.dtype) == "uint64[pyarrow]"
    assert str(frame.qv.dtype) == "float[pyarrow]"
    np.testing.assert_array_equal(frame.qv, [0.5, 40] * 2)
    np.testing.assert_array_equal(
        frame[["x", "y", "z"]].to_numpy(),
        np.array([[1, 2, 3], [4, 5, 6], [2, 2, 3], [4, 5, 6]], np.float32),
        strict=True,
    )


def test_unfamiliar_archive_preserves_versions_and_lazy_validation(tmp_path: Path) -> None:
    path = fx.write_explorer(tmp_path, "6.1", defect="mapping")
    with pytest.warns(UserWarning, match="transcripts.zarr.zip.*6.1") as caught:
        points, facts = _read(path)
    assert len(caught) == 1
    assert facts["archive_version"] == "6.1"
    with pytest.raises(ReaderFormatError, match="codeword and gene disagree"):
        points.compute(scheduler="synchronous")


def test_wide_codeword_survives_an_unfamiliar_minor_version(tmp_path: Path) -> None:
    original = fx.write_explorer(tmp_path, "5.3", codeword_dtype="<u4")
    path = tmp_path / "wide.zip"
    code = 2**16
    with zipfile.ZipFile(original) as src, zipfile.ZipFile(path, "w") as out:
        for key in src.namelist():
            value = src.read(key)
            if key == ".zattrs":
                attrs = json.loads(value)
                attrs["codeword_count"] = code + 1
                attrs["codeword_gene_mapping"] += [1] * (code + 1 - len(attrs["codeword_gene_mapping"]))
                value = json.dumps(attrs).encode()
            elif key == "grids/0/10,2/codeword_identity/0.0":
                value = np.array([code, 1], dtype="<u4").tobytes()
            out.writestr(key, value)

    points, _ = _read(path)
    assert points.compute()["codeword_index"].tolist() == [code, 1, 2, 1]


def test_late_revision_and_chunk_locality(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    path = fx.write_explorer(tmp_path)
    revised = tmp_path / "revised.zip"
    with zipfile.ZipFile(path) as old, zipfile.ZipFile(revised, "w") as new:
        new.writestr("grids/.zattrs", "{}")
        for key in old.namelist():
            if key != "grids/.zattrs":
                new.writestr(key, old.read(key))
        with pytest.warns(UserWarning, match="Duplicate name"):
            new.writestr("grids/.zattrs", old.read("grids/.zattrs"))
    monkeypatch.setattr(explorer, "_TARGET_BYTES", 48)
    reads = mocker.spy(zipfile.ZipFile, "open")
    points, _ = _read(revised)
    assert points.divisions == (0, 1, 2, 3, 3)

    def payloads() -> set[str]:
        return {str(call.args[1]) for call in reads.call_args_list if str(call.args[1]).endswith(("/0.0", "/1.0"))}

    assert not payloads()
    assert points.partitions[1].compute(scheduler="synchronous").index.tolist() == [1]
    assert payloads() == {
        f"grids/0/10,2/{name}/1.0"
        for name in ("location", "id", "uuid", "quality_score", "gene_identity", "codeword_identity")
    }


@pytest.mark.parametrize(
    ("defect", "expected"),
    [
        ("units", "micron"),
        ("total", "number_rnas"),
        ("missing_gene", "matrix"),
        ("shape", "shape"),
        ("chunk", "expected one chunk"),
    ],
)
def test_bad_declarations(tmp_path: Path, defect: str, expected: str) -> None:
    with pytest.raises(ReaderFormatError, match=expected):
        _read(fx.write_explorer(tmp_path, defect=defect))


@pytest.mark.parametrize(
    ("member", "change", "expected"),
    [
        (".zattrs", {"major_version": False}, "nonnegative integer"),
        (".zattrs", {"minor_version": -1}, "nonnegative integer"),
        (".zattrs", {"minor_version": True}, "nonnegative integer"),
        (".zattrs", {"codeword_count": 1}, "codeword_count"),
        (".zattrs", {"codeword_gene_mapping": [2, 1, 1]}, "codeword_gene_mapping"),
        (".zattrs", {"fov_names": ["a", "a"]}, "fov_names"),
        (".zattrs", {"dataset_uuid": "/private/path"}, "dataset_uuid"),
        ("grids/.zattrs", {"grid_keys": []}, "level-zero"),
        ("grids/.zattrs", {"grid_keys": [["2,1", "2,1"]]}, "distinct"),
        ("grids/.zattrs", {"grid_keys": [["./0", "2,1"]]}, "numeric"),
        ("grids/.zattrs", {"grid_keys": [["0,0", "2,1"]]}, "stored tiles"),
        ("grids/0/10,2/codeword_identity/.zarray", {"dtype": "<u2"}, "codeword_identity.*dtype"),
        ("grids/0/10,2/codeword_identity/.zarray", {"dtype": "<i4"}, "codeword_identity.*dtype"),
        ("grids/0/10,2/gene_identity/.zarray", {"dtype": "<u4"}, "gene_identity.*dtype"),
    ],
)
def test_invalid_metadata(tmp_path: Path, member: str, change: dict[str, object], expected: str) -> None:
    original = fx.write_explorer(tmp_path)
    broken = tmp_path / "broken.zip"
    with zipfile.ZipFile(original) as src, zipfile.ZipFile(broken, "w") as out:
        for key in src.namelist():
            value = src.read(key)
            if key == member:
                value = json.dumps(json.loads(value) | change).encode()
            out.writestr(key, value)
    with pytest.raises(ReaderFormatError, match=expected):
        _read(broken)


def test_reserved_categories_without_matrix(tmp_path: Path) -> None:
    path = fx.write_explorer(tmp_path, defect="reserved")
    tasks: list[object] = []
    with (
        Callback(pretask=lambda *args: tasks.append(args)),
        pytest.raises(ReaderFormatError, match="__UNKNOWN_CATEGORIES__") as error,
    ):
        explorer.read_explorer_transcripts(ArtifactFile(path), features=None, context=CONTEXT)
    assert any(str(path) in note for note in error.value.__notes__)
    assert not tasks


def test_malformed_array_metadata_preserves_parser_cause(tmp_path: Path) -> None:
    original = fx.write_explorer(tmp_path)
    broken = tmp_path / "broken.zip"
    with zipfile.ZipFile(original) as src, zipfile.ZipFile(broken, "w") as out:
        for key in src.namelist():
            out.writestr(key, b"{" if key.endswith("location/.zarray") else src.read(key))
    with pytest.raises(ReaderFormatError) as caught:
        _read(broken)
    assert isinstance(caught.value.__cause__, json.JSONDecodeError)
    assert sum(str(broken) in note for note in caught.value.__notes__) == 1


def test_duplicate_payload(tmp_path: Path) -> None:
    path = fx.write_explorer(tmp_path)
    with zipfile.ZipFile(path, "a") as archive, pytest.warns(UserWarning, match="Duplicate name"):
        archive.writestr("grids/0/2,1/uuid/0.0", b"bad")
    with pytest.raises(ReaderFormatError, match="duplicate ZIP member"):
        _read(path)


@pytest.mark.parametrize(
    ("defect", "expected"), [("fov", "out-of-range"), ("mapping", "disagree"), ("qv", "nonfinite")]
)
def test_event_errors_are_lazy(tmp_path: Path, defect: str, expected: str) -> None:
    points, _ = _read(fx.write_explorer(tmp_path, defect=defect))
    with pytest.raises(ReaderFormatError, match=expected):
        points.compute(scheduler="synchronous")


def test_missing_archive_preserves_native_failure(tmp_path: Path) -> None:
    path = fx.write_explorer(tmp_path)
    points, _ = _read(path)
    path.unlink()
    with pytest.raises(FileNotFoundError) as eager:
        _read(path)
    with pytest.raises(FileNotFoundError) as lazy:
        points.compute(scheduler="synchronous")
    for failure in (eager.value, lazy.value):
        assert failure.filename == str(path)
        assert any("Explorer transcripts" in note for note in failure.__notes__)


def test_unexpected_worker_failure_propagates(tmp_path: Path, mocker: MockerFixture) -> None:
    path = fx.write_explorer(tmp_path)
    points, _ = _read(path)
    fault = RuntimeError("unexpected failure")
    mocker.patch.object(explorer, "_events", side_effect=fault)
    with pytest.raises(RuntimeError) as caught:
        points.compute(scheduler="synchronous")
    assert caught.value is fault
    assert any(str(path) in note for note in fault.__notes__)
