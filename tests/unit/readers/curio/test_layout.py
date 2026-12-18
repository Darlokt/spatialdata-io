"""Identify the staged primary file and resolve only the requested sample's reports."""

from __future__ import annotations

import errno
from typing import TYPE_CHECKING

import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.curio._layout import discover_layout

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


class TestDiscoverLayout:
    def test_logical_identity_and_selection(self, tmp_path: Path) -> None:
        target = tmp_path / "opaque"
        target.touch()
        (tmp_path / "a_b_anndata.h5ad").symlink_to(target)
        (tmp_path / "a_b_anndata.h5ad.backup").touch()
        (tmp_path / "other_Metrics.csv").touch()
        (tmp_path / "a_b_Metrics.csv").symlink_to(tmp_path / "missing")
        layout = discover_layout(tmp_path, analysis=False, path_policy="strict")
        assert layout.sample_id == "a_b"
        assert layout.h5ad == target
        assert layout.analysis is None
        for suffix in (
            "cluster_assignment.txt",
            "variable_features_clusters.txt",
            "variable_features_spatial_moransi.txt",
        ):
            (tmp_path / f"a_b_{suffix}").touch()
        with pytest.raises(FileNotFoundError) as raised:
            discover_layout(tmp_path, analysis=True, path_policy="strict")
        assert raised.value.errno == errno.ENOENT
        assert raised.value.filename == str(tmp_path / "a_b_Metrics.csv")
        (tmp_path / "missing").touch()
        selected = discover_layout(tmp_path, analysis=True, path_policy="strict")
        assert selected.analysis is not None
        assert selected.analysis.metrics == tmp_path / "missing"

    def test_missing_and_wrong_kind(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match=r"anndata\.h5ad") as missing:
            discover_layout(tmp_path, analysis=False, path_policy="strict")
        assert missing.value.filename == str(tmp_path)
        directory = tmp_path / "run_anndata.h5ad"
        directory.mkdir()
        with pytest.raises(IsADirectoryError) as error:
            discover_layout(tmp_path, analysis=False, path_policy="strict")
        assert error.value.errno == errno.EISDIR
        assert error.value.filename == str(directory)

    @pytest.mark.parametrize(("prefixes", "message"), [([""], "nonempty sample prefix"), (["a", "b"], "2 candidates")])
    def test_ambiguous_identity(self, tmp_path: Path, prefixes: list[str], message: str) -> None:
        for prefix in prefixes:
            (tmp_path / f"{prefix}_anndata.h5ad").touch()
        with pytest.raises(ReaderFormatError, match=message):
            discover_layout(tmp_path, analysis=False, path_policy="strict")

    def test_only_selected_links_follow_policy(self, tmp_path: Path, link_outside_root: Callable[[Path], Path]) -> None:
        for suffix in (
            "anndata.h5ad",
            "cluster_assignment.txt",
            "Metrics.csv",
            "variable_features_clusters.txt",
            "variable_features_spatial_moransi.txt",
        ):
            (tmp_path / f"run_{suffix}").touch()
        metrics = tmp_path / "run_Metrics.csv"
        link_outside_root(metrics)
        assert discover_layout(tmp_path, analysis=False, path_policy="strict").analysis is None
        with pytest.raises(ReaderFormatError, match="outside"):
            discover_layout(tmp_path, analysis=True, path_policy="strict")
        staged = discover_layout(tmp_path, analysis=True, path_policy="relaxed")
        assert staged.analysis is not None
        assert staged.analysis.metrics == metrics
