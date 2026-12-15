"""Known, source-ordered categorical vocabularies for large point partitions."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import dask.dataframe as dd
import pandas as pd
import pyarrow as pa
import pytest
from dask.callbacks import Callback

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.points import (
    categorize_features,
    require_known_categories,
    suppress_points_index_warning,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_known_categories_check_only_reads_metadata(tmp_path: Path) -> None:
    context = ReaderErrorContext("example", "counts")
    path = tmp_path / "panel.csv"
    tasks: list[object] = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        for feature in ("unused", "__UNKNOWN_CATEGORIES__"):
            values = pd.Series(pd.Categorical(["A"], categories=["A", feature]))
            genes = dd.from_pandas(values, npartitions=1)
            if feature == "unused":
                require_known_categories(genes, context=context, path=path)
            else:
                with pytest.raises(ReaderFormatError, match="__UNKNOWN_CATEGORIES__") as caught:
                    require_known_categories(genes, context=context, path=path)
                assert caught.value.path == path
    assert tasks == []


class TestCategorizeFeatures:
    context = ReaderErrorContext("example", "transcripts", "1.0")

    @pytest.mark.parametrize("values", [[], ["001", "é", "001", "z", "é"]])
    def test_matches_direct_lookup_and_keeps_unused_categories(self, tmp_path: Path, values: list[str]) -> None:
        series = pd.Series(values, dtype=pd.ArrowDtype(pa.string()))
        features = pd.Index(["z", "unused", "é", "001"])
        expected = pd.Categorical.from_codes(features.get_indexer(pd.Index(series.array)), categories=features)
        actual = categorize_features(series, features, context=self.context, path=tmp_path / "events.csv")
        pd.testing.assert_index_equal(actual.categories, features)
        assert actual.equals(expected)

    @pytest.mark.parametrize(("bad", "sample"), [(None, "<NA>"), ("", "''"), ("unknown", "'unknown'")])
    def test_unknown_or_missing_values_fail(self, tmp_path: Path, bad: str | None, sample: str) -> None:
        path = tmp_path / "events.csv"
        series = pd.Series(["001", bad, "001"], dtype=pd.ArrowDtype(pa.string()), name="gene")
        with pytest.raises(ReaderFormatError) as caught:
            categorize_features(series, pd.Index(["001"]), context=self.context, path=path)
        assert caught.value.context == self.context
        assert caught.value.path == path
        assert caught.value.found == f"unknown gene values [{sample}]"
        assert caught.value.expected == "gene values from the count matrix"

    def test_reports_first_five_distinct_unknowns_in_source_order(self, tmp_path: Path) -> None:
        series = pd.Series(["z", "A", "z", "é", "001", "A", "b", "2", "extra"], dtype=pd.ArrowDtype(pa.string()))
        with pytest.raises(ReaderFormatError) as caught:
            categorize_features(series, pd.Index(["A"]), context=self.context, path=tmp_path / "events.csv")
        assert caught.value.found == "unknown feature values ['z', 'é', '001', 'b', '2']"

    def test_limits_long_feature_names_in_errors(self, tmp_path: Path) -> None:
        series = pd.Series(["start" + "x" * 10000 + "end"], dtype=pd.ArrowDtype(pa.string()))
        with pytest.raises(ReaderFormatError, match=r"start.*\.\.\..*end") as caught:
            categorize_features(series, pd.Index(["A"]), context=self.context, path=tmp_path / "events.csv")
        assert len(caught.value.found) < 120


class TestSuppressPointsIndexWarning:
    def test_scope_and_unrelated_warnings(self) -> None:
        message = "The index of the dataframe is not monotonic increasing. It is recommended to sort the data"
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            with suppress_points_index_warning():
                warnings.warn(message, UserWarning, stacklevel=1)
                warnings.warn("an unrelated point warning", UserWarning, stacklevel=1)
            warnings.warn(message, UserWarning, stacklevel=1)
        assert [str(item.message) for item in captured] == ["an unrelated point warning", message]
