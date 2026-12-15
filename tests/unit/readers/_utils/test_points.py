"""Known, source-ordered categorical vocabularies for large point partitions."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import dask.dataframe as dd
import pandas as pd
import pyarrow as pa
import pytest
from dask.callbacks import Callback
from spatialdata.models import PointsModel
from spatialdata.transformations import Identity, get_transformation

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.points import categorize_features, parse_transcript_points

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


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


class TestParseTranscriptPoints:
    context = ReaderErrorContext("example", "counts", "1.0")

    @staticmethod
    def _frame(unused: str = "unused") -> dd.DataFrame:
        names = pd.Categorical(["B", "A"], categories=["B", unused, "A"])
        return dd.from_pandas(pd.DataFrame({"x": [2.0, 1.0], "y": [3.0, 4.0], "gene": names}), npartitions=2)

    @pytest.mark.parametrize("sort", [False, True])
    def test_preserves_vocabulary_and_divisions_without_tasks(self, tmp_path: Path, *, sort: bool) -> None:
        frame = self._frame()
        if not sort:
            frame = frame.clear_divisions()
        tasks: list[object] = []
        filters = list(warnings.filters)
        with Callback(pretask=lambda key, *_: tasks.append(key)):
            points = parse_transcript_points(
                frame,
                axes="xy",
                feature_key="gene",
                transformations={"roi": Identity()},
                context=self.context,
                path=tmp_path / "panel.csv",
                sort=sort,
            )
        assert warnings.filters == filters
        assert tasks == []
        assert points.divisions == frame.divisions
        assert points["gene"].cat.categories.tolist() == ["B", "unused", "A"]
        assert get_transformation(points, to_coordinate_system="roi") == Identity()
        pd.testing.assert_frame_equal(points.compute(), frame.compute())

    def test_rejects_reserved_category_before_scanning_events(self, tmp_path: Path) -> None:
        path = tmp_path / "panel.csv"
        frame = self._frame("__UNKNOWN_CATEGORIES__")
        tasks: list[object] = []
        with (
            Callback(pretask=lambda key, *_: tasks.append(key)),
            pytest.raises(ReaderFormatError, match="__UNKNOWN_CATEGORIES__") as caught,
        ):
            _ = parse_transcript_points(
                frame,
                axes="xy",
                feature_key="gene",
                transformations={"roi": Identity()},
                context=self.context,
                path=path,
            )
        assert caught.value.context == self.context
        assert caught.value.path == path
        assert tasks == []

    @pytest.mark.parametrize("sort", [False, True])
    def test_warning_scope_on_model_failure(self, tmp_path: Path, mocker: MockerFixture, *, sort: bool) -> None:
        message = "The index of the dataframe is not monotonic increasing. It is recommended to sort the data"

        def fail(*_args: object, **_kwargs: object) -> None:
            warnings.warn(message, UserWarning, stacklevel=1)
            warnings.warn("an unrelated point warning", UserWarning, stacklevel=1)
            reason = "injected"
            raise RuntimeError(reason)

        parser = mocker.patch.object(PointsModel, "parse", side_effect=fail)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            with pytest.raises(RuntimeError, match="injected"):
                _ = parse_transcript_points(
                    self._frame(),
                    axes="xy",
                    feature_key="gene",
                    transformations={"roi": Identity()},
                    context=self.context,
                    path=tmp_path / "panel.csv",
                    sort=sort,
                )
            warnings.warn(message, UserWarning, stacklevel=1)
        assert parser.call_args.kwargs["sort"] is sort
        expected = ["an unrelated point warning", message]
        if sort:
            expected.insert(0, message)
        assert [str(item.message) for item in captured] == expected
