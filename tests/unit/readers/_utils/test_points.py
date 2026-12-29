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

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.points import categorize_features, parse_transcript_points

if TYPE_CHECKING:
    from pytest_mock import MockerFixture


class TestCategorizeFeatures:
    @pytest.mark.parametrize("values", [[], ["001", "é", "001", "z", "é"]])
    def test_matches_direct_lookup_and_keeps_unused_categories(self, values: list[str]) -> None:
        series = pd.Series(values, dtype=pd.ArrowDtype(pa.string()))
        features = pd.Index(["z", "unused", "é", "001"])
        expected = pd.Categorical.from_codes(features.get_indexer(pd.Index(series.array)), categories=features)
        actual = categorize_features(series, features)
        pd.testing.assert_index_equal(actual.categories, features)
        assert actual.equals(expected)

    @pytest.mark.parametrize(("bad", "sample"), [(None, "<NA>"), ("", "''"), ("unknown", "'unknown'")])
    def test_unknown_or_missing_values_fail(self, bad: str | None, sample: str) -> None:
        series = pd.Series(["001", bad, "001"], dtype=pd.ArrowDtype(pa.string()), name="gene")
        with pytest.raises(ReaderFormatError) as caught:
            categorize_features(series, pd.Index(["001"]))
        assert sample in str(caught.value)
        assert "gene" in str(caught.value)

    def test_reports_first_five_distinct_unknowns_in_source_order(self) -> None:
        series = pd.Series(["z", "A", "z", "é", "001", "A", "b", "2", "extra"], dtype=pd.ArrowDtype(pa.string()))
        with pytest.raises(ReaderFormatError) as caught:
            categorize_features(series, pd.Index(["A"]))
        assert "['z', 'é', '001', 'b', '2']" in str(caught.value)

    def test_limits_long_feature_names_in_errors(self) -> None:
        series = pd.Series(["start" + "x" * 10000 + "end"], dtype=pd.ArrowDtype(pa.string()))
        with pytest.raises(ReaderFormatError, match=r"start.*\.\.\..*end") as caught:
            categorize_features(series, pd.Index(["A"]))
        assert len(str(caught.value)) < 180


class TestParseTranscriptPoints:
    @staticmethod
    def _frame(unused: str = "unused") -> dd.DataFrame:
        names = pd.Categorical(["B", "A"], categories=["B", unused, "A"])
        return dd.from_pandas(pd.DataFrame({"x": [2.0, 1.0], "y": [3.0, 4.0], "gene": names}), npartitions=2)

    @pytest.mark.parametrize("known_divisions", [False, True])
    def test_preserves_vocabulary_and_divisions_without_tasks(self, *, known_divisions: bool) -> None:
        frame = self._frame()
        if not known_divisions:
            frame = frame.clear_divisions()
        tasks: list[object] = []
        filters = list(warnings.filters)
        with Callback(pretask=lambda key, *_: tasks.append(key)):
            points = parse_transcript_points(
                frame,
                axes="xy",
                feature_key="gene",
                transformations={"roi": Identity()},
            )
        assert warnings.filters == filters
        assert tasks == []
        assert points.divisions == frame.divisions
        assert points["gene"].cat.categories.tolist() == ["B", "unused", "A"]
        assert get_transformation(points, to_coordinate_system="roi") == Identity()
        pd.testing.assert_frame_equal(points.compute(), frame.compute())

    def test_rejects_reserved_category_before_scanning_events(self) -> None:
        frame = self._frame("__UNKNOWN_CATEGORIES__")
        tasks: list[object] = []
        with (
            Callback(pretask=lambda key, *_: tasks.append(key)),
            pytest.raises(ReaderFormatError, match="__UNKNOWN_CATEGORIES__"),
        ):
            _ = parse_transcript_points(
                frame,
                axes="xy",
                feature_key="gene",
                transformations={"roi": Identity()},
            )
        assert tasks == []

    @pytest.mark.parametrize("known_divisions", [False, True])
    def test_warning_scope_on_model_failure(self, mocker: MockerFixture, *, known_divisions: bool) -> None:
        message = "The index of the dataframe is not monotonic increasing. It is recommended to sort the data"

        def fail(*_args: object, **_kwargs: object) -> None:
            warnings.warn(message, UserWarning, stacklevel=1)
            warnings.warn("an unrelated point warning", UserWarning, stacklevel=1)
            reason = "injected"
            raise RuntimeError(reason)

        mocker.patch.object(PointsModel, "parse", side_effect=fail)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            with pytest.raises(RuntimeError, match="injected"):
                _ = parse_transcript_points(
                    self._frame() if known_divisions else self._frame().clear_divisions(),
                    axes="xy",
                    feature_key="gene",
                    transformations={"roi": Identity()},
                )
            messages = [str(item.message) for item in captured]
            assert "an unrelated point warning" in messages
            assert (message in messages) is known_divisions
            captured.clear()
            warnings.warn(message, UserWarning, stacklevel=1)
            assert len(captured) == 1
