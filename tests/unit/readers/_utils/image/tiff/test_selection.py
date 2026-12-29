"""Tests for caller TIFF index validation and the single-series rule."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.image.tiff.metadata import (
    TiffLevelMetadata,
    TiffMetadata,
    TiffPlaneMetadata,
    TiffSeriesMetadata,
)
from spatialdata_io.readers._utils.image.tiff.selection import select_level, validate_tiff_index
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

_PATH = Path("image.tif")


def _metadata(series: int) -> TiffMetadata:
    level = TiffLevelMetadata((4, 4), np.dtype(np.uint8), ("Y", "X"), (4, 4), None)
    return TiffMetadata(ArtifactFile(_PATH), (TiffSeriesMetadata((level,)),) * series, None)


class TestValidateTiffIndex:
    """Accept nonnegative integers, and None only for an optional selection."""

    @pytest.mark.parametrize("value", [0, 3])
    @pytest.mark.parametrize("optional", [True, False])
    def test_accepts_nonnegative_integers(self, value: int, *, optional: bool) -> None:
        validate_tiff_index(value, parameter="tiff_level", optional=optional)

    def test_accepts_none_when_optional(self) -> None:
        validate_tiff_index(None, parameter="tiff_series", optional=True)

    @pytest.mark.parametrize(
        ("value", "optional"),
        [(True, True), (1.0, True), ("0", True), (np.int64(0), True), (None, False), (False, False)],
    )
    def test_rejects_non_integers(self, value: object, *, optional: bool) -> None:
        with pytest.raises(TypeError, match="tiff_series"):
            validate_tiff_index(value, parameter="tiff_series", optional=optional)

    @pytest.mark.parametrize("optional", [True, False])
    def test_rejects_negative_indexes(self, *, optional: bool) -> None:
        with pytest.raises(ValueError, match="tiff_level"):
            validate_tiff_index(-1, parameter="tiff_level", optional=optional)


class TestSelectLevel:
    """Read the only series or an explicit one; never pick the first of several."""

    @pytest.mark.parametrize("option", [None, "tiff_series"])
    def test_only_series(self, option: str | None) -> None:
        metadata = _metadata(1)
        selection = select_level(metadata, None, 0, option=option)
        assert selection.index == (0, 0)
        assert selection.path == _PATH
        assert selection.storage is metadata.series[0].levels[0]

    def test_explicit_series_and_level_use_their_own_storage_record(self) -> None:
        metadata = _metadata(3)
        base = metadata.series[1].levels[0]
        reduced = TiffLevelMetadata((2, 2), base.dtype, base.axes, (2, 2), None)
        series = TiffSeriesMetadata((base, reduced))
        metadata = TiffMetadata(metadata.path, (metadata.series[0], series, metadata.series[2]), None)

        selection = select_level(metadata, 1, 1, option="tiff_series")

        assert selection.index == (1, 1)
        assert selection.storage is reduced

    @pytest.mark.parametrize(
        ("option", "expected"),
        [(None, "one TIFF series"), ("tiff_series", "one TIFF series or an explicit tiff_series selection")],
    )
    @pytest.mark.parametrize("count", [0, 2])
    def test_rejects_ambiguous_files_without_a_selection(self, option: str | None, expected: str, count: int) -> None:
        with pytest.raises(ReaderFormatError) as caught:
            select_level(_metadata(count), None, 0, option=option)

        assert f"{count} TIFF series" in str(caught.value)
        assert expected in str(caught.value)


class TestRequireTopLeft:
    def test_requires_plane_inspection(self) -> None:
        level = select_level(_metadata(1), None, 0)
        with pytest.raises(ValueError, match="include_base_planes"):
            level.require_top_left()

    @pytest.mark.parametrize("orientation", [1, 4])
    def test_checks_every_contributing_plane(self, orientation: int) -> None:
        planes = (TiffPlaneMetadata(_PATH, 0, None, 1), TiffPlaneMetadata(Path("linked.tif"), 3, orientation, 1))
        level = replace(_metadata(1).series[0].levels[0], planes=planes)
        metadata = TiffMetadata(ArtifactFile(_PATH), (TiffSeriesMetadata((level,)),), None)
        selected = select_level(metadata, None, 0)
        if orientation == 1:
            selected.require_top_left()
        else:
            with pytest.raises(ReaderFormatError, match=r"orientation.*4.*linked.tif.*IFD 3"):
                selected.require_top_left()
