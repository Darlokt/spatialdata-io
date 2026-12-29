"""Tests for caller axis validation and explicit lazy raster-axis normalization."""

from __future__ import annotations

from pathlib import Path

import dask.array as da
import numpy as np
import pytest
from dask import delayed
from dask.callbacks import Callback

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.image.axes import normalize_raster_axes, normalize_yx_plane, validate_data_axes
from spatialdata_io.readers._utils.image.raster import LazyRaster
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


class TestValidateDataAxes:
    """Accept one string of distinct axis letters, with S and C both meaning channels."""

    @pytest.mark.parametrize(
        ("data_axes", "expected"),
        [(None, None), ("CYX", "cyx"), ("yxs", "yxs"), ("Cyx", "cyx"), ("XY", "xy"), ("ZCYX", "zcyx"), ("SYX", "syx")],
    )
    def test_returns_lowercase_axes(self, data_axes: str | None, expected: str | None) -> None:
        assert validate_data_axes(data_axes) == expected

    @pytest.mark.parametrize("data_axes", [("C", "Y", "X"), ["C", "Y", "X"], b"CYX", 3])
    def test_rejects_non_strings(self, data_axes: object) -> None:
        with pytest.raises(TypeError, match="data_axes"):
            validate_data_axes(data_axes)

    @pytest.mark.parametrize(
        "data_axes",
        # Repeated, S beside C, without X or Y, digits, non-ASCII (including the
        # Kelvin sign, which lowercases to ASCII "k"), empty, separators.
        ["YYX", "yYx", "CSYX", "ZY", "CX", "C1YX", "ÄYX", "\u212aYX", "", "C Y X", "C,Y,X"],
    )
    def test_rejects_invalid_letters(self, data_axes: str) -> None:
        with pytest.raises(ValueError, match="data_axes"):
            validate_data_axes(data_axes)


class TestNormalizeRasterAxes:
    """Validate the complete public axis-normalization contract."""

    def test_transposes_case_insensitive_axes_lazily(self) -> None:
        source = np.arange(2 * 3 * 5).reshape(2, 3, 5)
        data = da.from_array(source, chunks=(1, 2, 3))

        result = normalize_raster_axes(data, ("C", "Y", "X"), target_axes=("x", "c", "y"))

        assert result.shape == (5, 2, 3)
        np.testing.assert_array_equal(result.compute(), source.transpose(2, 0, 1))

    def test_drops_singleton_axes_absent_from_target(self) -> None:
        source = np.arange(3 * 4).reshape(1, 3, 1, 4)
        data = da.from_array(source, chunks=(1, 3, 1, 4))

        result = normalize_raster_axes(data, ("t", "y", "Z", "x"), target_axes=("y", "x"))

        assert result.shape == (3, 4)
        np.testing.assert_array_equal(result.compute(), source[0, :, 0, :])

    def test_adds_only_explicit_missing_singleton_axes(self) -> None:
        source = np.arange(12).reshape(3, 4)
        data = da.from_array(source, chunks=(2, 2))

        result = normalize_raster_axes(
            data,
            ("y", "x"),
            target_axes=("c", "y", "x"),
            add_missing={"c"},
        )

        assert result.shape == (1, 3, 4)
        np.testing.assert_array_equal(result.compute(), source[None])

    def test_inserts_volume_axes_while_dropping_and_reordering_source_axes(self) -> None:
        source = np.arange(35, dtype=np.uint16).reshape(5, 1, 7)
        data = da.from_array(source, chunks=(3, 1, 4))

        result = normalize_raster_axes(data, "XTY", target_axes=("c", "z", "y", "x"), add_missing={"z", "c"})

        assert result.chunks == ((1,), (1,), (4, 3), (3, 2))
        np.testing.assert_array_equal(result.compute(), source[:, 0, :].T[None, None], strict=True)

    def test_does_not_execute_source_task(self) -> None:
        @delayed
        def fail_if_computed() -> np.ndarray:
            message = "axis normalization computed pixels"
            raise AssertionError(message)

        data = da.from_delayed(fail_if_computed(), shape=(3, 4), dtype=np.uint8)

        result = normalize_raster_axes(
            data,
            ("y", "x"),
            target_axes=("c", "y", "x"),
            add_missing={"c"},
        )

        assert result.shape == (1, 3, 4)

    @pytest.mark.parametrize(
        ("source_axes", "target_axes", "add_missing", "match"),
        [
            (("y",), ("y", "x"), (), "rank"),
            (("y", "y"), ("y", "x"), (), "duplicate"),
            (("c", "y"), ("c", "y"), (), "source axes must contain 'x' and 'y'"),
            (("t", "y", "x"), ("y", "x"), (), r"Axis 't' has length 2 and is absent from target_axes"),
            (("y", "x"), ("c", "y", "x"), (), "add_missing"),
            (("yy", "x"), ("y", "x"), (), "single alphabetic"),
        ],
    )
    def test_rejects_ambiguous_or_invalid_axes(
        self,
        source_axes: tuple[str, ...],
        target_axes: tuple[str, ...],
        add_missing: tuple[str, ...],
        match: str,
    ) -> None:
        shape = (2, 3) if match == "rank" else (2,) * len(source_axes)
        data = da.zeros(shape, chunks=shape)

        with pytest.raises(ValueError, match=match):
            normalize_raster_axes(data, source_axes, target_axes=target_axes, add_missing=add_missing)


class TestNormalizeYxPlane:
    def test_only_drops_nonspatial_singletons_and_preserves_chunks(self) -> None:
        pixels = np.arange(7, dtype=np.uint16).reshape(1, 7, 1, 1)
        raster = LazyRaster(da.from_array(pixels, chunks=(1, 3, 1, 1)), tuple("TXyC"), ArtifactFile(Path("plane.tif")))
        tasks: list[object] = []
        with Callback(pretask=lambda key, *_: tasks.append(key)):
            plane = normalize_yx_plane(raster)

        assert not tasks
        assert plane.chunks == ((1,), (3, 3, 1))
        np.testing.assert_array_equal(plane.compute(), pixels[0, :, :, 0].T, strict=True)

    @pytest.mark.parametrize("axes", ["ZYX", "YXS", "CYX", "TYC"])
    def test_incompatible_declared_axes(self, axes: str) -> None:
        raster = LazyRaster(da.zeros((2, 3, 4)), tuple(axes), ArtifactFile(Path("mask.tif")))

        with pytest.raises(ReaderFormatError, match="one YX plane") as error:
            normalize_yx_plane(raster)
        assert isinstance(error.value.__cause__, ValueError)
        assert str(error.value.__cause__) in str(error.value)
