"""Validate Generic conversion options before filesystem access."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import pytest

from spatialdata_io.converters.generic_to_zarr import generic_to_zarr

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal

    from pytest_mock import MockerFixture


@pytest.mark.generic
class TestGenericToZarr:
    @pytest.mark.parametrize("coordinate_system", ["", " ", "\t\n", 1])
    def test_rejects_invalid_frame_before_reading_store_or_source(
        self, tmp_path: Path, mocker: MockerFixture, coordinate_system: object
    ) -> None:
        output = tmp_path / "existing.zarr"
        output.mkdir()
        read = mocker.patch("spatialdata_io.converters.generic_to_zarr.SpatialData.read")
        parse = mocker.patch("spatialdata_io.converters.generic_to_zarr.generic")
        error = ValueError if isinstance(coordinate_system, str) else TypeError

        with pytest.raises(error, match="coordinate_system"):
            generic_to_zarr(tmp_path / "missing.geojson", output, coordinate_system=cast("str", coordinate_system))

        read.assert_not_called()
        parse.assert_not_called()

    @pytest.mark.parametrize(
        ("compressor", "error"),
        [
            ("zstd", TypeError),
            ({}, ValueError),
            ({"lz4": 3, "zstd": 5}, ValueError),
            ({"gzip": 3}, ValueError),
            ({"zstd": 10}, ValueError),
            ({"zstd": True}, ValueError),
        ],
    )
    def test_rejects_invalid_compressors_before_reading_the_destination(
        self, tmp_path: Path, mocker: MockerFixture, compressor: object, error: type[Exception]
    ) -> None:
        output = tmp_path / "existing.zarr"
        output.mkdir()
        read = mocker.patch("spatialdata_io.converters.generic_to_zarr.SpatialData.read")

        with pytest.raises(error, match="raster_compressor"):
            generic_to_zarr(
                tmp_path / "image.png", output, raster_compressor=cast("dict[Literal['lz4', 'zstd'], int]", compressor)
            )

        read.assert_not_called()

    def test_rejects_writer_options_for_the_wrong_input_kind(self, tmp_path: Path, mocker: MockerFixture) -> None:
        parse = mocker.patch("spatialdata_io.converters.generic_to_zarr.generic")
        output = tmp_path / "output.zarr"

        with pytest.raises(ValueError, match="raster_compressor is only applicable to image inputs"):
            generic_to_zarr(tmp_path / "shapes.GEOJSON", output, raster_compressor={"zstd": 3})
        with pytest.raises(ValueError, match="shapes_geometry_encoding is only applicable to GeoJSON inputs"):
            generic_to_zarr(tmp_path / "image.PNG", output, shapes_geometry_encoding="WKB")

        parse.assert_not_called()

    @pytest.mark.parametrize("encoding", ["wkt", np.array(["WKB"])], ids=["unsupported", "non-string"])
    def test_rejects_invalid_geometry_encoding(self, tmp_path: Path, mocker: MockerFixture, encoding: object) -> None:
        parse = mocker.patch("spatialdata_io.converters.generic_to_zarr.generic")

        with pytest.raises(ValueError, match="shapes_geometry_encoding"):
            generic_to_zarr(
                tmp_path / "shapes.geojson",
                tmp_path / "output.zarr",
                shapes_geometry_encoding=cast("Literal['WKB', 'geoarrow']", encoding),
            )

        parse.assert_not_called()

    def test_rejects_an_invalid_element_name_before_reading_store_or_source(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        output = tmp_path / "existing.zarr"
        output.mkdir()
        read = mocker.patch("spatialdata_io.converters.generic_to_zarr.SpatialData.read")
        parse = mocker.patch("spatialdata_io.converters.generic_to_zarr.generic")

        with pytest.raises(ValueError, match="name must be a valid SpatialData element name"):
            generic_to_zarr(tmp_path / "missing.geojson", output, name="two words")

        read.assert_not_called()
        parse.assert_not_called()
