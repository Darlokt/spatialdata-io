"""Unit tests for generic input orchestration."""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, cast, override

import pytest

from spatialdata_io import generic_to_zarr
from spatialdata_io.readers.generic import generic, geojson, image

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path
    from typing import Literal


def test_artifact_options_are_keyword_only() -> None:
    for entry in (generic, image, geojson, generic_to_zarr):
        parameters = inspect.signature(entry).parameters
        path, *options = parameters.values()
        assert path.name == "path"
        assert path.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in options)
        assert parameters["coordinate_system"].default is inspect.Parameter.empty


class TestGeneric:
    """Validate format routing and option ownership."""

    @pytest.mark.parametrize("coordinate_system", ["", " ", "\t\n"])
    def test_rejects_blank_frame_before_io(self, tmp_path: Path, coordinate_system: str) -> None:
        with pytest.raises(ValueError, match="coordinate_system"):
            generic(tmp_path / "missing.tif", data_axes="yx", coordinate_system=coordinate_system)

    def test_rejects_nonstring_frame_before_io(self, tmp_path: Path) -> None:
        with pytest.raises(TypeError, match="coordinate_system"):
            generic(tmp_path / "missing.tif", data_axes="yx", coordinate_system=cast("str", 1))

    @pytest.mark.parametrize("policy", ["drop", "raise"])
    def test_rejects_polygon_policy_for_images_before_io(
        self, tmp_path: Path, policy: Literal["drop", "raise"]
    ) -> None:
        with pytest.raises(ValueError, match="only applicable to GeoJSON"):
            generic(tmp_path / "missing.tif", coordinate_system="global", data_axes="yx", invalid_geometries=policy)

    def test_rejects_feature_ids_for_images_before_io(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="only applicable to GeoJSON"):
            generic(tmp_path / "missing.tif", coordinate_system="global", data_axes="yx", use_feature_ids=True)

    @pytest.mark.parametrize(
        ("data_axes", "tiff_series", "match"),
        [
            (None, 0, "data_axes must be provided"),
            ("yx", 1, "only select TIFF"),
        ],
    )
    def test_rejects_invalid_png_options(
        self,
        tmp_path: Path,
        data_axes: str | None,
        tiff_series: int,
        match: str,
    ) -> None:
        path = tmp_path / "image.png"
        path.touch()

        with pytest.raises(ValueError, match=match):
            generic(path, coordinate_system="global", data_axes=data_axes, tiff_series=tiff_series)

    @pytest.mark.parametrize(
        ("data_axes", "tiff_level"),
        [("yx", 0), (None, 1)],
    )
    def test_rejects_image_selection_for_geojson(
        self,
        tmp_path: Path,
        data_axes: str | None,
        tiff_level: int,
    ) -> None:
        path = tmp_path / "shapes.geojson"
        path.touch()

        with pytest.raises(ValueError, match="cannot be used with GeoJSON"):
            generic(path, coordinate_system="global", data_axes=data_axes, tiff_level=tiff_level)

    @pytest.mark.parametrize(("scale_factors", "chunks"), [((2,), None), ((), None), ("auto", 256)])
    def test_rejects_raster_options_for_geojson(
        self,
        tmp_path: Path,
        scale_factors: tuple[int, ...] | Literal["auto"],
        chunks: int | None,
    ) -> None:
        path = tmp_path / "shapes.geojson"
        path.touch()

        with pytest.raises(ValueError, match="scale_factors and chunks cannot be used with GeoJSON"):
            generic(path, coordinate_system="global", scale_factors=scale_factors, chunks=chunks)

    def test_geojson_rejects_raster_factors_without_iterating(self, tmp_path: Path) -> None:
        class UnreadFactors(list[int]):
            @override
            def __iter__(self) -> Iterator[int]:
                pytest.fail("GeoJSON must reject the sequence before reading its values")

        with pytest.raises(ValueError, match="scale_factors"):
            generic(tmp_path / "missing.geojson", coordinate_system="pixels", scale_factors=UnreadFactors())

    def test_rejects_unknown_suffix(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Unsupported image suffix"):
            generic(tmp_path / "image.bmp", coordinate_system="global", data_axes="yxc")

    @pytest.mark.parametrize("level", [False, 0.0])
    def test_rejects_invalid_neutral_tiff_level_for_geojson(self, tmp_path: Path, level: object) -> None:
        with pytest.raises(TypeError, match="tiff_level"):
            generic(tmp_path / "shapes.geojson", coordinate_system="global", tiff_level=cast("int", level))

    @pytest.mark.parametrize("factors", [0, "", False])
    def test_rejects_invalid_neutral_scale_factors_for_geojson(self, tmp_path: Path, factors: object) -> None:
        with pytest.raises(TypeError, match="scale_factors"):
            generic(
                tmp_path / "shapes.geojson", coordinate_system="global", scale_factors=cast("tuple[int, ...]", factors)
            )

    def test_direct_geojson_accepts_suffixless_input(self, tmp_path: Path) -> None:
        file = tmp_path / "annotations"
        file.write_text(
            '{"type":"FeatureCollection","features":[{"type":"Feature","properties":null,'
            '"geometry":{"type":"Polygon","coordinates":[[[0,0],[1,0],[0,1],[0,0]]]}}]}'
        )
        assert geojson(file, coordinate_system="pixel").index.tolist() == [0]
        with pytest.raises(ValueError, match="suffix"):
            generic(file, coordinate_system="global")
