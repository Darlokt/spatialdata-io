"""Exercise writer validation and read-only checks on real SpatialData stores."""

from __future__ import annotations

import errno
import json
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import zarr
from shapely.geometry import box
from spatialdata import SpatialData, read_zarr
from zarr.storage import LocalStore

from spatialdata_io import geojson
from spatialdata_io.converters.generic_to_zarr import generic_to_zarr
from spatialdata_io.readers._utils.errors import ReaderFormatError
from tests.integration.readers.generic._fixtures import write_geojson

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal

    from pytest_mock import MockerFixture


@pytest.mark.generic
class TestGenericToZarr:
    @pytest.mark.parametrize("coordinate_system", ["", " ", "\t\n", 1])
    def test_rejects_invalid_frame_before_reading_store_or_source(
        self, tmp_path: Path, coordinate_system: object
    ) -> None:
        output = tmp_path / "existing.zarr"
        output.mkdir()
        error = ValueError if isinstance(coordinate_system, str) else TypeError

        with pytest.raises(error, match="coordinate_system"):
            generic_to_zarr(
                tmp_path / "missing.geojson", output=output, coordinate_system=cast("str", coordinate_system)
            )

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
        self, tmp_path: Path, compressor: object, error: type[Exception]
    ) -> None:
        output = tmp_path / "existing.zarr"
        output.mkdir()

        with pytest.raises(error, match="raster_compressor"):
            generic_to_zarr(
                tmp_path / "image.png",
                output=output,
                coordinate_system="pixels",
                data_axes="yx",
                raster_compressor=cast("dict[Literal['lz4', 'zstd'], int]", compressor),
            )

    def test_rejects_writer_options_for_the_wrong_input_kind(self, tmp_path: Path) -> None:
        output = tmp_path / "output.zarr"

        with pytest.raises(ValueError, match="raster_compressor is only applicable to image inputs"):
            generic_to_zarr(
                tmp_path / "shapes.GEOJSON", output=output, coordinate_system="slide", raster_compressor={"zstd": 3}
            )
        with pytest.raises(ValueError, match="shapes_geometry_encoding is only applicable to GeoJSON inputs"):
            generic_to_zarr(
                tmp_path / "image.PNG",
                output=output,
                coordinate_system="slide",
                data_axes="yx",
                shapes_geometry_encoding="WKB",
            )

    @pytest.mark.parametrize("encoding", ["wkt", np.array(["WKB"])], ids=["unsupported", "non-string"])
    def test_rejects_invalid_geometry_encoding(self, tmp_path: Path, encoding: object) -> None:

        with pytest.raises(ValueError, match="shapes_geometry_encoding"):
            generic_to_zarr(
                tmp_path / "shapes.geojson",
                output=tmp_path / "output.zarr",
                coordinate_system="slide",
                shapes_geometry_encoding=cast("Literal['WKB', 'geoarrow']", encoding),
            )

    def test_rejects_an_invalid_element_name_before_reading_store_or_source(self, tmp_path: Path) -> None:
        output = tmp_path / "existing.zarr"
        output.mkdir()

        with pytest.raises(ValueError, match="name must be a valid SpatialData element name"):
            generic_to_zarr(tmp_path / "missing.geojson", output=output, coordinate_system="slide", name="two words")

    def test_write_mode_is_explicit(self, tmp_path: Path) -> None:
        source = tmp_path / "broken.geojson"
        source.touch()
        dest = tmp_path / "store"
        with pytest.raises(TypeError, match="append"):
            generic_to_zarr(source, output=dest, append=cast("bool", 1), coordinate_system="px")
        with pytest.raises(FileNotFoundError) as missing:
            generic_to_zarr(source, output=dest, append=True, coordinate_system="px")
        assert missing.value.filename == str(dest)
        dest.touch()
        with pytest.raises(NotADirectoryError):
            generic_to_zarr(source, output=dest, append=True, coordinate_system="px")
        with pytest.raises(FileExistsError):
            generic_to_zarr(source, output=dest, coordinate_system="px")

    @pytest.mark.parametrize(
        "kind", ["empty", "unrelated", "missing version", "unsupported", "unknown group", "array", "collision"]
    )
    def test_rejects_bad_destinations_without_changes(self, tmp_path: Path, kind: str) -> None:
        source = tmp_path / "broken.geojson"
        source.touch()
        dest = tmp_path / "store"
        dest.mkdir()
        if kind != "empty":
            with LocalStore(dest) as store:
                root = zarr.open_group(store, mode="w")
                if kind == "unrelated":
                    root.create_array("other", data=np.arange(3))
                else:
                    root.attrs["spatialdata_attrs"] = (
                        {} if kind == "missing version" else {"version": "9" if kind == "unsupported" else "0.2"}
                    )
                if kind == "unknown group":
                    root.create_group("unrelated")
                if kind == "array":
                    root.create_group("points").create_array("bad", data=np.arange(2))
                if kind == "collision":
                    root.create_group("labels/Name")
                    root.create_group("tables/name")
        before = _contents(dest)
        with pytest.raises(ReaderFormatError, match="append destination"):
            generic_to_zarr(source, output=dest, append=True, coordinate_system="px")
        assert _contents(dest) == before

    @pytest.mark.parametrize("consolidated", [True, False])
    def test_live_cross_kind_names_and_provenance(self, tmp_path: Path, *, consolidated: bool) -> None:
        path = write_geojson(tmp_path / "r.geojson", [box(0, 0, 1, 1)])
        output = tmp_path / "store.zarr"
        host = SpatialData(
            shapes={"Hidden": geojson(path, coordinate_system="pixels")},
            attrs={"spatialdata_io_reader": "external", "spatialdata_io_format_version": "vendor-1", "study": "test"},
        )
        host.write(output)
        metadata = output / "zarr.json"
        if not consolidated:
            root = json.loads(metadata.read_bytes())
            root.pop("consolidated_metadata")
            metadata.write_text(json.dumps(root))
        before = _contents(output)
        bad = tmp_path / "broken.tif"
        bad.touch()
        with pytest.raises(FileExistsError, match="hidden") as error:
            generic_to_zarr(bad, output=output, append=True, name="hidden", coordinate_system="px", data_axes="yx")
        assert error.value.errno == errno.EEXIST
        assert error.value.filename == str(output)
        assert before == _contents(output)
        generic_to_zarr(path, output=output, append=True, coordinate_system="pixels")
        result = read_zarr(output)
        assert set(result.shapes) == {"Hidden", "shapes"}
        assert result.attrs == host.attrs

    def test_stale_index_hides_a_real_cross_kind_collision(self, tmp_path: Path) -> None:
        path = write_geojson(tmp_path / "r.geojson", [box(0, 0, 1, 1)])
        output = tmp_path / "store.zarr"
        generic_to_zarr(path, output=output, coordinate_system="pixels")
        root = output / "zarr.json"
        stale = root.read_bytes()
        host = read_zarr(output)
        host.shapes["Hidden"] = host.shapes["shapes"].copy()
        host.write_element("Hidden")
        root.write_bytes(stale)
        before = _contents(output)
        bad = tmp_path / "broken.tif"
        bad.touch()
        for key in ("hidden", "unrelated"):
            with pytest.raises(ReaderFormatError, match="stale consolidated"):
                generic_to_zarr(bad, output=output, append=True, name=key, coordinate_system="px", data_axes="yx")
            assert before == _contents(output)

    def test_close_when_open_fails(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = tmp_path / "r.geojson"
        path.touch()
        store = LocalStore(tmp_path, read_only=True)
        mocker.patch("spatialdata_io.converters.generic_to_zarr.LocalStore", return_value=store)
        closed = mocker.spy(store, "close")
        mocker.patch("zarr.open_group", side_effect=OSError("disk unavailable"))
        with pytest.raises(OSError, match="disk unavailable"):
            generic_to_zarr(path, output=tmp_path, append=True, coordinate_system="px")
        closed.assert_called_once_with()


def _contents(path: Path) -> dict[Path, bytes]:
    return {f: f.read_bytes() for f in path.rglob("*") if f.is_file()}
