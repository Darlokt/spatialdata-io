"""NGFF registration and failures at the Pyxa mosaic metadata boundary."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest

from spatialdata_io.experimental.pyxa._layout import MosaicSource
from spatialdata_io.experimental.pyxa._metadata import inspect_mosaic
from spatialdata_io.experimental.pyxa._transforms import mosaic_transform
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactDirectory, ArtifactFile, DatasetRoot
from tests.integration.experimental.pyxa._fixtures import write_mosaic

if TYPE_CHECKING:
    from collections.abc import Callable

    from pytest_mock import MockerFixture


@pytest.fixture
def store(tmp_path: Path) -> Path:
    path = tmp_path / "mosaic.ome.zarr"
    write_mosaic(path)
    return path


class TestInspectMosaic:
    @pytest.mark.parametrize("key", ["zarr.json", "scale0/image/zarr.json"])
    def test_directory_metadata_limit_per_file(self, store: Path, key: str) -> None:
        source = MosaicSource(DatasetRoot(ArtifactDirectory(store), "strict"), image_level=0, label_level=None)
        path = store / key
        data = path.read_bytes().ljust(1024**2)
        path.write_bytes(data)
        assert inspect_mosaic(source).image is not None
        path.write_bytes(data + b" ")
        with pytest.raises(ReaderFormatError, match="oversized") as raised:
            inspect_mosaic(source)
        assert any(str(path) in note for note in raised.value.__notes__)

    def test_selects_the_stored_grid_including_independent_origins(self, store: Path) -> None:
        with pytest.warns(UserWarning, match="pyxa.*z, y, x.*Assuming micrometres"):
            grids = inspect_mosaic(
                MosaicSource(DatasetRoot(ArtifactDirectory(store), "strict"), image_level=1, label_level=None)
            )
        grid = grids.image
        assert grid is not None
        assert grids.labels is None
        assert grid.shape == (3, 3, 4)
        assert grid.spacing == (2.0, 1.0, 1.0)
        assert grid.origin == (-0.25, 0.25, 0.75)
        assert grid.array.chunks == (1, 1, 2, 2, 2)
        assert grid.array.key == "scale1/image"
        matrix = mosaic_transform(grid).to_affine_matrix(("z", "y", "x"), ("z", "y", "x"))
        np.testing.assert_array_equal(matrix @ [2.5, 1.5, 3.5, 1], [3.75, 1.25, 3.75, 1])

    @pytest.mark.parametrize("encoding", ["directory", "zip"])
    @pytest.mark.parametrize("levels", [(None, 1, [1]), (0, 0, [0]), (1, 0, [1, 0])])
    def test_only_reads_each_selected_header_once(
        self,
        store: Path,
        mocker: MockerFixture,
        encoding: Literal["directory", "zip"],
        levels: tuple[int | None, int, list[int]],
    ) -> None:
        image_level, label_level, expected_arrays = levels
        path: DatasetRoot | ArtifactFile
        if encoding == "zip":
            path = ArtifactFile(store.with_suffix(".zip"))
            with ZipFile(path, "w") as archive:
                for file in sorted(store.rglob("*")):
                    if file.is_file():
                        archive.write(file, file.relative_to(store.parent))
        else:
            path = DatasetRoot(ArtifactDirectory(store), "strict")
        opened = mocker.spy(Path, "open")
        zip_reads = mocker.spy(ZipFile, "read")
        selected = MosaicSource(path, image_level=image_level, label_level=label_level)

        grids = inspect_mosaic(selected)

        expected = ["zarr.json", *(f"scale{index}/image/zarr.json" for index in expected_arrays)]
        if encoding == "zip":
            assert [call.args[1] for call in zip_reads.call_args_list] == [f"{store.name}/{key}" for key in expected]
        else:
            assert [call.args[0].relative_to(store).as_posix() for call in opened.call_args_list] == expected
        assert grids.labels is not None
        assert grids.labels.array.key.endswith(f"scale{label_level}/image")
        if image_level is None:
            assert grids.image is None
        elif image_level == label_level:
            assert grids.image is grids.labels
        else:
            assert grids.image is not None
            assert grids.image.array.key.endswith(f"scale{image_level}/image")
            assert grids.image.shape == (3, 3, 4)
            assert grids.labels.shape == (5, 5, 7)
            assert grids.image.origin != grids.labels.origin

    def test_distinct_levels_cannot_register_the_same_array_twice(self, store: Path) -> None:
        file = store / "zarr.json"
        group = json.loads(file.read_text())
        first, second = group["attributes"]["ome"]["multiscales"][0]["datasets"]
        second["path"] = first["path"]
        file.write_text(json.dumps(group))
        with pytest.raises(ReaderFormatError, match=r"distinct.*scale0/image"):
            inspect_mosaic(MosaicSource(DatasetRoot.open(store, path_policy="strict"), 0, 1))

    @pytest.mark.parametrize("index", [0, 1])
    def test_ambiguous_transform_vector(self, store: Path, index: int) -> None:
        file = store / "zarr.json"
        group = json.loads(file.read_text())
        level = group["attributes"]["ome"]["multiscales"][0]["datasets"][0]
        level["coordinateTransformations"][index]["path"] = "other"
        file.write_text(json.dumps(group))
        with pytest.raises(ReaderFormatError, match="scale then translation"):
            inspect_mosaic(MosaicSource(DatasetRoot.open(store, path_policy="strict"), None, 0))

    def test_distinguishes_the_missing_label_level(self, store: Path) -> None:
        source = MosaicSource(DatasetRoot(ArtifactDirectory(store), "strict"), image_level=0, label_level=3)
        with pytest.raises(ReaderFormatError, match="label_level 3"):
            inspect_mosaic(source)

    @pytest.mark.parametrize(
        ("unit", "spacing", "origin", "needle"),
        [
            ("nm", 1, 0, "NGFF 0.5 spatial unit"),
            (None, 1, 0, "NGFF 0.5 spatial unit"),
            ("nanometer", 5e-324, 0, "representable"),
            ("meter", 1, -1e305, "representable"),
        ],
    )
    def test_invalid_spatial_lengths(
        self, store: Path, unit: str | None, spacing: float, origin: float, needle: str
    ) -> None:
        file = store / "zarr.json"
        group = json.loads(file.read_text())
        mosaic = group["attributes"]["ome"]["multiscales"][0]
        mosaic["axes"][2]["unit"] = unit
        scale, translation = mosaic["datasets"][0]["coordinateTransformations"]
        scale["scale"][2] = spacing
        translation["translation"][2] = origin
        file.write_text(json.dumps(group))
        with pytest.raises(ReaderFormatError, match=needle):
            inspect_mosaic(
                MosaicSource(DatasetRoot(ArtifactDirectory(store), "strict"), image_level=None, label_level=0)
            )

    @pytest.mark.parametrize(
        ("selection", "needle"),
        [
            ("negative_scale", "TCZYX numeric"),
            ("invalid_transform", "scale then translation"),
            ("multi_transform", "additional multiscale"),
            ("escaping_key", "relative array key"),
            ("axis", "t,c,z,y,x"),
            ("missing_axis", "t,c,z,y,x"),
            ("no_image", "missing level"),
            ("wrong_profile", "NGFF 0.5"),
            ("multi_record", "one multiscale record"),
            ("overflow", "finite physical"),
        ],
    )
    def test_rejects_bad_registration(self, store: Path, selection: str, needle: str) -> None:
        file = store / "zarr.json"
        group = json.loads(file.read_text())
        profile = group["attributes"]["ome"]
        ms = profile["multiscales"][0]
        level = ms["datasets"][0]
        if selection == "negative_scale":
            level["coordinateTransformations"][0]["scale"][3] = -1
        elif selection == "invalid_transform":
            level["coordinateTransformations"].reverse()
        elif selection == "multi_transform":
            ms["coordinateTransformations"] = [{"type": "identity"}]
        elif selection == "escaping_key":
            level["path"] = "../foreign"
        elif selection == "axis":
            ms["axes"][3]["name"] = "x"
        elif selection == "missing_axis":
            ms["axes"].pop()
        elif selection == "no_image":
            ms["datasets"] = []
        elif selection == "multi_record":
            profile["multiscales"].append(ms)
        elif selection == "overflow":
            level["coordinateTransformations"][0]["scale"][-1] = 1e308
        else:
            profile["version"] = "0.4"
        file.write_text(json.dumps(group))
        with pytest.raises(ReaderFormatError, match=needle):
            inspect_mosaic(
                MosaicSource(DatasetRoot(ArtifactDirectory(store), "strict"), image_level=0, label_level=None)
            )

    @pytest.mark.parametrize(
        ("datasets", "needle"),
        [(None, "a list of native mosaic levels"), (["scale0/image"], "scale then translation")],
    )
    def test_bad_level_structure(self, store: Path, datasets: object, needle: str) -> None:
        file = store / "zarr.json"
        group = json.loads(file.read_text())
        group["attributes"]["ome"]["multiscales"][0]["datasets"] = datasets
        file.write_text(json.dumps(group))
        with pytest.raises(ReaderFormatError, match=needle):
            inspect_mosaic(
                MosaicSource(DatasetRoot(ArtifactDirectory(store), "strict"), label_level=0, image_level=None)
            )

    @pytest.mark.parametrize(
        ("omero", "expected"),
        [
            (None, "unique nonempty OMERO channel labels"),
            ({"channels": []}, "unique nonempty OMERO channel labels"),
            ({"channels": [{"label": "  "}]}, "unique nonempty OMERO channel labels"),
            ({"channels": [{"label": "DAPI\x00"}]}, "unique nonempty OMERO channel labels"),
            ({"channels": [{"label": 7}]}, "unique nonempty OMERO channel labels"),
            ({"channels": [{"label": "DAPI"}] * 2}, "unique nonempty OMERO channel labels"),
            ({"channels": [{"label": "DAPI"}, {"label": "Cy3"}]}, "1 OMERO channel labels"),
        ],
    )
    def test_only_selected_images_require_matching_channel_names(
        self, store: Path, omero: object, expected: str
    ) -> None:
        file = store / "zarr.json"
        group = json.loads(file.read_text())
        group["attributes"]["ome"]["omero"] = omero
        file.write_text(json.dumps(group))
        root = ArtifactDirectory(store)
        with pytest.raises(ReaderFormatError, match=expected):
            inspect_mosaic(MosaicSource(DatasetRoot(root, "strict"), image_level=0, label_level=None))
        grid = inspect_mosaic(MosaicSource(DatasetRoot(root, "strict"), label_level=0, image_level=None)).labels
        assert grid is not None
        assert grid.channels == ()
        assert grid.shape == (5, 5, 7)

    @pytest.mark.parametrize(
        ("field", "value", "needle"),
        [
            ("shape", [True, 1, 1, 1, 1], "singleton time"),
            ("shape", [2, 1, 1, 1, 1], "singleton time"),
            ("dimension_names", list("tcxyz"), "TCZYX dimension_names"),
            ("node_type", "group", "regular Zarr"),
        ],
    )
    def test_bad_array_header(self, store: Path, field: str, value: object, needle: str) -> None:
        file = store / "scale0/image/zarr.json"
        array = json.loads(file.read_text())
        array[field] = value
        file.write_text(json.dumps(array))
        with pytest.raises(ReaderFormatError, match=needle):
            inspect_mosaic(
                MosaicSource(DatasetRoot(ArtifactDirectory(store), "strict"), image_level=0, label_level=None)
            )

    def test_only_selected_images_require_unsigned_integer_samples(self, tmp_path: Path) -> None:
        path = tmp_path / "mosaic.ome.zarr"
        write_mosaic(path, dtype=np.float32)
        root = ArtifactDirectory(path)
        with pytest.raises(ReaderFormatError, match=r"unsigned integer mosaic intensities.*float32"):
            inspect_mosaic(MosaicSource(DatasetRoot(root, "strict"), image_level=0, label_level=None))
        grid = inspect_mosaic(MosaicSource(DatasetRoot(root, "strict"), label_level=0, image_level=None)).labels
        assert grid is not None
        assert grid.shape == (5, 5, 7)
        assert grid.array.dtype == np.dtype(np.float32)

    @pytest.mark.parametrize("raw", [b"\xff", b" " * (1024 * 1024 + 1)])
    def test_invalid_metadata_bytes(self, store: Path, raw: bytes) -> None:
        (store / "zarr.json").write_bytes(raw)
        with pytest.raises(ReaderFormatError):
            inspect_mosaic(
                MosaicSource(DatasetRoot(ArtifactDirectory(store), "strict"), image_level=0, label_level=None)
            )

    def test_archive_root_and_incompatible_packaging(self, store: Path, tmp_path: Path) -> None:
        archive_path = tmp_path / "export.zip"
        selected = MosaicSource(ArtifactFile(archive_path), image_level=0, label_level=None)
        with ZipFile(archive_path, "w") as archive:
            for file in sorted(store.rglob("*")):
                if file.is_file():
                    archive.write(file, file.relative_to(store))
        image = inspect_mosaic(selected).image
        assert image is not None
        assert image.shape == (5, 5, 7)
        with ZipFile(archive_path, "w") as archive:
            archive.write(store / "zarr.json", "zarr.json")
        with pytest.raises(ReaderFormatError, match="selected array"):
            inspect_mosaic(selected)
        with ZipFile(archive_path, "a") as archive:
            archive.write(store / "scale0/image/zarr.json", "scale0/image/zarr.json", compress_type=ZIP_DEFLATED)
        with pytest.raises(ReaderFormatError, match="stored and unencrypted"):
            inspect_mosaic(selected)
        with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
            archive.write(store / "zarr.json", "zarr.json")
        with pytest.raises(ReaderFormatError, match="unencrypted group metadata"):
            inspect_mosaic(selected)
        with ZipFile(archive_path, "w") as archive:
            archive.writestr("zarr.json", b" " * (1024 * 1024 + 1))
        with pytest.raises(ReaderFormatError, match="oversized ZIP member"):
            inspect_mosaic(selected)
        archive_path.write_bytes(b"bad")
        with pytest.raises(ReaderFormatError, match="readable mosaic ZIP"):
            inspect_mosaic(selected)

    def test_zip_wrapper_is_selected_by_structure(self, store: Path, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "wrapped.zip")
        prefix = "__sample.ome.zarr"
        with ZipFile(path, "w") as archive:
            for key in ("zarr.json", "scale0/image/zarr.json"):
                archive.write(store / key, f"{prefix}/{key}")
            archive.writestr(f"__MACOSX/{prefix}/._zarr.json", b"unrelated")
        grid = inspect_mosaic(MosaicSource(path, None, 0)).labels
        assert grid is not None
        assert grid.array.key == f"{prefix}/scale0/image"
        with ZipFile(path, "a") as archive:
            archive.write(store / "zarr.json", "zarr.json")
        with pytest.raises(ReaderFormatError, match="one root"):
            inspect_mosaic(MosaicSource(path, None, 0))

    def test_malformed_zip_header_reports_the_member_and_store(self, store: Path, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "export.zip")
        with ZipFile(path, "w") as archive:
            archive.write(store / "zarr.json", "zarr.json")
            archive.writestr("scale0/image/zarr.json", b"{")
        with pytest.raises(ReaderFormatError, match="JSON") as error:
            inspect_mosaic(MosaicSource(path, 0, None))
        assert any("scale0/image/zarr.json" in note for note in error.value.__notes__)
        assert any(str(path) in note for note in error.value.__notes__)

    def test_disappearing_archive_keeps_path_error(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "gone.zip")
        with pytest.raises(FileNotFoundError) as error:
            inspect_mosaic(MosaicSource(path, None, 0))
        assert error.value.filename == str(path)
        assert any("mosaic" in note for note in error.value.__notes__)

    def test_selected_array_metadata_is_contained(self, store: Path, link_outside_root: Callable[[Path], Path]) -> None:
        link_outside_root(store / "scale0" / "image" / "zarr.json")
        with pytest.raises(ReaderFormatError, match="outside"):
            inspect_mosaic(
                MosaicSource(DatasetRoot(ArtifactDirectory(store), "strict"), image_level=0, label_level=None)
            )
        grid = inspect_mosaic(
            MosaicSource(DatasetRoot(ArtifactDirectory(store), "relaxed"), image_level=0, label_level=None)
        ).image
        assert grid is not None
        assert grid.shape == (5, 5, 7)

    def test_stored_headers_and_compressed_pixels(self, store: Path, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "mixed.zip")
        with ZipFile(path, "w") as archive:
            for file in store.rglob("*"):
                if file.is_file():
                    archive.write(
                        file, file.relative_to(store), compress_type=None if file.name == "zarr.json" else ZIP_DEFLATED
                    )
        labels = inspect_mosaic(MosaicSource(path, None, 0)).labels
        assert labels is not None
        assert labels.shape == (5, 5, 7)
        with pytest.raises(ReaderFormatError, match="stored and unencrypted"):
            inspect_mosaic(MosaicSource(path, 0, None))
