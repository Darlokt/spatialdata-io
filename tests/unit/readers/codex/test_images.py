"""CODEX stitched-image options, axes, channels, pyramids and laziness."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import tifffile
from spatialdata.transformations import BaseTransformation, Identity, get_transformation
from xarray import DataArray

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.codex import codex
from tests._assertions import json_object, json_records
from tests.integration.readers.codex._fixtures import write_uploader_montage

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


class TestReadImage:
    """Keep explicit channel semantics, TIFF axes, and small images lazy."""

    @pytest.mark.parametrize(("dtype", "shape"), [("uint16", (2, 16, 20)), ("uint8", (16, 20)), ("uint16", (18, 20))])
    def test_marker_planes_have_one_plane_and_a_common_shape_and_dtype(
        self, tmp_path: Path, dtype: str, shape: tuple[int, ...]
    ) -> None:
        first = ArtifactFile(tmp_path / "reg001_cyc001_ch001_A.tif")
        second = ArtifactFile(tmp_path / "reg001_cyc001_ch002_B.tif")
        tifffile.imwrite(first, np.zeros((16, 20), dtype=np.uint16))
        tifffile.imwrite(
            second,
            np.zeros(shape, dtype=dtype),
            photometric="minisblack",
            metadata={
                "axes": "CYX" if len(shape) == 3 else "YX",
            },
        )

        with pytest.raises(ReaderFormatError, match="one plane per marker, all sharing"):
            codex(tmp_path, elements=("fullres_image",))
        tifffile.imwrite(tmp_path / "mask.tif", np.ones((16, 20), np.uint8))
        with pytest.raises(ReaderFormatError, match="one plane per marker"):
            codex(tmp_path, elements=("cell_labels",), label_files={"reg001": "mask.tif"})

    def test_marker_calibration_agrees_across_planes_and_mask_reference(self, tmp_path: Path) -> None:
        pixels = np.zeros((16, 20), np.uint16)
        first = tmp_path / "reg001_cyc001_ch001_A.tif"
        second = tmp_path / "reg001_cyc001_ch002_B.tif"
        tifffile.imwrite(first, pixels, ome=True, metadata={"PhysicalSizeX": 0.5, "PhysicalSizeY": 0.75})
        tifffile.imwrite(second, pixels)
        tifffile.imwrite(tmp_path / "mask.tif", pixels)
        image = codex(tmp_path).images["reg001_fullres_image"]
        labels = codex(tmp_path, elements=("cell_labels",), label_files={"reg001": "mask.tif"})
        for element in (image, labels.labels["reg001_cell_labels"]):
            transform = get_transformation(element, "global")
            assert isinstance(transform, BaseTransformation)
            np.testing.assert_array_equal(transform.to_affine_matrix(("x", "y"), ("x", "y")), np.diag([0.5, 0.75, 1]))
        tifffile.imwrite(second, pixels, ome=True, metadata={"PhysicalSizeX": 0.5, "PhysicalSizeY": 1.0})
        with pytest.raises(ReaderFormatError, match="pixel size"):
            codex(tmp_path, elements=("cell_labels",), label_files={"reg001": "mask.tif"})

    def test_montage_generates_names_in_output_order(self, tmp_path: Path) -> None:
        path, pixels = write_uploader_montage(tmp_path, "reg001")
        result = codex(path, data_axes="CTYX")
        image = result.images["reg001_fullres_image"]
        channels = json_records(
            json_object(result.attrs, "spatialdata_io", "elements", "reg001_fullres_image")["channels"]
        )
        assert channels[2] == {"name": "cyc002_ch001", "cycle": 2, "channel": 1}
        assert isinstance(image, DataArray)
        assert image.c.values.tolist() == [
            "cyc001_ch001",
            "cyc001_ch002",
            "cyc002_ch001",
            "cyc002_ch002",
            "cyc003_ch001",
            "cyc003_ch002",
        ]
        np.testing.assert_array_equal(image.data.compute(), pixels[[0, 3, 1, 4, 2, 5]])

    @pytest.mark.parametrize(
        ("data", "match"),
        [
            pytest.param(b"A\nB\nC\nD\n \nF", "nonblank", id="blank"),
            pytest.param(b"A\vB\nC\nD\nE\nF\n", "portable", id="vertical-tab"),
            pytest.param(b"A\t\nB\nC\nD\nE\nF\n", "portable", id="trailing-tab"),
            pytest.param(b"A\x00B", "portable", id="nul"),
            pytest.param(b"/private/host", "portable", id="path"),
            pytest.param(b"\xff", "UTF-8 or BOM-marked", id="invalid-encoding"),
            pytest.param(b"x" * (1024**2 + 1), "at most 1 MiB", id="bounded-read"),
        ],
    )
    def test_invalid_montage_sidecar(self, tmp_path: Path, data: bytes, match: str) -> None:
        path, _ = write_uploader_montage(tmp_path, "reg001")
        sidecar = ArtifactFile(path.parent / "channelNames.txt")
        sidecar.write_bytes(data)
        with pytest.raises(ReaderFormatError, match=match) as error:
            codex(path)
        assert any(str(sidecar) in note for note in error.value.__notes__)

    def test_unsafe_embedded_label_cannot_be_replaced_by_a_sidecar(self, tmp_path: Path) -> None:
        path, _ = write_uploader_montage(tmp_path, "reg001", labels=["../private", *"BCDEF"])
        (tmp_path / "channelNames.txt").write_text("A\nB\nC\nD\nE\nF\n")
        with pytest.raises(ReaderFormatError, match="portable") as error:
            codex(path)
        assert any(str(path) in note for note in error.value.__notes__)

    def test_shared_channel_count_must_match_each_montage(self, tmp_path: Path) -> None:
        first, _ = write_uploader_montage(tmp_path, "reg001")
        second = first.with_name("reg002_montage.tif")
        tifffile.imwrite(second, np.zeros((2, 16, 20), np.uint16), imagej=True, metadata={"axes": "CYX"})
        sidecar = tmp_path / "channelNames.txt"
        sidecar.write_text("A\nB\nC\nD\nE\nF\n")

        with pytest.raises(ReaderFormatError, match="2 channel names") as error:
            codex(tmp_path)
        assert second.name in str(error.value)
        assert any(str(sidecar) in note for note in error.value.__notes__)

    @pytest.mark.parametrize(("axes", "embedded"), [("CTYX", True), ("CTYX", False), ("STYX", False), ("TSYX", False)])
    def test_montage_plane_order(self, tmp_path: Path, axes: str, *, embedded: bool) -> None:
        labels: list[str] = list("ABCDEF")
        incomplete = ["a", "", "c", "d", "e", "f"]
        path, source = write_uploader_montage(tmp_path, "reg001", labels=labels if embedded else incomplete)
        sidecar = path.parent / "channelNames.txt"
        if embedded:
            sidecar.symlink_to(tmp_path / "missing")
        else:
            sidecar.write_text("\n".join(labels), encoding="utf-16")
        (tmp_path / "channelNames.txt").write_text("wrong")
        image = codex(tmp_path, data_axes=axes).images["reg001_fullres_image"]
        assert isinstance(image, DataArray)
        order = [0, 3, 1, 4, 2, 5] if axes != "TSYX" else list(range(6))
        assert image.c.values.tolist() == [labels[j] for j in order]
        np.testing.assert_array_equal(image.data.compute(), source[order])

    def test_reference_grid_skips_intensity_graph(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = tmp_path / "image.tif"
        tifffile.imwrite(path, np.zeros((18, 24, 3), np.uint8), photometric="rgb")
        tifffile.imwrite(tmp_path / "mask.tif", np.ones((24, 18), np.uint8))
        image = codex(path, data_axes="XYS").images["fullres_image"]
        assert image.shape == (3, 24, 18)
        mocker.patch("spatialdata_io.readers.codex._images.read_tiff", side_effect=AssertionError("intensity graph"))
        result = codex(path, elements=("cell_labels",), label_files={"flat": "mask.tif"}, data_axes="XYS")
        assert result.labels["cell_labels"].shape == image.shape[1:]
        assert not result.images
        with pytest.raises(ValueError, match="rank"):
            codex(path, elements=("cell_labels",), label_files={"flat": "mask.tif"}, data_axes="XY")

    def test_mask_only_skips_montage_labels(self, tmp_path: Path) -> None:
        montage, _ = write_uploader_montage(tmp_path, "reg001")
        (montage.parent / "channelNames.txt").symlink_to(tmp_path / "missing")
        tifffile.imwrite(montage.parent / "mask.tif", np.ones((16, 20), np.uint8))
        result = codex(montage, elements=("cell_labels",), label_files={"reg001": "mask.tif"})
        assert result.labels["reg001_cell_labels"].shape == (16, 20)
        assert not result.images

    @pytest.mark.parametrize("same_size", [True, False])
    def test_orientation_of_selected_grid(self, tmp_path: Path, *, same_size: bool) -> None:
        path = tmp_path / "image.tif"
        plane = np.zeros((16, 20), np.uint16)
        with tifffile.TiffWriter(path) as output:
            output.write(plane, metadata={"axes": "YX"})
            output.write(
                plane if same_size else plane[:8], metadata={"axes": "YX"}, extratags=[(274, "H", 1, 3, False)]
            )
        tifffile.imwrite(tmp_path / "mask.tif", plane)
        if same_size:
            with pytest.raises(ReaderFormatError, match="orientation"):
                codex(path, elements=("cell_labels",), label_files={"flat": "mask.tif"}, tiff_series=0)
        else:
            result = codex(path, elements=("cell_labels",), label_files={"flat": "mask.tif"}, tiff_series=0)
            assert result.labels["cell_labels"].shape == plane.shape
        with pytest.raises(ReaderFormatError, match="orientation"):
            codex(path, elements=("cell_labels",), label_files={"flat": "mask.tif"}, tiff_series=1)

    def test_montage_nonsingleton_z(self, tmp_path: Path) -> None:
        path = tmp_path / "reg001_montage.tif"
        tifffile.imwrite(path, np.zeros((2, 16, 20), np.uint16), metadata={"axes": "ZYX"})
        with pytest.raises(ReaderFormatError, match="Uploader"):
            codex(path)

    def test_ome_calibration_tracks_spatial_axes(self, tmp_path: Path) -> None:
        path = tmp_path / "slide.ome.tif"
        tifffile.imwrite(
            path,
            np.ones((16, 20), np.uint16),
            ome=True,
            metadata={"axes": "YX", "PhysicalSizeX": 0.00005, "PhysicalSizeXUnit": "cm", "PhysicalSizeY": 0.75},
        )
        image = codex(path).images["fullres_image"]
        registration = get_transformation(image, "global")
        assert isinstance(registration, BaseTransformation)
        np.testing.assert_array_equal(registration.to_affine_matrix(("x", "y"), ("x", "y")), np.diag([0.5, 0.75, 1]))
        swapped = codex(path, data_axes="XY").images["fullres_image"]
        assert swapped.shape == (1, 20, 16)
        assert get_transformation(swapped, get_all=True) == {"image_pixels": Identity()}
