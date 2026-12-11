"""Stored native morphology levels and their physical calibration."""

from __future__ import annotations

import pickle
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest
import tifffile
from dask.callbacks import Callback
from spatialdata.transformations import BaseTransformation, get_transformation
from xarray import DataArray

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.atera._images import read_morphology
from spatialdata_io.readers.atera._layout import Morphology
from tests.integration.readers.atera.image_fixture import CHANNELS, IMAGE_ENTRY, VOLUME_ENTRY, write_images

if TYPE_CHECKING:
    from pathlib import Path


def _read(source: Morphology, *, version: str) -> DataArray:
    result = read_morphology(source, version=version, raster=make_raster_options())
    assert isinstance(result, DataArray)
    return result


class TestReadMorphology:
    @pytest.mark.parametrize("stained", [False, True])
    def test_selected_physical_channel_and_level(self, tmp_path: Path, *, stained: bool) -> None:
        write_images(tmp_path, stained=stained)
        channels = CHANNELS if stained else ("DAPI", "18S")
        source = Morphology(ArtifactFile(tmp_path / IMAGE_ENTRY), 1, 0.25, None)
        tasks: list[object] = []
        with Callback(pretask=lambda *args: tasks.append(args)):
            image = _read(source, version="1.2")
        assert tasks == []
        assert image.dims == ("c", "y", "x")
        assert image.shape == (len(channels), 16, 17)
        assert image.c.values.tolist() == list(channels)
        copied = pickle.loads(pickle.dumps(image.data))  # noqa: S301 - Graph constructed by the test.
        np.testing.assert_array_equal(copied[:, 3, 5].compute(), np.arange(len(channels)) + 100)
        frame = get_transformation(image)
        assert isinstance(frame, BaseTransformation)
        np.testing.assert_array_equal(frame.to_affine_matrix(("x", "y"), ("x", "y")), np.diag([0.5, 0.5, 1]))

    def test_volume_level_keeps_z(self, tmp_path: Path) -> None:
        write_images(tmp_path)
        source = Morphology(ArtifactFile(tmp_path / VOLUME_ENTRY), 1, 0.25, 3.0)
        volume = _read(source, version="1.2")
        assert volume.dims == ("c", "z", "y", "x")
        np.testing.assert_array_equal(volume.data[0, :, 3, 5].compute(), [30, 31, 32])
        frame = get_transformation(volume, to_coordinate_system="morphology_3d_um")
        assert isinstance(frame, BaseTransformation)
        np.testing.assert_array_equal(
            frame.to_affine_matrix(("x", "y", "z"), ("x", "y", "z")), np.diag([0.5, 0.5, 3, 1])
        )

    def test_wrong_grid_and_channel_contracts(self, tmp_path: Path) -> None:
        write_images(tmp_path)
        source = Morphology(ArtifactFile(tmp_path / IMAGE_ENTRY), 0, 0.25, None)
        with pytest.raises(ValueError, match="requested level"):
            _read(replace(source, level=10), version="1.2")
        with pytest.raises(ReaderFormatError, match=r"experiment\.spatial"):
            _read(replace(source, pixel_size=0.20), version="1.2")
        plain = ArtifactFile(tmp_path / "plain.tif")
        tifffile.imwrite(plain, np.zeros((8, 8), np.uint16))
        with pytest.raises(ReaderFormatError, match="OME morphology series"):
            _read(replace(source, path=plain), version="1.2")

    def test_new_stains_and_order_come_from_ome(self, tmp_path: Path) -> None:
        names = ("Green", "Hoechst", "Far red")
        write_images(tmp_path, channel_names=names)
        source = Morphology(ArtifactFile(tmp_path / IMAGE_ENTRY), 1, 0.25, None)
        image = _read(source, version="73.11")
        assert image.c.values.tolist() == list(names)
        np.testing.assert_array_equal(image.data[:, 1, 2].compute(), [100, 101, 102])

    def test_volume_reads_its_own_channels_and_planes(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "stack.ome.tif")
        values = np.arange(6, dtype=np.uint16).reshape(2, 3)
        tifffile.imwrite(
            path,
            np.broadcast_to(values[:, :, None, None], (2, 3, 5, 7)),
            photometric="minisblack",
            metadata={"axes": "CZYX", "Channel": {"Name": ["Red", "Violet"]}},
        )
        volume = _read(Morphology(path, 0, 0.25, 3.0), version="20.4")
        assert volume.dims == ("c", "z", "y", "x")
        assert volume.c.values.tolist() == ["Red", "Violet"]
        np.testing.assert_array_equal(volume.data[:, :, 1, 2].compute(), values)

    def test_declared_pixel_type_must_match_the_stored_plane(self, tmp_path: Path) -> None:
        write_images(tmp_path)
        path = ArtifactFile(tmp_path / IMAGE_ENTRY)
        # Keep the byte count and TIFF offsets intact while changing just the OME pixel type.
        previous, revised = b'Type="uint16"', b'Type="int16" '
        original = path.read_bytes()
        assert previous in original
        path.write_bytes(original.replace(previous, revised))
        with pytest.raises(ReaderFormatError, match="uint16 OME levels"):
            _read(Morphology(path, 0, 0.25, None), version="20.4")

    def test_volume_as_focus_fails(self, tmp_path: Path) -> None:
        write_images(tmp_path)
        with pytest.raises(ReaderFormatError, match="plane counts"):
            _read(Morphology(ArtifactFile(tmp_path / VOLUME_ENTRY), 0, 0.25, None), version="7.5")

    def test_native_levels_allow_different_integer_reductions_and_odd_edges(self, tmp_path: Path) -> None:
        write_images(tmp_path, focus_levels=((11, 11), (5, 5)))
        path = ArtifactFile(tmp_path / IMAGE_ENTRY)
        for level, length, spacing, values in ((1, 11, 0.75, [100, 101, 102, 103]), (2, 5, 1.5, [200, 201, 202, 203])):
            image = _read(Morphology(path, level, 0.25, None), version="3.21")
            assert image.shape == (4, length, length)
            frame = get_transformation(image)
            assert isinstance(frame, BaseTransformation)
            np.testing.assert_array_equal(
                frame.to_affine_matrix(("x", "y"), ("x", "y")), np.diag([spacing, spacing, 1.0])
            )
            np.testing.assert_array_equal(image.data[:, 1, 2].compute(), values)

    @pytest.mark.parametrize("grid", [(1, 1), (12, 12)])
    def test_native_level_requires_unique_integer_xy_reduction(self, tmp_path: Path, grid: tuple[int, int]) -> None:
        write_images(tmp_path, focus_levels=(grid,))
        source = Morphology(ArtifactFile(tmp_path / IMAGE_ENTRY), 1, 0.25, None)
        with pytest.raises(ReaderFormatError, match="one unambiguous integer XY reduction"):
            _read(source, version="1.2")

    def test_generated_volume_factors_must_fit_z(self, tmp_path: Path) -> None:
        write_images(tmp_path)
        volume = Morphology(ArtifactFile(tmp_path / VOLUME_ENTRY), 0, 0.25, 3.0)
        with pytest.raises(ValueError, match="spatial extent"):
            read_morphology(volume, version="1.2", raster=make_raster_options((2, 2)))
