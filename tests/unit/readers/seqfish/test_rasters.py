"""seqFISH lazy raster selection, calibrated axes and label safety."""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING

import numpy as np
import pytest
import tifffile
from dask.callbacks import Callback
from ome_types.model import Channel
from spatialdata.transformations import get_transformation
from xarray import DataArray, DataTree

import spatialdata_io.readers._utils.image.tiff.read as tiff_dask
import spatialdata_io.readers.seqfish._rasters as raster_module
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.image.options import make_raster_options
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.seqfish._rasters import inspect_dapi, inspect_labels, read_image, read_labels

if TYPE_CHECKING:
    from pathlib import Path

    from numpy.typing import NDArray
    from pytest_mock import MockerFixture


def _write_dapi(path: Path, *, names: list[str] | None = None, compression: str | None = None) -> NDArray[np.uint16]:
    """Write calibrated two-channel tiled data for exact selection tests."""
    data = np.arange(2 * 48 * 64, dtype=np.uint16).reshape(2, 48, 64)
    tifffile.imwrite(
        path,
        data,
        ome=True,
        photometric="minisblack",
        tile=(16, 16),
        compression=compression,
        metadata={
            "axes": "CYX",
            "PhysicalSizeX": 0.2,
            "PhysicalSizeY": 0.5,
            "Channel": {"Name": names} if names is not None else {},
        },
    )
    return data


DEFAULT_OPTIONS = make_raster_options()
# The default 1024-pixel tiles merge the 16-pixel fixture tiles into one chunk;
# tests of bounded reads and per-task resources request the stored tiles.
NATIVE_CHUNKS = make_raster_options((), chunks=(1, 16, 16))


class TestReadCalibration:
    """Inspect the physical frame without imposing excluded raster model contracts."""

    def test_single_inspection_without_pixel_graph_or_tasks(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = tmp_path / "DAPI.tiff"
        _write_dapi(path)
        inspection = mocker.spy(raster_module, "inspect_tiff")
        graph = mocker.spy(raster_module, "read_tiff")
        tasks = mocker.Mock()
        with Callback(posttask=tasks):
            scale = inspect_dapi(ArtifactFile(path)).scale
        inspection.assert_called_once()
        graph.assert_not_called()
        tasks.assert_not_called()
        np.testing.assert_array_equal(scale.to_scale_vector(("x", "y")), [0.2, 0.5])

    @pytest.mark.parametrize("invalid", ["channels", "axes"])
    def test_accepts_calibration_when_excluded_raster_model_would_fail(
        self, tmp_path: Path, mocker: MockerFixture, invalid: str
    ) -> None:
        path = tmp_path / "DAPI.tiff"
        if invalid == "axes":
            tifffile.imwrite(
                path,
                np.zeros((2, 16, 16), dtype=np.uint16),
                ome=True,
                photometric="minisblack",
                metadata={"axes": "ZYX", "PhysicalSizeX": 0.2, "PhysicalSizeY": 0.5},
            )
        else:
            _write_dapi(path)
            metadata = inspect_tiff(ArtifactFile(path), include_base_planes=True)
            ome = metadata.ome
            assert ome is not None
            ome.images[0].pixels.channels = []
            mocker.patch.object(raster_module, "inspect_tiff", return_value=metadata)
        np.testing.assert_array_equal(inspect_dapi(ArtifactFile(path)).scale.to_scale_vector(("x", "y")), [0.2, 0.5])
        with pytest.raises(ReaderFormatError):
            read_image(inspect_dapi(ArtifactFile(path)), frame="global", options=DEFAULT_OPTIONS)

    def test_malformed_tiff_retains_context(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "DAPI.tiff")
        path.write_bytes(b"not TIFF")
        with pytest.raises(ValueError, match="TIFF") as caught:
            inspect_dapi(path)
        assert any("seqfish" in note and str(path) in note for note in caught.value.__notes__)

    def test_multiple_series_fail_before_pixel_graph(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = tmp_path / "DAPI.tiff"
        with tifffile.TiffWriter(path) as output:
            output.write(np.zeros((16, 16), dtype=np.uint16))
            output.write(np.zeros((8, 8), dtype=np.uint16))
        graph = mocker.spy(raster_module, "read_tiff")
        with pytest.raises(ReaderFormatError, match="2 TIFF series"):
            read_image(inspect_dapi(ArtifactFile(path)), frame="global", options=DEFAULT_OPTIONS)
        graph.assert_not_called()

    def test_missing_physical_size_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "DAPI.tiff"
        tifffile.imwrite(path, np.zeros((16, 16), dtype=np.uint16), ome=True, metadata={"axes": "YX"})
        with pytest.raises(ReaderFormatError, match="physical"):
            read_image(inspect_dapi(ArtifactFile(path)), frame="global", options=DEFAULT_OPTIONS)


class TestReadDapi:
    """Validate series, calibration and named axes without decoding pixels."""

    def test_rgb_ome_samples_fail_before_channel_names(self, tmp_path: Path) -> None:
        """A DAPI stain is a scientific channel; an interleaved RGB samples axis is not interpreted."""
        path = tmp_path / "DAPI.ome.tiff"
        tifffile.imwrite(
            path,
            np.zeros((16, 16, 3), dtype=np.uint8),
            photometric="rgb",
            metadata={"axes": "YXS", "PhysicalSizeX": 0.2, "PhysicalSizeY": 0.5},
        )
        with pytest.raises(ReaderFormatError, match="Axis 's' has length 3"):
            read_image(inspect_dapi(ArtifactFile(path)), frame="global", options=DEFAULT_OPTIONS)

    def test_singleton_axes_preserve_singleton_spatial_dimensions(self, tmp_path: Path) -> None:
        path = tmp_path / "DAPI.tiff"
        data = np.arange(16, dtype=np.uint16).reshape(1, 1, 1, 16)
        tifffile.imwrite(
            path,
            data,
            ome=True,
            photometric="minisblack",
            metadata={"axes": "ZCYX", "PhysicalSizeX": 0.2, "PhysicalSizeY": 0.5},
        )
        dapi = inspect_dapi(ArtifactFile(path))
        image = read_image(dapi, frame="Roi1", options=DEFAULT_OPTIONS)
        assert isinstance(image, DataArray)
        assert image.shape == (1, 1, 16)
        np.testing.assert_array_equal(image.data.compute(), data.reshape(1, 1, 16))

    @pytest.mark.parametrize("invalid", ["count", "ids"])
    def test_invalid_external_channel_metadata(self, tmp_path: Path, mocker: MockerFixture, invalid: str) -> None:
        path = tmp_path / "DAPI.tiff"
        _write_dapi(path)
        metadata = inspect_tiff(ArtifactFile(path), include_base_planes=True)
        ome = metadata.ome
        assert ome is not None
        ome.images[0].pixels.channels = (
            [] if invalid == "count" else [Channel(id="Channel:0:0"), Channel(id="Channel:0:0")]
        )
        mocker.patch.object(raster_module, "inspect_tiff", return_value=metadata)
        with pytest.raises(ReaderFormatError, match="OME"):
            read_image(inspect_dapi(ArtifactFile(path)), frame="global", options=DEFAULT_OPTIONS)


class TestReadImage:
    """Keep native tile I/O lazy, bounded, serializable and correctly calibrated."""

    @pytest.mark.parametrize("compression", [None, "deflate"])
    def test_native_tiles_partial_reads_and_serialization(
        self, tmp_path: Path, mocker: MockerFixture, compression: str | None
    ) -> None:
        path = tmp_path / "DAPI.tiff"
        source = _write_dapi(path, names=["DAPI", "CD3"], compression=compression)
        pixels = mocker.spy(tiff_dask, "_read_tiff_selection")
        tasks = mocker.Mock()
        with Callback(posttask=tasks):
            dapi = inspect_dapi(ArtifactFile(path))
            image = read_image(dapi, frame="Roi1", options=NATIVE_CHUNKS)
        assert isinstance(image, DataArray)
        tasks.assert_not_called()
        pixels.assert_not_called()
        assert image.dims == ("c", "y", "x")
        assert image.data.chunks == ((1, 1), (16, 16, 16), (16, 16, 16, 16))
        assert image.coords["c"].values.tolist() == ["DAPI", "CD3"]
        transformation = get_transformation(image, to_coordinate_system="Roi1")
        assert not isinstance(transformation, dict)
        np.testing.assert_array_equal(
            transformation.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")),
            [[0.2, 0, -0.1], [0, 0.5, -0.25], [0, 0, 1]],
        )
        graph = pickle.loads(pickle.dumps(image.data))  # noqa: S301, RUF100 - Test-owned graph only.
        np.testing.assert_array_equal(graph[:, :4, :6].compute(), source[:, :4, :6])
        assert pixels.call_count == 2

    @pytest.mark.parametrize("names", [None, ["same", "same"]])
    def test_missing_or_duplicate_names_use_ome_ids(self, tmp_path: Path, names: list[str] | None) -> None:
        path = tmp_path / "DAPI.tiff"
        _write_dapi(path, names=names)
        dapi = inspect_dapi(ArtifactFile(path))
        image = read_image(dapi, frame="Roi1", options=make_raster_options((), chunks=(2, 12, 16)))
        assert isinstance(image, DataArray)
        assert image.coords["c"].values.tolist() == ["Channel:0:0", "Channel:0:1"]
        assert image.data.chunks[0] == (2,)

    def test_pyramid_generation_is_explicit_and_extent_bounded(self, tmp_path: Path) -> None:
        path = tmp_path / "DAPI.tiff"
        _write_dapi(path)
        dapi = inspect_dapi(ArtifactFile(path))
        pyramid = read_image(dapi, frame="Roi1", options=make_raster_options([2, 2], 16))
        assert isinstance(pyramid, DataTree)
        assert list(pyramid.children) == ["scale0", "scale1", "scale2"]
        with pytest.raises(ValueError, match="extent"):
            read_image(dapi, frame="Roi1", options=make_raster_options([64]))


class TestReadLabels:
    """Preserve integer labels and DAPI frame correspondence without eager validation."""

    @pytest.mark.parametrize("maximum", [2**16 - 1, 2**16, 2**64 - 1])
    def test_instance_id_representability_without_pixel_tasks(
        self, tmp_path: Path, mocker: MockerFixture, maximum: int
    ) -> None:
        dapi, path = tmp_path / "DAPI.tiff", tmp_path / "Segmentation.tiff"
        _write_dapi(dapi)
        tifffile.imwrite(path, np.zeros((48, 64), dtype=np.uint16), photometric="minisblack")
        reference = inspect_dapi(ArtifactFile(dapi))
        pixels = mocker.spy(tiff_dask, "_read_tiff_selection")
        if maximum > np.iinfo(np.uint16).max:
            with pytest.raises(ReaderFormatError, match="label dtype"):
                read_labels(
                    inspect_labels(ArtifactFile(path), reference),
                    scale=reference.scale,
                    max_instance_id=maximum,
                    frame="Roi1",
                    options=DEFAULT_OPTIONS,
                )
        else:
            result = read_labels(
                inspect_labels(ArtifactFile(path), reference),
                scale=reference.scale,
                max_instance_id=maximum,
                frame="Roi1",
                options=DEFAULT_OPTIONS,
            )
            assert isinstance(result, DataArray)
            assert result.dtype == np.dtype(np.uint16)
        pixels.assert_not_called()

    @pytest.mark.parametrize(
        "calibration",
        [{}, {"PhysicalSizeX": 0.2, "PhysicalSizeY": 0.5}, {"PhysicalSizeX": 0.2}, {"PhysicalSizeY": 0.5}],
        ids=["absent", "complete", "x-only", "y-only"],
    )
    def test_ome_labels_inherit_or_confirm_dapi_calibration(
        self, tmp_path: Path, calibration: dict[str, float]
    ) -> None:
        dapi, path = tmp_path / "DAPI.tiff", tmp_path / "Segmentation.tiff"
        _write_dapi(dapi)
        tifffile.imwrite(
            path,
            np.zeros((48, 64), dtype=np.uint32),
            ome=True,
            photometric="minisblack",
            metadata={"axes": "YX", **calibration},
        )
        reference = inspect_dapi(ArtifactFile(dapi))
        result = read_labels(
            inspect_labels(ArtifactFile(path), reference),
            scale=reference.scale,
            max_instance_id=1,
            frame="Roi1",
            options=DEFAULT_OPTIONS,
        )
        assert isinstance(result, DataArray)
        assert result.data.chunks == ((48,), (64,))
        transform = get_transformation(result, to_coordinate_system="Roi1")
        assert not isinstance(transform, dict)
        np.testing.assert_array_equal(
            transform.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")),
            [[0.2, 0, -0.1], [0, 0.5, -0.25], [0, 0, 1]],
        )

    @pytest.mark.parametrize("chunks", [16, (1, 12, 16)])
    def test_labels_keep_values_dtype_and_requested_spatial_chunks(
        self, tmp_path: Path, mocker: MockerFixture, chunks: int | tuple[int, int, int]
    ) -> None:
        dapi, path = tmp_path / "DAPI.tiff", tmp_path / "Segmentation.tiff"
        _write_dapi(dapi)
        source = np.zeros((48, 64), dtype=np.uint64)
        source[:4, :6] = 2**54 + 1
        tifffile.imwrite(path, source, tile=(16, 16), photometric="minisblack", compression="deflate")
        reference = inspect_dapi(ArtifactFile(dapi))
        pixels = mocker.spy(tiff_dask, "_read_tiff_selection")
        result = read_labels(
            inspect_labels(ArtifactFile(path), reference),
            scale=reference.scale,
            max_instance_id=2**54 + 1,
            frame="Roi1",
            options=make_raster_options(chunks=chunks),
        )
        assert isinstance(result, DataArray)
        assert result.dtype == np.dtype(np.uint64)
        assert result.dims == ("y", "x")
        assert max(result.data.chunks[0]) == (12 if isinstance(chunks, tuple) else 16)
        pixels.assert_not_called()
        np.testing.assert_array_equal(result.data[:4, :6].compute(), source[:4, :6])
        assert pixels.call_count == 1

    def test_wide_label_pyramid_rejected(self, tmp_path: Path) -> None:
        dapi, path = tmp_path / "DAPI.tiff", tmp_path / "Segmentation.tiff"
        _write_dapi(dapi)
        tifffile.imwrite(path, np.zeros((48, 64), dtype=np.uint64))
        reference = inspect_dapi(ArtifactFile(dapi))
        selection = inspect_labels(ArtifactFile(path), reference)
        with pytest.raises(ValueError, match="32-bit"):
            read_labels(
                selection, scale=reference.scale, max_instance_id=1, frame="Roi1", options=make_raster_options((2,))
            )

    @pytest.mark.parametrize(
        ("invalid", "found"),
        [
            ("shape", "segmentation YX shape (47, 64) and DAPI shape (48, 64)"),
            ("dtype", "float32"),
            ("calibration", "X pixel size 0.3 versus 0.2 µm"),
            # A partial declaration is inherited where absent but still checked where present.
            ("incomplete", "X pixel size 0.3 versus 0.2 µm"),
        ],
    )
    def test_segmentation_errors_name_the_segmentation(self, tmp_path: Path, invalid: str, found: str) -> None:
        dapi, path = tmp_path / "DAPI.tiff", tmp_path / "Segmentation.tiff"
        _write_dapi(dapi)
        calibration = (
            {"PhysicalSizeX": 0.3} if invalid == "incomplete" else {"PhysicalSizeX": 0.3, "PhysicalSizeY": 0.5}
        )
        tifffile.imwrite(
            path,
            np.zeros(
                (47, 64) if invalid == "shape" else (48, 64), dtype=np.float32 if invalid == "dtype" else np.uint32
            ),
            photometric="minisblack",
            ome=invalid in {"calibration", "incomplete"},
            metadata={"axes": "YX", **calibration},
        )
        reference = inspect_dapi(ArtifactFile(dapi))
        with pytest.raises(ReaderFormatError) as caught:
            inspect_labels(ArtifactFile(path), reference)
        assert found in str(caught.value)
        assert any(str(path.resolve()) in note for note in caught.value.__notes__)

    def test_label_pyramid_preserves_large_uint32_ids(self, tmp_path: Path) -> None:
        dapi, path = tmp_path / "DAPI.tiff", tmp_path / "Segmentation.tiff"
        _write_dapi(dapi)
        source = np.full((48, 64), np.iinfo(np.uint32).max, dtype=np.uint32)
        tifffile.imwrite(path, source, tile=(16, 16), photometric="minisblack")
        reference = inspect_dapi(ArtifactFile(dapi))
        result = read_labels(
            inspect_labels(ArtifactFile(path), reference),
            scale=reference.scale,
            max_instance_id=np.iinfo(np.uint32).max,
            frame="Roi1",
            options=make_raster_options([2, 2]),
        )
        assert isinstance(result, DataTree)
        for level in result.children.values():
            array = level["image"].data.compute()
            assert array.dtype == np.dtype(np.uint32)
            np.testing.assert_array_equal(np.unique(array), [np.iinfo(np.uint32).max])


@pytest.mark.parametrize(("dapi_tag", "mask_tag"), [(1, 1), (2, 1), (1, 4)])
def test_orientation_of_each_grid(tmp_path: Path, dapi_tag: int, mask_tag: int) -> None:
    reference = ArtifactFile(tmp_path / "DAPI.tiff")
    mask = ArtifactFile(tmp_path / "Segmentation.tiff")
    data = np.zeros((8, 12), dtype=np.uint16)
    tifffile.imwrite(
        reference,
        data,
        ome=True,
        metadata={"PhysicalSizeX": 0.2, "PhysicalSizeY": 0.5},
        extratags=[(274, "H", 1, dapi_tag, False)],
    )
    tifffile.imwrite(mask, data, extratags=[(274, "H", 1, mask_tag, False)])
    if dapi_tag != 1:
        with pytest.raises(ReaderFormatError, match="orientation tag 274") as error:
            inspect_dapi(reference)
        assert any(str(reference) in note for note in error.value.__notes__)
        return
    grid = inspect_dapi(reference)
    if mask_tag != 1:
        with pytest.raises(ReaderFormatError, match="orientation tag 274") as error:
            inspect_labels(mask, grid)
        assert any(str(mask) in note for note in error.value.__notes__)
        return
    labels = read_labels(
        inspect_labels(mask, grid), scale=grid.scale, frame="global", options=DEFAULT_OPTIONS, max_instance_id=0
    )
    assert isinstance(labels, DataArray)
    np.testing.assert_array_equal(labels.data.compute(), data)


@pytest.mark.parametrize("flipped", ["unused", "linked"])
def test_orientation_follows_ome_channel_mapping(tmp_path: Path, flipped: str) -> None:
    """The second channel lives in a peer, not the same-sized second IFD of the entry file."""
    path = ArtifactFile(tmp_path / "DAPI.tiff")
    peer = tmp_path / "second.tiff"
    first = "urn:uuid:11111111-1111-4111-8111-111111111111"
    second = "urn:uuid:22222222-2222-4222-8222-222222222222"
    xml = f"""<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06" UUID="{first}">
    <Image ID="Image:0"><Pixels ID="Pixels:0" Type="uint16" DimensionOrder="XYCZT"
    PhysicalSizeX="0.2" PhysicalSizeY="0.5" SizeX="16" SizeY="16" SizeC="2" SizeT="1" SizeZ="1">
    <Channel ID="Channel:0"/><Channel ID="Channel:1"/>
    <TiffData IFD="0" FirstC="0" PlaneCount="1"><UUID FileName="{path.name}">{first}</UUID></TiffData>
    <TiffData IFD="0" FirstC="1" PlaneCount="1"><UUID FileName="{peer.name}">{second}</UUID></TiffData>
    </Pixels></Image></OME>"""
    data = np.arange(256, dtype=np.uint16).reshape(16, 16)
    flip = (274, "H", 1, 4, False)
    with tifffile.TiffWriter(path) as writer:
        writer.write(data, description=xml, metadata=None)
        writer.write(data + 2, metadata=None, extratags=[flip] if flipped == "unused" else [])
    tifffile.imwrite(peer, data + 1, metadata=None, extratags=[flip] if flipped == "linked" else [])
    if flipped == "linked":
        with pytest.raises(ReaderFormatError, match=r"orientation tag 274.*second.tiff"):
            inspect_dapi(path)
    else:
        image = read_image(inspect_dapi(path), frame="global", options=DEFAULT_OPTIONS)
        assert isinstance(image, DataArray)
        np.testing.assert_array_equal(image.data.compute(), np.stack([data, data + 1]))


def test_strip_reads_respect_requested_rows(tmp_path: Path, mocker: MockerFixture) -> None:
    path = ArtifactFile(tmp_path / "DAPI.tiff")
    data = np.arange(128 * 64, dtype=np.uint16).reshape(128, 64)
    tifffile.imwrite(
        path,
        data,
        ome=True,
        rowsperstrip=4,
        compression="deflate",
        metadata={"PhysicalSizeX": 0.2, "PhysicalSizeY": 0.5},
    )
    pixels = mocker.spy(tiff_dask, "_read_tiff_selection")
    image = read_image(inspect_dapi(path), frame="global", options=NATIVE_CHUNKS)
    assert isinstance(image, DataArray)
    np.testing.assert_array_equal(image.data[0, 20:22, :4].compute(), data[20:22, :4])
    assert [call.args[1][-2] for call in pixels.call_args_list] == [slice(16, 32)]
