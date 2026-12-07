"""ISS raster options, scientific axes, lazy graphs, and pyramid safety."""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest
import tifffile
from dask.callbacks import Callback
from spatialdata.transformations import Identity, get_transformation
from xarray import DataArray, DataTree

import spatialdata_io.readers._utils.image.tiff._dask as tiff_dask
from spatialdata_io._raster_defaults import DEFAULT_CHUNKS
from spatialdata_io.experimental.iss._layout import discover_layout
from spatialdata_io.experimental.iss._rasters import _read_raster, read_rasters
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.image import make_raster_options
from spatialdata_io.readers._utils.paths import ArtifactFile
from tests.integration.experimental.iss.conftest import write_iss_dataset

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


class TestReadRaster:
    """Inspect one source series without decoding pixels."""

    def test_malformed_tiff_has_context(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.tiff"
        path.write_bytes(b"not TIFF")

        with pytest.raises(ValueError, match="TIFF") as caught:
            _read_raster(ArtifactFile(path), context=ReaderErrorContext("iss", "raw image"))

        assert any("iss" in note and str(path) in note for note in caught.value.__notes__)

    def test_multiple_series_are_ambiguous(self, tmp_path: Path) -> None:
        path = tmp_path / "multiple.tiff"
        with tifffile.TiffWriter(path) as output:
            for value in (0, 1):
                output.write(
                    np.full((2, 8, 12), value, dtype=np.uint16), photometric="minisblack", metadata={"axes": "CYX"}
                )

        with pytest.raises(ReaderFormatError, match="expected one TIFF series; found 2 TIFF series"):
            _read_raster(ArtifactFile(path), context=ReaderErrorContext("iss", "raw image"))


class TestReadRasters:
    """Validate alignment, source channels, lazy selections and exact label pyramids."""

    def test_unknown_stack_axis_requires_explicit_override(self, tmp_path: Path) -> None:
        dataset = write_iss_dataset(tmp_path)
        path = tmp_path / "raw.tiff"
        tifffile.imwrite(path, dataset.raw, photometric="minisblack", metadata={"axes": "QYX"})
        layout = discover_layout(
            tmp_path, raw_image_file="raw.tiff", labels_file="labels.tiff", table_file="cells.h5ad"
        )

        with pytest.raises(ReaderFormatError, match="Axis 'q'") as caught:
            read_rasters(layout, data_axes=None, raster=make_raster_options())
        assert caught.value.context == ReaderErrorContext("iss", "raw image")
        assert caught.value.path == path
        assert type(caught.value.__cause__) is ValueError

        result = read_rasters(layout, data_axes="CYX", raster=make_raster_options())
        np.testing.assert_array_equal(result.image.data.compute(), dataset.raw)

    @pytest.mark.parametrize(("data_axes", "match"), [("yx", "rank"), ("zyx", "absent from target_axes")])
    def test_axes_that_do_not_fit_the_file_are_a_caller_error(self, tmp_path: Path, data_axes: str, match: str) -> None:
        write_iss_dataset(tmp_path)
        layout = discover_layout(
            tmp_path, raw_image_file="raw.tiff", labels_file="labels.tiff", table_file="cells.h5ad"
        )
        context = ReaderErrorContext("iss", "raw image")

        with pytest.raises(ValueError, match=match) as caught:
            read_rasters(layout, data_axes=data_axes, raster=make_raster_options())

        assert type(caught.value) is ValueError
        assert caught.value.__notes__ == [f"While handling {context.describe(path=layout.raw_image)}."]

    @pytest.mark.parametrize("invalid", ["axes", "shape", "float", "factor", "uint64", "int64"])
    def test_unsupported_label_contract_rejects_before_pixels(
        self, tmp_path: Path, mocker: MockerFixture, invalid: str
    ) -> None:
        write_iss_dataset(tmp_path)
        dtype = (
            np.float32
            if invalid == "float"
            else np.uint64
            if invalid == "uint64"
            else np.int64
            if invalid == "int64"
            else np.uint16
        )
        shape = (4, 5) if invalid == "shape" else (2, 32, 40) if invalid == "axes" else (32, 40)
        metadata = {"axes": "CYX" if invalid == "axes" else "YX"}
        tifffile.imwrite(
            tmp_path / "labels.tiff", np.zeros(shape, dtype=dtype), photometric="minisblack", metadata=metadata
        )

        layout = discover_layout(
            tmp_path, raw_image_file="raw.tiff", labels_file="labels.tiff", table_file="cells.h5ad"
        )
        pixels = mocker.spy(tiff_dask, "_read_tiff_selection")
        factors = (64,) if invalid == "factor" else (2,) if invalid in {"uint64", "int64"} else ()

        with pytest.raises(ValueError, match=r"axes YX|extent|integer label|32-bit"):
            read_rasters(layout, data_axes=None, raster=make_raster_options(factors))
        pixels.assert_not_called()

    @pytest.mark.parametrize("names", [["DAPI", "CD3"], ["DAPI", "DAPI"], None])
    def test_ome_names_and_identifiers(self, tmp_path: Path, names: list[str] | None) -> None:
        dataset = write_iss_dataset(tmp_path)
        metadata = {"axes": "CYX"} if names is None else {"axes": "CYX", "Channel": {"Name": names}}
        tifffile.imwrite(tmp_path / "raw.tiff", dataset.raw, ome=True, photometric="minisblack", metadata=metadata)

        layout = discover_layout(
            tmp_path, raw_image_file="raw.tiff", labels_file="labels.tiff", table_file="cells.h5ad"
        )
        result = read_rasters(layout, data_axes=None, raster=make_raster_options())
        expected = names if names is not None and len(set(names)) == 2 else ["Channel:0:0", "Channel:0:1"]
        assert result.image.coords["c"].to_numpy().tolist() == expected
        np.testing.assert_array_equal(result.image.data.compute(), dataset.raw)

    @pytest.mark.parametrize("ome", [False, True])
    @pytest.mark.parametrize("samples", [3, 4])
    def test_rgb_samples_preserve_values_and_colour_names(self, tmp_path: Path, *, ome: bool, samples: int) -> None:
        # tifffile declares the fourth RGB sample as unassociated alpha.
        write_iss_dataset(tmp_path)
        source = np.arange(32 * 40 * samples, dtype=np.uint8).reshape(32, 40, samples)
        tifffile.imwrite(tmp_path / "raw.tiff", source, ome=ome, photometric="rgb", metadata={"axes": "YXS"})
        layout = discover_layout(
            tmp_path, raw_image_file="raw.tiff", labels_file="labels.tiff", table_file="cells.h5ad"
        )
        result = read_rasters(layout, data_axes=None, raster=make_raster_options())
        assert result.image.coords["c"].to_numpy().tolist() == list("rgba"[:samples])
        np.testing.assert_array_equal(result.image.data.compute(), source.transpose(2, 0, 1))

    @pytest.mark.parametrize(
        ("ome", "name", "expected"),
        [
            (False, None, [0, 1, 2]),
            (True, None, [f"Channel:0:0:sample:{index}" for index in range(3)]),
            (True, "H&E", ["H&E:sample:0", "H&E:sample:1", "H&E:sample:2"]),
        ],
    )
    def test_undeclared_samples_use_ome_or_positional_identities(
        self, tmp_path: Path, *, ome: bool, name: str | None, expected: list[str | int]
    ) -> None:
        write_iss_dataset(tmp_path)
        source = np.arange(32 * 40 * 3, dtype=np.uint8).reshape(32, 40, 3)
        metadata = {"axes": "YXS"} if name is None else {"axes": "YXS", "Channel": {"Name": [name]}}
        tifffile.imwrite(
            tmp_path / "raw.tiff", source, ome=ome, photometric="minisblack", planarconfig="contig", metadata=metadata
        )
        layout = discover_layout(
            tmp_path, raw_image_file="raw.tiff", labels_file="labels.tiff", table_file="cells.h5ad"
        )

        result = read_rasters(layout, data_axes="yxc", raster=make_raster_options())

        assert result.image.coords["c"].to_numpy().tolist() == expected

    def test_axis_reinterpreted_as_channels_gets_positions(self, tmp_path: Path) -> None:
        dataset = write_iss_dataset(tmp_path)
        # One OME channel record describes the single channel, not the two Z planes.
        tifffile.imwrite(
            tmp_path / "raw.tiff",
            dataset.raw,
            ome=True,
            photometric="minisblack",
            metadata={"axes": "ZYX", "Channel": {"Name": ["DAPI"]}},
        )
        layout = discover_layout(
            tmp_path, raw_image_file="raw.tiff", labels_file="labels.tiff", table_file="cells.h5ad"
        )

        result = read_rasters(layout, data_axes="cyx", raster=make_raster_options())

        assert result.image.coords["c"].to_numpy().tolist() == list(range(dataset.raw.shape[0]))
        np.testing.assert_array_equal(result.image.data.compute(), dataset.raw)

    @pytest.mark.parametrize("compression", [None, "deflate"])
    def test_lazy_native_tiles_are_serializable_and_bounded(
        self, tmp_path: Path, mocker: MockerFixture, compression: str | None
    ) -> None:
        write_iss_dataset(tmp_path)
        source = np.arange(2 * 48 * 64, dtype=np.uint16).reshape(2, 48, 64)
        labels = np.zeros((48, 64), dtype=np.uint16)
        labels[1:4, 2:6] = 7
        tifffile.imwrite(
            tmp_path / "raw.tiff",
            source,
            photometric="minisblack",
            metadata={"axes": "CYX"},
            tile=(16, 16),
            compression=compression,
        )
        tifffile.imwrite(
            tmp_path / "labels.tiff", labels, photometric="minisblack", tile=(16, 16), compression=compression
        )

        layout = discover_layout(
            tmp_path, raw_image_file="raw.tiff", labels_file="labels.tiff", table_file="cells.h5ad"
        )
        # Chunks equal to the 16-pixel tiles keep one task per stored tile.
        raster = make_raster_options((), chunks=(1, 16, 16))
        pixels = mocker.spy(tiff_dask, "_read_tiff_selection")
        tasks = mocker.Mock()

        with Callback(posttask=tasks):
            result = read_rasters(layout, data_axes=None, raster=raster)
        tasks.assert_not_called()
        pixels.assert_not_called()

        image = pickle.loads(pickle.dumps(result.image.data))  # noqa: S301, RUF100 - Test-owned graph.

        assert image.chunks == ((1, 1), (16, 16, 16), (16, 16, 16, 16))
        np.testing.assert_array_equal(image[:, :4, :6].compute(), source[:, :4, :6])
        assert pixels.call_count == 2
        np.testing.assert_array_equal(result.labels.data[:4, :6].compute(), labels[:4, :6])
        assert pixels.call_count == 3

    @pytest.mark.parametrize("dtype", [np.uint16, np.uint32, np.int32])
    @pytest.mark.parametrize("factors", [(2, 2, 2), (3, 2), "auto"])
    def test_every_label_pyramid_level_preserves_dtype_limit_ids(
        self, tmp_path: Path, dtype: type[np.uint16 | np.uint32 | np.int32], factors: tuple[int, ...] | Literal["auto"]
    ) -> None:
        write_iss_dataset(tmp_path)
        identifiers = np.asarray([1, 3, np.iinfo(dtype).max - 1, np.iinfo(dtype).max], dtype=dtype)
        source = np.repeat(np.repeat(identifiers.reshape(2, 2), 32, axis=0), 32, axis=1)
        tifffile.imwrite(
            tmp_path / "raw.tiff",
            np.zeros((2, 64, 64), dtype=np.uint16),
            photometric="minisblack",
            metadata={"axes": "CYX"},
            tile=(16, 16),
        )
        tifffile.imwrite(tmp_path / "labels.tiff", source, photometric="minisblack", tile=(16, 16))

        layout = discover_layout(
            tmp_path, raw_image_file="raw.tiff", labels_file="labels.tiff", table_file="cells.h5ad"
        )
        chunks = (1, 16, 16) if factors == "auto" else DEFAULT_CHUNKS
        result = read_rasters(layout, data_axes=None, raster=make_raster_options(factors, chunks))

        assert isinstance(result.image, DataTree)
        assert isinstance(result.labels, DataTree)
        assert list(result.image.children) == list(result.labels.children)
        for key, level in result.labels.children.items():
            image = result.image[key]["image"]
            assert image.shape[1:] == level["image"].shape
            assert image.data.chunks[1:] == level["image"].data.chunks
            values = level["image"].data.compute()
            assert values.dtype == np.dtype(dtype)
            np.testing.assert_array_equal(np.unique(values), identifiers)
            np.testing.assert_array_equal(values[np.ix_([0, -1], [0, -1])], identifiers.reshape(2, 2))

    def test_auto_keeps_both_rasters_single_scale_with_a_64_bit_mask(self, tmp_path: Path) -> None:
        dataset = write_iss_dataset(tmp_path)
        mask = dataset.labels.astype(np.uint64)
        identifier = 2**53 + 1
        mask[0, 0] = identifier
        tifffile.imwrite(tmp_path / "labels.tiff", mask, photometric="minisblack")
        layout = discover_layout(
            tmp_path, raw_image_file="raw.tiff", labels_file="labels.tiff", table_file="cells.h5ad"
        )

        result = read_rasters(layout, data_axes=None, raster=make_raster_options(chunks=(1, 16, 16)))

        assert isinstance(result.image, DataArray)
        assert isinstance(result.labels, DataArray)
        assert result.image.shape[1:] == result.labels.shape
        assert result.image.data.chunks[1:] == result.labels.data.chunks
        assert result.labels.dtype == np.uint64
        assert result.labels.data[0, 0].compute().item() == identifier


class TestPhysicalTransform:
    """Require the original semantic grid and reconcile even partial declarations."""

    def test_spatial_axis_reinterpretation_keeps_pixels(self, tmp_path: Path) -> None:
        fixture = write_iss_dataset(tmp_path, height=40)
        tifffile.imwrite(
            tmp_path / "raw.tiff",
            fixture.raw,
            ome=True,
            photometric="minisblack",
            metadata={"axes": "CYX", "PhysicalSizeX": 0.3, "PhysicalSizeY": 0.7},
        )
        layout = discover_layout(
            tmp_path, raw_image_file="raw.tiff", labels_file="labels.tiff", table_file="cells.h5ad"
        )
        result = read_rasters(layout, data_axes="cxy", raster=make_raster_options())
        assert get_transformation(result.image, get_all=True) == {"image_pixels": Identity()}
        assert get_transformation(result.labels, get_all=True) == {"image_pixels": Identity()}
        np.testing.assert_array_equal(result.image.data.compute(), fixture.raw.transpose(0, 2, 1))

    def test_partial_raw_and_labels_conflict(self, tmp_path: Path) -> None:
        fixture = write_iss_dataset(tmp_path)
        tifffile.imwrite(
            tmp_path / "raw.tiff",
            fixture.raw,
            ome=True,
            photometric="minisblack",
            metadata={"axes": "CYX", "PhysicalSizeX": 0.3},
        )
        tifffile.imwrite(
            tmp_path / "labels.tiff",
            fixture.labels,
            ome=True,
            photometric="minisblack",
            metadata={"axes": "YX", "PhysicalSizeX": 0.4},
        )
        layout = discover_layout(
            tmp_path, raw_image_file="raw.tiff", labels_file="labels.tiff", table_file="cells.h5ad"
        )
        with pytest.raises(ReaderFormatError, match="calibration") as caught:
            read_rasters(layout, data_axes=None, raster=make_raster_options())
        assert caught.value.found == "X pixel size 0.4 versus 0.3 µm"
        assert caught.value.path == tmp_path / "labels.tiff"
