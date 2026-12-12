"""Tests for Visium-owned raster selection, channel naming and model construction."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import imagecodecs
import numpy as np
import pytest
import tifffile
from dask import array as da
from dask.callbacks import Callback
from spatialdata.transformations import get_transformation
from xarray import DataArray, DataTree

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.image.raster import LazyRaster
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.visium._images import (
    ImageOptions,
    image_kind,
    make_image_options,
    read_fullres,
    validate_preview_grid,
)
from spatialdata_io.readers.visium._layout import Original

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pytest_mock import MockerFixture

    from spatialdata_io.readers.visium._images import ImageKind

_FULLRES_CONTEXT = ReaderErrorContext("visium", "full-resolution image", "2.1.0")


def _options(
    kind: ImageKind | None = "tiff",
    *,
    scale_factors: Sequence[int] | Literal["auto"] = DEFAULT_SCALE_FACTORS,
    chunks: int | tuple[int, int, int] = DEFAULT_CHUNKS,
    data_axes: str | None = None,
    tiff_series: int | None = None,
) -> ImageOptions:
    return make_image_options(
        kind, data_axes=data_axes, tiff_series=tiff_series, scale_factors=scale_factors, chunks=chunks
    )


def _read(fullres: Path, options: ImageOptions | None = None) -> DataArray | DataTree:
    kind = image_kind(fullres)
    image, _, _ = read_fullres(
        Original(ArtifactFile(fullres), kind),
        frame="sample_pixels",
        version="2.1.0",
        options=_options(kind) if options is None else options,
    )
    return image


def _channels(image: DataArray | DataTree) -> list[object]:
    return image.coords["c"].to_numpy().tolist()


def _fake_tiff(root: Path, mocker: MockerFixture, shape: tuple[int, ...], axes: tuple[str, ...]) -> Path:
    """Return a real non-OME TIFF whose pixel reader yields a raster with ``axes``."""
    path = root / "full.tif"
    tifffile.imwrite(path, np.zeros((2, 2), dtype=np.uint8))
    raster = LazyRaster(
        da.from_array(np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)), axes, ArtifactFile(path)
    )
    mocker.patch("spatialdata_io.readers.visium._images.read_tiff", return_value=raster)
    return path


class TestImageKind:
    """Select the decoder from the caller's suffix before any I/O."""

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("full.tif", "tiff"),
            ("full.TIFF", "tiff"),
            ("full.btf", "tiff"),
            ("full.ome.tif", "tiff"),
            ("full.png", "png"),
            ("full.JPG", "jpeg"),
            ("full.jpeg", "jpeg"),
        ],
    )
    def test_maps_suffixes(self, name: str, expected: str) -> None:
        assert image_kind(Path("dir") / name) == expected
        assert image_kind(name) == expected

    @pytest.mark.parametrize("name", ["full.bmp", "full", "full.tif.gz"])
    def test_rejects_unsupported_suffixes(self, name: str) -> None:
        with pytest.raises(ValueError, match="fullres_image_file must be a TIFF/BigTIFF"):
            image_kind(name)


class TestValidatePreviewGrid:
    """Space Ranger dimensions allow rounding and padding on each preview axis."""

    @pytest.mark.parametrize(
        ("shape", "scale", "reference", "hires_scale"),
        [
            ((600, 540), 0.1, (6000, 5394), None),
            ((600, 540), 0.1, (6000, 5394), 1.0),
            ((576, 600), 0.051033426, (1921, 2000), 0.17011142),
            ((4, 2), 0.25, (7, 5), 0.5),
        ],
    )
    def test_rounding_or_padding(
        self,
        tmp_path: Path,
        shape: tuple[int, int],
        scale: float,
        reference: tuple[int, int],
        hires_scale: float | None,
    ) -> None:
        validate_preview_grid(
            shape,
            scale / (hires_scale or 1),
            reference,
            tolerance=1 if hires_scale is None else 1 + scale / hires_scale,
            reference_name="reference",
            context=_FULLRES_CONTEXT,
            path=ArtifactFile(tmp_path / "preview.png"),
        )

    @pytest.mark.parametrize(("shape", "scale"), [((600, 537), 0.1), ((597, 540), 0.1), ((600, 540), 1e308)])
    def test_incompatible_axis(self, tmp_path: Path, shape: tuple[int, int], scale: float) -> None:
        path = ArtifactFile(tmp_path / "preview.png")
        with pytest.raises(ReaderFormatError, match="hires image") as error:
            validate_preview_grid(
                shape,
                scale,
                (6000, 5394),
                tolerance=1,
                reference_name="hires image",
                context=_FULLRES_CONTEXT,
                path=path,
            )
        assert error.value.path == path


class TestMakeImageOptions:
    """Check dependencies specific to Visium image selection."""

    def test_series_requires_original_tiff(self) -> None:
        with pytest.raises(ValueError, match="TIFF-family"):
            _options("png", tiff_series=0)

    def test_scale_factors_require_fullres_image(self) -> None:
        with pytest.raises(ValueError, match="scale_factors require fullres_image_file"):
            _options(None, scale_factors=(2,))

        assert _options("png", scale_factors=(2,)).raster.scale_factors == (2,)
        assert _options(None, chunks=(1, 8, 8)).raster.chunks == (1, 8, 8)


class TestReadImages:
    """Build independent lazy image elements with exact axes, names and frames."""

    def test_reads_tiff_as_lazy_single_scale_cyx(self, tmp_path: Path) -> None:
        path = tmp_path / "full.tif"
        expected = np.arange(3 * 5 * 7, dtype=np.uint16).reshape(3, 5, 7)
        tifffile.imwrite(path, expected, metadata={"axes": "CYX"}, photometric="minisblack", tile=(16, 16))

        image = _read(path, _options(scale_factors=(), chunks=(1, 3, 4)))

        assert isinstance(image, DataArray)
        assert image.dims == ("c", "y", "x")
        assert image.shape == expected.shape
        assert image.dtype == expected.dtype
        assert image.chunksizes == {"c": (1, 1, 1), "y": (3, 2), "x": (4, 3)}
        transformations = get_transformation(image, get_all=True)
        assert isinstance(transformations, dict)
        assert set(transformations) == {"sample_pixels"}
        np.testing.assert_array_equal(image.data.compute(), expected)

    def test_rejects_scale_factors_beyond_the_image_extent(self, tmp_path: Path) -> None:
        path = tmp_path / "full.tif"
        tifffile.imwrite(path, np.zeros((5, 7), dtype=np.uint8))

        with pytest.raises(
            ValueError, match=r"scale factors \(2, 4\) exceed the spatial extent of the full-resolution"
        ):
            _read(path, _options(scale_factors=(2, 4)))

    def test_reads_grayscale_png_and_jpeg_as_single_channel(self, tmp_path: Path) -> None:
        png = tmp_path / "full.png"
        jpeg = tmp_path / "full.jpg"
        values = np.arange(5 * 7, dtype=np.uint8).reshape(5, 7)
        png.write_bytes(imagecodecs.png_encode(values))
        jpeg.write_bytes(imagecodecs.jpeg_encode(values))

        for path in (png, jpeg):
            image = _read(path)

            assert isinstance(image, DataArray)
            assert image.shape == (1, 5, 7)
            assert _channels(image) == [0]

    def test_rgb_jpeg_is_named_rgb(self, tmp_path: Path) -> None:
        path = tmp_path / "full.jpg"
        path.write_bytes(imagecodecs.jpeg_encode(np.zeros((5, 7, 3), dtype=np.uint8)))

        assert _channels(_read(path)) == ["r", "g", "b"]

    @pytest.mark.parametrize(
        ("photometric", "extrasamples", "ome", "expected"),
        [
            ("rgb", None, False, ["r", "g", "b"]),
            ("rgb", ("unassalpha",), False, ["r", "g", "b", "a"]),
            ("minisblack", None, False, [0, 1, 2]),
            ("rgb", None, True, ["r", "g", "b"]),
        ],
        ids=["rgb", "rgba", "minisblack-samples", "ome-rgb"],
    )
    def test_tiff_samples_are_rgb_only_when_declared(
        self,
        tmp_path: Path,
        photometric: Literal["rgb", "minisblack"],
        extrasamples: tuple[str, ...] | None,
        expected: list[object],
        *,
        ome: bool,
    ) -> None:
        path = tmp_path / "full.tif"
        samples = 3 if extrasamples is None else 4
        tifffile.imwrite(
            path,
            np.zeros((5, 7, samples), dtype=np.uint8),
            photometric=photometric,
            planarconfig="contig",
            extrasamples=extrasamples,
            ome=ome,
        )

        assert _channels(_read(path)) == expected

    @pytest.mark.parametrize("ome", [True, False])
    def test_four_channel_fluorescence_is_never_rgba(self, tmp_path: Path, *, ome: bool) -> None:
        path = tmp_path / "full.ome.tif"
        names = ["DAPI", "CD3", "CD8", "PanCK"]
        values = np.arange(4 * 5 * 7, dtype=np.uint16).reshape(4, 5, 7)
        metadata: dict[str, object] = {"axes": "CYX"}
        if ome:
            metadata["Channel"] = {"Name": names}
        tifffile.imwrite(path, values, ome=ome, photometric="minisblack", metadata=metadata)

        image = _read(path)

        assert _channels(image) == (names if ome else [0, 1, 2, 3])
        assert image.dtype == np.dtype(np.uint16)
        np.testing.assert_array_equal(image.data.compute(), values)

    def test_single_channel_ome_tiff_keeps_its_name(self, tmp_path: Path) -> None:
        path = tmp_path / "full.ome.tif"
        tifffile.imwrite(
            path, np.zeros((5, 7), dtype=np.uint16), ome=True, metadata={"axes": "YX", "Channel": {"Name": ["DAPI"]}}
        )

        assert _channels(_read(path)) == ["DAPI"]

    def test_axes_reinterpreted_as_channels_get_positions(self, tmp_path: Path) -> None:
        path = tmp_path / "full.ome.tif"
        tifffile.imwrite(path, np.zeros((3, 5, 7), dtype=np.uint16), ome=True, metadata={"axes": "ZYX"})

        image = _read(path, _options(data_axes="CYX"))

        assert image.shape == (3, 5, 7)
        assert _channels(image) == [0, 1, 2]

    # The shared CYX normalization tests every axis permutation; these check the reader's context.
    def test_unmappable_declared_axes_are_malformed_content(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = _fake_tiff(tmp_path, mocker, (2, 5, 7), ("z", "y", "x"))

        with pytest.raises(ReaderFormatError, match="absent from target_axes") as caught:
            _read(path)

        assert caught.value.context == _FULLRES_CONTEXT
        assert caught.value.path == path
        assert type(caught.value.__cause__) is ValueError

    def test_unmappable_data_axes_are_a_caller_error_with_context(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = _fake_tiff(tmp_path, mocker, (3, 5, 7), ("c", "y", "x"))

        with pytest.raises(ValueError, match="rank") as caught:
            _read(path, _options(data_axes="YX"))

        assert type(caught.value) is ValueError
        assert caught.value.__notes__ == [f"While handling {_FULLRES_CONTEXT.describe(path=path)}."]

    def test_data_axes_resolve_an_unknown_axis(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = _fake_tiff(tmp_path, mocker, (3, 5, 7), ("Q", "Y", "X"))

        image = _read(path, _options(data_axes="cyx"))

        assert image.shape == (3, 5, 7)
        assert _channels(image) == [0, 1, 2]

    @pytest.mark.parametrize("axes", [("Z", "C", "Y", "X"), ("Z", "S", "Y", "X")])
    def test_drops_named_singleton_dimensions(
        self, tmp_path: Path, mocker: MockerFixture, axes: tuple[str, ...]
    ) -> None:
        path = _fake_tiff(tmp_path, mocker, (1, 3, 5, 7), axes)

        image = _read(path)

        assert image.shape == (3, 5, 7)
        np.testing.assert_array_equal(image.data.compute(), np.arange(3 * 5 * 7).reshape(3, 5, 7))

    def test_requires_selection_for_multiple_tiff_series(self, tmp_path: Path) -> None:
        path = tmp_path / "series.tif"
        first = np.arange(35, dtype=np.uint8).reshape(5, 7)
        second = np.arange(99, dtype=np.uint16).reshape(9, 11)
        with tifffile.TiffWriter(path) as writer:
            writer.write(first, photometric="minisblack", metadata={"axes": "YX"})
            writer.write(second, photometric="minisblack", metadata={"axes": "YX"})

        with pytest.raises(ReaderFormatError, match="2 TIFF series") as caught:
            _read(path)
        assert caught.value.context == _FULLRES_CONTEXT
        assert caught.value.path == path
        assert caught.value.expected == "one TIFF series or an explicit tiff_series selection"

        selected = _read(path, _options(tiff_series=1))
        assert selected.dtype == second.dtype
        np.testing.assert_array_equal(selected.data.compute(), second[None])

    def test_out_of_range_series_names_the_image(self, tmp_path: Path) -> None:
        path = tmp_path / "full.tif"
        tifffile.imwrite(path, np.zeros((5, 7), dtype=np.uint8))

        with pytest.raises(IndexError) as caught:
            _read(path, _options(tiff_series=1))

        assert any("full-resolution image" in note for note in caught.value.__notes__)

    @pytest.mark.parametrize("compression", [None, "deflate"])
    def test_btf_is_lazy_serializable_and_partially_read(self, tmp_path: Path, compression: str | None) -> None:
        path = tmp_path / "full.btf"
        expected = np.arange(1_100 * 1_100, dtype=np.uint16).reshape(1_100, 1_100)
        tifffile.imwrite(
            path,
            expected,
            compression=compression,
            photometric="minisblack",
            metadata={"axes": "YX"},
            tile=(256, 256),
            bigtiff=True,
        )
        executed: list[object] = []

        with Callback(pretask=lambda key, *_: executed.append(key)):
            base = _read(path)

        assert not executed
        # This image fits within the automatic pyramid threshold.
        assert isinstance(base, DataArray)
        pickle.dumps(base.data.__dask_graph__())

        # Default 1024-pixel chunks span four native tiles along each spatial axis.
        source_tasks: list[str] = []
        with Callback(pretask=lambda key, *_: source_tasks.append(str(key))):
            crop = base.data[0, :8, :8].compute(scheduler="synchronous")
        np.testing.assert_array_equal(crop, expected[:8, :8])
        assert sum("spatialdata-io-tiff" in key for key in source_tasks) == 16
