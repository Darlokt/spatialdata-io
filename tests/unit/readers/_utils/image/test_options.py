"""Planar source selection and shared pyramid and chunk options with central defaults."""

from __future__ import annotations

import dask.array as da
import numpy as np
import pytest
from dask import delayed

from spatialdata_io._raster_defaults import DEFAULT_CHUNKS, DEFAULT_SCALE_FACTORS, DEFAULT_TILE_SIZE
from spatialdata_io.readers._utils.image.options import DEFAULT_RASTER, make_image_options, make_raster_options


class TestMakeImageOptions:
    """Planar readers share one validation order before any file inspection."""

    def test_defaults_leave_selection_to_the_file(self) -> None:
        options = make_image_options()

        assert options.data_axes is None
        assert options.tiff_series is None
        assert options.raster == DEFAULT_RASTER

    def test_owned_axes_and_factors(self) -> None:
        factors = [2]
        options = make_image_options(data_axes="CyX", tiff_series=0, scale_factors=factors, chunks=8)
        factors[0] = 4

        assert options.data_axes == "cyx"
        assert options.tiff_series == 0
        assert options.raster.scale_factors == (2,)
        assert options.raster.chunks == (8, 8, 8)

    def test_source_options_precede_raster_options(self) -> None:
        with pytest.raises(ValueError, match="data_axes"):
            make_image_options(data_axes="YY", tiff_series=-1, chunks=0)

        with pytest.raises(ValueError, match="tiff_series"):
            make_image_options(tiff_series=-1, chunks=0)

        with pytest.raises(ValueError, match="chunks"):
            make_image_options(chunks=0)


class TestMakeRasterOptions:
    """Options validate once, own the caller's factors and give explicit model chunks."""

    def test_defaults(self) -> None:
        options = make_raster_options()

        assert options == DEFAULT_RASTER
        assert options != make_raster_options(())
        assert options != make_raster_options(chunks=1024)
        assert DEFAULT_TILE_SIZE == 1024
        assert DEFAULT_CHUNKS == (1, DEFAULT_TILE_SIZE, DEFAULT_TILE_SIZE)
        assert DEFAULT_SCALE_FACTORS == "auto"
        assert options.scale_factors == "auto"
        assert options.chunks == (1, 1024, 1024)
        assert options.image_chunks() == {"c": 1, "y": DEFAULT_TILE_SIZE, "x": DEFAULT_TILE_SIZE}
        assert options.label_chunks() == {"y": DEFAULT_TILE_SIZE, "x": DEFAULT_TILE_SIZE}

    def test_requested_values(self) -> None:
        factors = [2, 4]

        options = make_raster_options(factors, (3, 256, 512))
        factors.append(8)

        assert options.scale_factors == (2, 4)
        # Non-square and channel-grouped chunks are valid explicit requests.
        assert options.image_chunks() == {"c": 3, "y": 256, "x": 512}
        assert options.label_chunks() == {"y": 256, "x": 512}
        # One integer size has the same single tuple representation.
        assert make_raster_options((), 64) == make_raster_options((), (64, 64, 64))
        assert make_raster_options((), 64).chunks == (64, 64, 64)

    def test_volume_chunks_use_the_same_spatial_sizes_for_images_and_labels(self) -> None:
        defaults = make_raster_options(chunks=None, allow_volume=True)
        assert defaults.image_chunks() == {"c": 1, "y": 1024, "x": 1024}
        assert defaults.image_chunks(volume=True) == {"c": 1, "z": 8, "y": 256, "x": 256}
        assert defaults.label_chunks(volume=True) == {"z": 8, "y": 256, "x": 256}
        assert make_raster_options(chunks=16, allow_volume=True).image_chunks(volume=True) == dict.fromkeys("czyx", 16)
        planar = make_raster_options(chunks=(2, 32, 64), allow_volume=True)
        assert planar.image_chunks(volume=True) == {"c": 2, "z": 8, "y": 32, "x": 64}

        options = make_raster_options(chunks=(2, 4, 8, 16), allow_volume=True)
        assert options.image_chunks(volume=True) == {"c": 2, "z": 4, "y": 8, "x": 16}
        assert options.label_chunks(volume=True) == {"z": 4, "y": 8, "x": 16}
        assert options.image_chunks() == {"c": 2, "y": 8, "x": 16}
        assert options.label_chunks() == {"y": 8, "x": 16}

    def test_four_sizes_require_volume_support(self) -> None:
        with pytest.raises(ValueError, match="three c, y, x sizes"):
            make_raster_options(chunks=(1, 2, 3, 4))
        with pytest.raises(ValueError, match="four c, z, y, x sizes"):
            make_raster_options(chunks=(1, 0, 3, 4), allow_volume=True)

    @pytest.mark.parametrize(
        ("scale_factors", "chunks", "error", "match"),
        [
            ("22", DEFAULT_CHUNKS, TypeError, "sequence"),
            (2, DEFAULT_CHUNKS, TypeError, "sequence"),
            ([2.0], DEFAULT_CHUNKS, TypeError, "integers"),
            ([True], DEFAULT_CHUNKS, TypeError, "integers"),
            ([1], DEFAULT_CHUNKS, ValueError, "at least 2"),
            ((), 0, ValueError, "positive"),
            ((), (1, 2), ValueError, "three"),
            ((), (1, 0, 2), ValueError, "positive"),
            ((), True, TypeError, "positive integer"),
            ((), (1, 2.0, 3), TypeError, "positive integer"),
            ((), [1, 2, 3], TypeError, "positive integer"),
            ((), None, TypeError, "positive integer"),
        ],
        ids=[
            "text",
            "scalar",
            "float-factor",
            "bool-factor",
            "factor-one",
            "zero",
            "two-sizes",
            "zero-size",
            "bool-chunks",
            "float-size",
            "list",
            "none",
        ],
    )
    def test_invalid_options(self, scale_factors: object, chunks: object, error: type[Exception], match: str) -> None:
        with pytest.raises(error, match=match):
            make_raster_options(scale_factors, chunks)  # pyrefly: ignore[bad-argument-type] - Invalid runtime inputs.


class TestImageScaleFactors:
    """Generated levels must keep at least one sample on every spatial axis."""

    @pytest.mark.parametrize(("factors", "shape"), [((), (1, 1, 1)), ((2, 2), (1, 4, 9)), ((4,), (2, 7, 4))])
    def test_accepts_factors_within_the_extent(self, factors: tuple[int, ...], shape: tuple[int, ...]) -> None:
        options = make_raster_options(factors)
        assert options.image_scale_factors(da.zeros(shape, chunks=shape), element="an image") == (list(factors) or None)

    @pytest.mark.parametrize(
        ("shape", "expected"),
        [
            ((50, 6, 12), None),
            ((50, 7, 13), [{"y": 2, "x": 2}]),
            ((50, 1, 25), [{"y": 1, "x": 2}]),
            ((50, 7, 26), [{"y": 2, "x": 2}, {"y": 1, "x": 2}]),
        ],
        ids=["at-threshold", "odd-edges", "thin-axis", "unequal-levels"],
    )
    def test_auto_uses_spatial_output_chunks_without_reading_pixels(
        self, shape: tuple[int, ...], expected: list[dict[str, int]] | None
    ) -> None:
        data = da.from_delayed(_fail_if_computed(), shape=shape, dtype=np.uint8)
        options = make_raster_options("auto", (1, 4, 8))
        assert options.image_scale_factors(data, element="an image") == expected

    def test_default_auto_uses_volume_extents_and_default_chunks(self) -> None:
        options = make_raster_options(chunks=None, allow_volume=True)
        shape = (24, 384, 512)
        levels = [{"z": 2, "y": 1, "x": 2}]
        image = da.from_delayed(_fail_if_computed(), shape=(1, *shape), dtype=np.uint16)
        labels = da.from_delayed(_fail_if_computed(), shape=shape, dtype=np.uint32)

        assert options.image_scale_factors(image, element="image") == levels
        assert options.label_scale_factors(labels, element="labels") == levels

    def test_auto_uses_volume_chunk_sizes(self) -> None:
        data = da.from_delayed(_fail_if_computed(), shape=(1, 3, 5, 28), dtype=np.uint16)
        options = make_raster_options("auto", (1, 2, 4, 8), allow_volume=True)
        factors = options.image_scale_factors(data, element="volume")
        assert factors == [{"z": 1, "y": 1, "x": 2}, {"z": 1, "y": 1, "x": 2}]

    def test_rejects_factors_beyond_the_smaller_extent_without_computing(self) -> None:
        data = da.from_delayed(_fail_if_computed(), shape=(2, 3, 9), dtype=np.uint8)

        with pytest.raises(ValueError, match=r"scale factors \(2, 2\) exceed the spatial extent of an image \(3 x 9"):
            make_raster_options((2, 2)).image_scale_factors(data, element="an image")

    def test_z_limits_generated_volume(self) -> None:
        data = da.from_delayed(_fail_if_computed(), shape=(1, 3, 5, 7), dtype=np.uint16)
        with pytest.raises(ValueError, match=r"3 x 5 x 7 pixels"):
            make_raster_options((2, 2)).image_scale_factors(data, element="volume")


class TestLabelScaleFactors:
    """Generated label levels must keep IDs exact and at least one pixel."""

    @pytest.mark.parametrize("dtype", [np.uint8, np.int16, np.uint32, np.int32])
    def test_accepts_labels_of_at_most_32_bits(self, dtype: type[np.integer]) -> None:
        labels = da.zeros((4, 4), dtype=dtype)
        assert make_raster_options((2,)).label_scale_factors(labels, element="labels") == [2]
        assert make_raster_options("auto", 2).label_scale_factors(labels, element="labels") == [{"y": 2, "x": 2}]

    @pytest.mark.parametrize("dtype", [np.uint64, np.int64])
    def test_rejects_wide_labels_only_with_generated_levels(self, dtype: type[np.integer]) -> None:
        labels = da.zeros((4, 4), dtype=dtype)
        assert make_raster_options().label_scale_factors(labels, element="labels") is None
        assert make_raster_options("auto", 4).label_scale_factors(labels, element="labels") is None

        with pytest.raises(ValueError, match=rf"<=32-bit labels; cell labels has {np.dtype(dtype)} labels"):
            make_raster_options((2,)).label_scale_factors(labels, element="cell labels")
        assert make_raster_options(chunks=2).label_scale_factors(labels, element="cell labels") is None

    def test_rejects_factors_beyond_the_extent(self) -> None:
        with pytest.raises(ValueError, match=r"exceed the spatial extent of labels \(1 x 8 pixels\)"):
            make_raster_options((2,)).label_scale_factors(da.zeros((1, 8), dtype=np.uint16), element="labels")


@delayed
def _fail_if_computed() -> np.ndarray:
    message = "pyramid validation computed pixels"
    raise AssertionError(message)
