"""Integration tests for shared whole-frame task execution and resources."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cloudpickle
import dask.array as da
import imagecodecs
import numpy as np
import pytest
from dask import delayed

import spatialdata_io.readers._utils.image._encoded as encoded
from spatialdata_io.readers._utils.errors import RasterFormatError, SourceIdentity
from spatialdata_io.readers._utils.image.jpeg import read_jpeg
from spatialdata_io.readers._utils.image.png import read_png
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import Protocol

    from numpy.typing import NDArray
    from pytest_mock import MockerFixture

    from spatialdata_io.readers._utils.image.raster import LazyRaster

    type EncodedReader = Callable[..., LazyRaster]

    class ClosedResource(Protocol):
        """Resource exposing closure state after task execution."""

        @property
        def closed(self) -> bool: ...


_RASTER_CONTEXT = SourceIdentity("test", "raster")


def _write_encoded(path: Path, codec: str) -> None:
    source = np.arange(99, dtype=np.uint8).reshape(9, 11)
    payload = imagecodecs.png_encode(source) if codec == "png" else imagecodecs.jpeg8_encode(source)
    path.write_bytes(payload)


class TestEncodedResult:
    """Own one task-local memory map and validate forced decoder output."""

    @pytest.mark.parametrize(
        "case",
        [
            ("png", read_png, "png_decode", ".png"),
            ("jpeg", read_jpeg, "jpeg8_decode", ".jpg"),
        ],
    )
    def test_construction_is_lazy_and_small_slice_decodes_whole_frame_once(
        self,
        tmp_path: Path,
        mocker: MockerFixture,
        case: tuple[str, EncodedReader, str, str],
    ) -> None:
        codec, reader, decoder_name, suffix = case
        path = tmp_path / f"image{suffix}"
        _write_encoded(path, codec)
        spy = mocker.spy(encoded.imagecodecs, decoder_name)

        result = reader(ArtifactFile(path), identity=_RASTER_CONTEXT)

        assert spy.call_count == 0
        cloudpickle.dumps(result.data)
        result.data[:2, :3].compute(scheduler="synchronous")
        assert spy.call_count == 1
        mapped = spy.call_args.args[0]
        assert mapped.closed is True

    @pytest.mark.parametrize(("codec", "reader"), [("png", read_png), ("jpeg", read_jpeg)])
    def test_graph_can_share_a_codec_name_with_another_task(
        self, tmp_path: Path, codec: str, reader: EncodedReader
    ) -> None:
        path = tmp_path / f"image.{codec}"
        _write_encoded(path, codec)
        image = reader(ArtifactFile(path), identity=_RASTER_CONTEXT).data
        pixels = image.compute()
        zeros = np.zeros_like(pixels)
        other = da.from_delayed(delayed(zeros, name=codec), shape=zeros.shape, dtype=zeros.dtype)

        combined = da.stack([image, other]).compute()

        np.testing.assert_array_equal(combined, np.stack([pixels, zeros]), strict=True)

    def test_closes_memory_map_before_shape_validation_failure(
        self,
        tmp_path: Path,
        mocker: MockerFixture,
    ) -> None:
        path = tmp_path / "image.png"
        _write_encoded(path, "png")
        mapped_inputs: list[ClosedResource] = []

        def wrong_shape(mapped: ClosedResource) -> NDArray[np.uint8]:
            mapped_inputs.append(mapped)
            return np.zeros((1, 1), dtype=np.uint8)

        mocker.patch.object(encoded.imagecodecs, "png_decode", side_effect=wrong_shape)
        result = read_png(ArtifactFile(path), identity=_RASTER_CONTEXT)

        with pytest.raises(RasterFormatError, match="does not match"):
            result.data.compute(scheduler="synchronous")
        assert mapped_inputs
        assert mapped_inputs[0].closed is True

    def test_closes_memory_map_and_adds_context_after_decoder_failure(
        self,
        tmp_path: Path,
        mocker: MockerFixture,
    ) -> None:
        path = tmp_path / "image.jpg"
        _write_encoded(path, "jpeg")
        mapped_inputs: list[ClosedResource] = []

        def fail(mapped: ClosedResource) -> NDArray[np.uint8]:
            mapped_inputs.append(mapped)
            message = "decoder failed"
            raise RuntimeError(message)

        mocker.patch.object(encoded.imagecodecs, "jpeg8_decode", side_effect=fail)
        result = read_jpeg(ArtifactFile(path), identity=_RASTER_CONTEXT)

        with pytest.raises(RuntimeError, match="decoder failed") as caught:
            result.data.compute(scheduler="synchronous")
        assert any("JPEG source" in note for note in caught.value.__notes__)
        assert mapped_inputs
        assert mapped_inputs[0].closed is True
