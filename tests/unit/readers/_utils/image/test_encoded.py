"""Tests for shared delayed whole-frame graph plumbing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spatialdata_io.readers._utils.errors import RasterFormatError, SourceIdentity
from spatialdata_io.readers._utils.image._encoded import _EncodedHeader, encoded_result
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


class TestEncodedHeader:
    """Reject invalid allocation geometry without imposing a pixel limit."""

    @pytest.mark.parametrize("shape", [(0, 4), (-1, 4)])
    def test_rejects_nonpositive_dimensions(self, shape: tuple[int, int]) -> None:
        with pytest.raises(RasterFormatError, match="positive"):
            _EncodedHeader(shape, np.dtype(np.uint8), None)

    def test_rejects_platform_allocation_overflow(self) -> None:
        with pytest.raises(RasterFormatError, match="overflows"):
            _EncodedHeader((np.iinfo(np.intp).max, 1), np.dtype(np.uint16), None)


class TestEncodedResult:
    """Construct one deterministic whole-frame source task."""

    def test_builds_one_source_chunk_without_opening_path(self) -> None:
        metadata = _EncodedHeader(
            shape=(5, 7, 3),
            dtype=np.dtype(np.uint8),
            color="rgb",
        )

        path = ArtifactFile(Path("/not/opened/image.png"))
        context = SourceIdentity("test", "encoded image")
        result = encoded_result(path, "png", metadata, identity=context)

        assert result.axes == ("y", "x", "s")
        assert result.color == "rgb"
        assert result.data.chunks == ((5,), (7,), (3,))
        assert len(result.data.dask) == 1

        with pytest.raises(FileNotFoundError) as caught:
            result.data.compute(scheduler="synchronous")

        assert caught.value.filename == str(path)
        assert any(context.artifact in note for note in caught.value.__notes__)
