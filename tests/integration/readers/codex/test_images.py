"""Stitched CODEX images, source axes, channel identities and bounded lazy reads."""

from __future__ import annotations

import pickle
from typing import TYPE_CHECKING

import numpy as np
import pytest
import tifffile
from dask.callbacks import Callback
from spatialdata.transformations import BaseTransformation, get_transformation
from xarray import DataArray, DataTree

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.codex import codex
from tests.integration.readers.codex._fixtures import (
    write_csv,
    write_image,
)

if TYPE_CHECKING:
    from pathlib import Path


class TestStitchedImages:
    """Check native and generated raster grids and values."""

    @pytest.mark.parametrize("compressed", [False, True])
    def test_image_dtype_chunks_and_values(self, tmp_path: Path, *, compressed: bool) -> None:
        """Retain source dtype, channels, transformations, and serialized graph values in default chunks."""
        write_csv(tmp_path / "cells.csv")
        image = write_image(tmp_path / "stitched.tif", compressed=compressed)

        result = codex(tmp_path)
        raster = result.images["fullres_image"]

        # The small fixture fits within the automatic pyramid threshold.
        assert isinstance(raster, DataArray)
        assert raster.dims == ("c", "y", "x")
        assert raster.shape == (2, 32, 40)
        assert raster.dtype == np.dtype(np.uint16)
        assert raster.coords["c"].to_numpy().tolist() == [0, 1]
        assert raster.data.chunks == ((1, 1), (32,), (40,))

        restored = pickle.loads(pickle.dumps(raster.data))  # noqa: S301, RUF100 - Only deserialize this test's own graph.
        np.testing.assert_array_equal(restored[:, 1:3, 2:5].compute(), image[:, 1:3, 2:5])

        transform = get_transformation(raster, to_coordinate_system="image_pixels")
        assert isinstance(transform, BaseTransformation)
        np.testing.assert_array_equal(transform.to_affine_matrix(("x", "y"), ("x", "y")), np.eye(3))

    def test_scale_factors_build_a_pyramid(self, tmp_path: Path) -> None:
        """Forward public pyramid factors and chunks to the stitched image."""
        write_csv(tmp_path / "cells.csv")
        image = write_image(tmp_path / "stitched.tif")

        result = codex(tmp_path, scale_factors=(2,), chunks=(1, 16, 16))
        pyramid = result.images["fullres_image"]

        assert isinstance(pyramid, DataTree)
        assert list(pyramid.children) == ["scale0", "scale1"]
        assert pyramid["scale0"]["image"].data.chunksize == (1, 16, 16)
        np.testing.assert_array_equal(pyramid["scale0"]["image"].data.compute(), image)
        assert pyramid["scale1"]["image"].shape == (2, 16, 20)

    def test_bounded_partial_tiff_decode(self, tmp_path: Path) -> None:
        """Decode only the stored tile needed by a small lazy image selection."""
        write_csv(tmp_path / "cells.csv")
        image = write_image(tmp_path / "stitched.tif", compressed=True)
        tasks: list[str] = []

        # Chunks equal to the 16-pixel stored tiles; default tiles would merge
        # every tile of a channel into one chunk.
        with Callback(pretask=lambda key, *_: tasks.append(str(key))):
            result = codex(tmp_path, chunks=(1, 16, 16), scale_factors=())

        assert not tasks
        raster = result.images["fullres_image"]
        with Callback(pretask=lambda key, *_: tasks.append(str(key))):
            crop = raster.data[0:1, 1:3, 2:5].compute(scheduler="synchronous")
        np.testing.assert_array_equal(crop, image[0:1, 1:3, 2:5])
        assert sum("spatialdata-io-tiff" in key for key in tasks) == 1

    def test_absolute_overrides_and_source_axes(self, tmp_path: Path) -> None:
        """Honor external file overrides, explicit axes, and requested output chunks."""
        root = tmp_path / "dataset"
        root.mkdir()
        write_csv(tmp_path / "cells.csv")
        image = write_image(tmp_path / "stack.tif")

        result = codex(
            root,
            cell_table_file=tmp_path / "cells.csv",
            fullres_image_file=tmp_path / "stack.tif",
            data_axes="CYX",
            chunks=(1, 8, 10),
            scale_factors=(),
        )
        raster = result.images["fullres_image"]

        assert raster.data.chunksize == (1, 8, 10)
        np.testing.assert_array_equal(raster.data[:, :2, :3].compute(), image[:, :2, :3])

    def test_multiseries_selection(self, tmp_path: Path) -> None:
        """Require an explicit series when multiple source images are available."""
        write_csv(tmp_path / "cells.csv")
        with tifffile.TiffWriter(tmp_path / "images.tif") as writer:
            writer.write(np.ones((8, 10), dtype=np.uint8), metadata={"axes": "YX"})
            writer.write(np.full((6, 7), 17, dtype=np.uint16), metadata={"axes": "YX"})

        with pytest.raises(ReaderFormatError, match="tiff_series"):
            codex(tmp_path, scale_factors=())

        result = codex(tmp_path, tiff_series=1, chunks=4, scale_factors=())
        raster = result.images["fullres_image"]

        assert raster.shape == (1, 6, 7)
        np.testing.assert_array_equal(raster.data.compute(), np.full((1, 6, 7), 17, dtype=np.uint16))

    @pytest.mark.parametrize(
        ("names", "expected"),
        [(["marker-z", "marker-a"], ["marker-z", "marker-a"]), (["CD3", "CD3"], ["Channel:0:0", "Channel:0:1"])],
    )
    def test_ome_channel_labels_and_singletons(self, tmp_path: Path, names: list[str], expected: list[str]) -> None:
        """Retain OME channel labels while removing only named singleton dimensions."""
        write_csv(tmp_path / "cells.csv")
        image = np.arange(2 * 8 * 10, dtype=np.uint16).reshape(1, 1, 2, 8, 10)
        tifffile.imwrite(
            tmp_path / "stitched.ome.tif",
            image,
            photometric="minisblack",
            metadata={"axes": "TZCYX", "Channel": {"Name": names}},
        )

        result = codex(tmp_path)
        raster = result.images["fullres_image"]

        assert raster.coords["c"].to_numpy().tolist() == expected
        np.testing.assert_array_equal(raster.data.compute(), image[0, 0])

    @pytest.mark.parametrize(
        ("photometric", "name", "data_axes", "expected"),
        [
            ("rgb", None, None, ["r", "g", "b"]),
            ("rgb", "H&E", None, ["r", "g", "b"]),
            ("rgb", "H&E", "YXC", ["r", "g", "b"]),
            ("minisblack", None, None, [f"Channel:0:0:sample:{index}" for index in range(3)]),
            ("minisblack", "H&E", "YXC", [f"H&E:sample:{index}" for index in range(3)]),
        ],
    )
    def test_ome_samples_follow_the_declared_colour_model(
        self, tmp_path: Path, photometric: str, name: str | None, data_axes: str | None, expected: list[str]
    ) -> None:
        """OME declares interleaved samples as one channel record; the TIFF declares whether they are RGB."""
        write_csv(tmp_path / "cells.csv")
        image = np.arange(8 * 10 * 3, dtype=np.uint8).reshape(8, 10, 3)
        tifffile.imwrite(
            tmp_path / "stitched.ome.tif",
            image,
            photometric=photometric,
            planarconfig="contig",
            metadata={"axes": "YXS"} if name is None else {"axes": "YXS", "Channel": {"Name": [name]}},
        )
        with tifffile.TiffFile(tmp_path / "stitched.ome.tif") as tiff:
            assert tiff.series[0].axes == "YXS"
            assert 'SamplesPerPixel="3"' in str(tiff.ome_metadata)

        result = codex(tmp_path, data_axes=data_axes)
        raster = result.images["fullres_image"]

        assert raster.dims == ("c", "y", "x")
        assert raster.dtype == np.uint8
        assert raster.coords["c"].to_numpy().tolist() == expected
        np.testing.assert_array_equal(raster.data.compute(), image.transpose(2, 0, 1))

    def test_rgba_ome_samples_are_named_with_alpha(self, tmp_path: Path) -> None:
        """ExtraSamples declares the fourth RGB sample as alpha."""
        write_csv(tmp_path / "cells.csv")
        image = np.arange(8 * 10 * 4, dtype=np.uint8).reshape(8, 10, 4)
        tifffile.imwrite(
            tmp_path / "stitched.ome.tif",
            image,
            photometric="rgb",
            extrasamples=["assocalpha"],
            metadata={"axes": "YXS"},
        )

        raster = codex(tmp_path).images["fullres_image"]

        assert raster.coords["c"].to_numpy().tolist() == ["r", "g", "b", "a"]
        np.testing.assert_array_equal(raster.data.compute(), image.transpose(2, 0, 1))
