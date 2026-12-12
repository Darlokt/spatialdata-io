"""Physical coordinates use the same calibration for native sites and TIFF centres."""

from __future__ import annotations

import numpy as np

from spatialdata_io.readers.stereoseq._transforms import physical_positions, transformations


class TestTransformations:
    def test_aligns_pixel_centres_to_grid_sites(self) -> None:
        sites = np.array([[0, 0], [123, 456]], dtype=np.uint32)
        expected = physical_positions(sites, 715)
        np.testing.assert_allclose(expected, [[0, 0], [87.945, 326.04]])
        for raster in (True, False):
            transform = transformations(715, raster=raster)["global"]
            matrix = transform.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))
            xy = sites + 0.5 if raster else sites
            np.testing.assert_allclose((np.column_stack((xy, [1, 1])) @ matrix.T)[:, :2], expected)
