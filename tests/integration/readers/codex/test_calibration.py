"""Registration of CODEX images and cell positions in physical and pixel frames."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import tifffile
from dask.callbacks import Callback
from spatialdata import read_zarr
from spatialdata.transformations import Affine, BaseTransformation, get_transformation

from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.codex import codex
from tests._assertions import json_object, numeric_array
from tests.integration._coordinates import check_mapping
from tests.integration.readers.codex._fixtures import (
    cell_frame,
    experiment_metadata,
    write_csv,
    write_fcs,
    write_image,
)


class TestCodexCalibration:
    """Calibrate the proved table frame and explicitly register selected images."""

    @pytest.mark.parametrize("size_x", [4, 5])
    def test_ome_dimensions_must_describe_the_calibrated_grid(self, tmp_path: Path, size_x: int) -> None:
        path = tmp_path / "stitched.ome.tif"
        pixels = np.arange(12, dtype=np.uint8).reshape(3, 4)
        tifffile.imwrite(
            path,
            pixels,
            photometric="minisblack",
            metadata={"axes": "YX", "PhysicalSizeX": 0.5, "PhysicalSizeY": 2.0},
        )
        if size_x != 4:
            description = tifffile.tiffcomment(path)
            assert isinstance(description, str)
            tifffile.tiffcomment(path, description.replace('SizeX="4"', f'SizeX="{size_x}"'))
            with pytest.raises(ReaderFormatError, match=r"OME X dimension 5.*base raster") as caught:
                codex(tmp_path, elements=("fullres_image",), scale_factors=())
            assert any(str(path) in note for note in caught.value.__notes__)
            return

        executed: list[object] = []
        with Callback(pretask=lambda key, *_: executed.append(key)):
            image = codex(tmp_path, elements=("fullres_image",), scale_factors=()).images["fullres_image"]
        assert not executed
        transform = get_transformation(image, to_coordinate_system="global")
        assert isinstance(transform, BaseTransformation)
        np.testing.assert_array_equal(
            transform.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")),
            np.diag([0.5, 2.0, 1.0]),
        )
        np.testing.assert_array_equal(image.data.compute(), pixels[None])

    @pytest.mark.parametrize(("pitch", "problem"), [(5e-324, "inverse"), (1e308, "extent")])
    def test_unrepresentable_ome_grid(self, tmp_path: Path, pitch: float, problem: str) -> None:
        path = tmp_path / "stitched.ome.tif"
        tifffile.imwrite(
            path,
            np.zeros((3, 4), dtype=np.uint8),
            photometric="minisblack",
            metadata={"axes": "YX", "PhysicalSizeX": pitch, "PhysicalSizeY": 2.0},
        )
        with pytest.raises(ReaderFormatError, match=problem) as caught:
            codex(path, scale_factors=())
        assert any(str(path) in note for note in caught.value.__notes__)

    def test_registered_image_extent_must_be_finite(self, tmp_path: Path) -> None:
        write_csv(tmp_path / "cells.csv")
        write_image(tmp_path / "stitched.tif")
        xy = ("x", "y")
        # Each axis alone fits. The scaled far corner of this 40 x 32 grid overflows.
        mapping = Affine(np.array([[5e306, 6e306, 0], [0, 1, 0], [0, 0, 1]]), xy, xy)
        with pytest.raises(ValueError, match=r"image_to_table.*extent"):
            codex(tmp_path, table_pixel_size_um=0.5, image_to_table=mapping)

    @pytest.mark.parametrize(
        ("table_pixel_size_um", "native_scale"),
        [(1e-300, 1e-30), (1e200, 1e200), (1e-300, 1e-10)],
        ids=["underflow", "overflow", "inverse_overflow"],
    )
    def test_rejects_unrepresentable_physical_image_registration(
        self, tmp_path: Path, table_pixel_size_um: float, native_scale: float
    ) -> None:
        write_csv(tmp_path / "cells.csv", cell_frame().assign(x=1.0, y=1.0))
        write_image(tmp_path / "stitched.tif")
        mapping = Affine(np.diag([native_scale, native_scale, 1.0]), input_axes=("x", "y"), output_axes=("x", "y"))

        with pytest.raises(ValueError, match="finite and invertible"):
            codex(tmp_path, table_pixel_size_um=table_pixel_size_um, image_to_table=mapping)

    @pytest.mark.parametrize(("source_format", "factor"), [("csv", 2), ("fcs", 1)])
    def test_calibrated_landmarks(self, tmp_path: Path, source_format: str, factor: int) -> None:
        (write_csv if source_format == "csv" else write_fcs)(tmp_path / f"cells.{source_format}")
        write_image(tmp_path / "stitched.tif")
        # Explicit caller mapping includes a crop origin and vertical reflection.
        mapping = Affine(
            np.asarray([[factor, 0, 10], [0, -factor, 40], [0, 0, 1]], dtype=np.float64),
            input_axes=("x", "y"),
            output_axes=("x", "y"),
        )
        tasks: list[str] = []
        with Callback(pretask=lambda key, *_: tasks.append(str(key))):
            result = codex(tmp_path, table_pixel_size_um=0.5, image_to_table=mapping)
        assert not tasks
        np.testing.assert_array_equal(mapping.matrix, [[factor, 0, 10], [0, -factor, 40], [0, 0, 1]])
        table = result.tables["table"]
        np.testing.assert_array_equal(table.obsm["spatial"], [[10, 0.75], [1.25, 15], [6.5, 4]])
        assert isinstance(table.obs, pd.DataFrame)
        np.testing.assert_array_equal(table.obs[["x", "y"]].to_numpy(), [[20, 1.5], [2.5, 30], [13, 8]])
        assert set(table.obsm) == {"spatial"}
        assert numeric_array(table.obsm["spatial"]).dtype == np.float64
        circle_transform = get_transformation(result.shapes["cell_circles"], to_coordinate_system="global")
        image_transform = get_transformation(result.images["fullres_image"], to_coordinate_system="global")
        assert isinstance(circle_transform, BaseTransformation)
        assert isinstance(image_transform, BaseTransformation)
        np.testing.assert_array_equal(circle_transform.to_affine_matrix(("x", "y"), ("x", "y")), np.diag([0.5, 0.5, 1]))
        # Raster point (1.5, 2.5) maps independently to table (10+1.5*f, 40-2.5*f).
        actual = image_transform.to_affine_matrix(("x", "y"), ("x", "y")) @ [1.5, 2.5, 1]
        np.testing.assert_array_equal(actual, [5 + 0.75 * factor, 20 - 1.25 * factor, 1])
        assert result.shapes["cell_circles"]["radius"].tolist() == [1, 1, 1]

    @pytest.mark.parametrize(("absolute", "version"), [(False, "1.7.0.6"), (True, "2031.4.0-beta.2")])
    def test_explicit_experiment_association(self, tmp_path: Path, version: str, *, absolute: bool) -> None:
        write_csv(tmp_path / "cells.csv")
        sidecar = tmp_path / "experiment.json"
        sidecar.write_text(json.dumps(experiment_metadata(version)))
        selected = sidecar if absolute else Path("experiment.json")
        result = codex(tmp_path, experiment_file=selected)
        np.testing.assert_array_equal(result.tables["table"].obsm["spatial"], [[10, 0.75], [1.25, 15], [6.5, 4]])
        assert json_object(result.attrs, "spatialdata_io", "dataset", "source", "experiment")["version"] == version
        calibration = result.tables["table"].uns[POSITIONS_KEY]["coordinates"]["spatial"]["calibration"]["global"]
        assert calibration.startswith("Caller-associated Akoya experiment")
        with pytest.raises(ValueError, match="conflicts"):
            codex(tmp_path, experiment_file=selected, table_pixel_size_um=0.6)
        matching = codex(tmp_path, experiment_file=selected, table_pixel_size_um=0.5)
        assert json_object(matching.attrs, "spatialdata_io", "dataset", "source", "experiment")["version"] == version
        result = codex(tmp_path, table_pixel_size_um=0.5)
        assert "format_version" not in json_object(result.attrs, "spatialdata_io")

    def test_no_automatic_sidecar_or_image_association(self, tmp_path: Path) -> None:
        write_csv(tmp_path / "cells.csv")
        write_image(tmp_path / "stitched.tif")
        (tmp_path / "experiment.json").write_text(json.dumps(experiment_metadata()))
        result = codex(tmp_path, table_pixel_size_um=0.5)
        frames = get_transformation(result.images["fullres_image"], get_all=True)
        assert isinstance(frames, dict)
        assert set(frames) == {"image_pixels"}
        assert "spatial" not in codex(tmp_path).tables["table"].obsm

    def test_mapping_requires_image(self, tmp_path: Path) -> None:
        write_csv(tmp_path / "cells.csv")
        with pytest.raises(ValueError, match="an image reference"):
            codex(tmp_path, image_to_table=Affine(np.eye(3), input_axes=("x", "y"), output_axes=("x", "y")))

    @pytest.mark.parametrize("storage", ["h5ad", "zarr", "spatialdata"])
    def test_position_persistence(self, tmp_path: Path, storage: str) -> None:
        source = tmp_path / "source"
        source.mkdir()
        write_csv(source / "cells.csv")
        result = codex(source, table_pixel_size_um=0.5)
        table = result.tables["table"]
        destination = tmp_path / f"positions.{storage}"
        if storage == "h5ad":
            table.write_h5ad(destination)
            loaded = ad.read_h5ad(destination)
        elif storage == "zarr":
            table.write_zarr(destination)
            loaded = ad.read_zarr(destination)
        else:
            result.write(destination)
            loaded = read_zarr(destination).tables["table"]
        np.testing.assert_array_equal(loaded.obsm["spatial"], table.obsm["spatial"])
        assert loaded.uns[POSITIONS_KEY]["coordinates"]["spatial"]["frame"] == "global"
        assert set(loaded.uns[POSITIONS_KEY]["coordinates"]["spatial"]["calibration"]) == {"global"}
        np.testing.assert_array_equal(loaded[[True, False, True]].obsm["spatial"], [[10, 0.75], [6.5, 4]])

    def test_native_registration_owns_coefficients(self, tmp_path: Path) -> None:
        write_csv(tmp_path / "cells.csv")
        write_image(tmp_path / "stitched.tif")
        xy = ("x", "y")
        mapping = Affine(np.array([[0, -1, 10], [2, 0, 20], [0, 0, 1]]), xy, xy)
        result = codex(tmp_path, image_to_table=mapping)
        mapping.matrix[0, 2] = 1700

        assert "spatial" not in result.tables["table"].obsm
        placement = get_transformation(result.images["fullres_image"], "table_pixels")
        check_mapping(placement, [[2, 3]], [[7, 24]])

    @pytest.mark.parametrize(("circles_only", "x"), [(True, -20.0), (False, 20.0)])
    def test_physical_overflow(self, tmp_path: Path, x: float, *, circles_only: bool) -> None:
        write_csv(tmp_path / "cells.csv", cell_frame().assign(x=x, y=0))
        with np.errstate(over="raise"), pytest.raises(ValueError, match="nonfinite physical"):
            codex(tmp_path, elements=("cell_circles",) if circles_only else None, table_pixel_size_um=1e308)
