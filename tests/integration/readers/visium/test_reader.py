"""Read, register and persist synthetic Visium layouts through Python and the CLI."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Literal

import imagecodecs
import numpy as np
import pandas as pd
import pytest
import tifffile
from anndata import read_h5ad
from anndata.tests.helpers import assert_equal
from click.testing import CliRunner
from dask.callbacks import Callback
from scipy import sparse
from spatialdata import SpatialData, read_zarr, transform
from spatialdata.models import get_table_keys
from spatialdata.testing import assert_spatial_data_objects_are_identical
from spatialdata.transformations import BaseTransformation, get_transformation
from xarray import DataArray, DataTree

from spatialdata_io import __version__
from spatialdata_io._cli.commands.visium import visium_command
from spatialdata_io.readers._utils.errors import RasterFormatError, ReaderFormatError
from spatialdata_io.readers.visium import visium
from tests._assertions import json_object
from tests._fixtures.positions import assert_position_roundtrip
from tests.integration._coordinates import check_grid, check_mapping
from tests.integration._elements import check_all_products
from tests.integration._guides import run_guide
from tests.integration.readers.visium._fixtures import (
    _gzip,
    _write_calibrated_grid,
    _write_h5,
    _write_mex,
    _write_spatial,
    write_spots,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from geopandas import GeoDataFrame

    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from tests.integration._docstrings import RunDocstring


def _affine_matrix(element: DataArray | DataTree | GeoDataFrame, coordinate_system: str) -> np.ndarray:
    """Express a model transform in the spatial axes shared by circles and images."""
    transformation = get_transformation(element, to_coordinate_system=coordinate_system)
    assert isinstance(transformation, BaseTransformation)
    return np.asarray(transformation.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")))


def _xy_transforms(element: DataArray | DataTree | GeoDataFrame) -> dict[str, np.ndarray]:
    """Compare every spatial frame even when Zarr adds an identity channel axis."""
    transforms = get_transformation(element, get_all=True)
    assert isinstance(transforms, dict)
    return {frame: _affine_matrix(element, frame) for frame in transforms}


def _check_spot_frames(data: SpatialData) -> None:
    """Follow full-resolution barcode positions through the 1/2 and 1/4 PNG previews."""
    circles = data.shapes["spot_circles"]
    xy = np.column_stack((circles.geometry.x, circles.geometry.y))
    pixels = np.array([[20, 10], [40, 30], [60, 50]])
    np.testing.assert_array_equal(xy, pixels)
    # The three barcodes are collinear. Include the grid origin to distinguish both axes.
    xy = np.vstack(((0, 0), xy))
    pixels = np.vstack(((0, 0), pixels))
    check_mapping(get_transformation(circles, "sample_pixels"), xy, pixels)
    check_grid(data.images["fullres_image"], "sample_pixels", first=(0.5, 0.5), spacing=(1, 1))
    if "global" in data.coordinate_systems:
        check_mapping(get_transformation(circles, "global"), xy, pixels * 0.5)
    for name, step in (("hires", 2), ("lowres", 4)):
        frame = f"sample_{name}_pixels"
        image = data.images[f"{name}_image"]
        check_grid(image, frame, first=(0.5, 0.5), spacing=(1, 1))
        check_grid(image, "sample_pixels", first=(step / 2, step / 2), spacing=(step, step))
        check_mapping(get_transformation(circles, frame), xy, pixels / step)


def _assert_table_contract(result: SpatialData) -> None:
    table = result.tables["table"]
    assert isinstance(table.X, sparse.csr_array)
    assert not isinstance(table.X, sparse.spmatrix)
    assert table.X.format == "csr"
    assert table.X.shape == (3, 3)
    assert table.X.dtype == np.float32
    np.testing.assert_array_equal(table.X.indptr, [0, 2, 3, 6])
    np.testing.assert_array_equal(table.X.indices, [0, 2, 1, 0, 1, 2])
    np.testing.assert_array_equal(table.X.data, [1, 5, 2, 3, 4, 6])

    assert table.obs_names.tolist() == ["barcode-a", "barcode-b", "barcode-c"]
    assert table.var_names.tolist() == ["gene-a", "gene-b", "protein-a"]
    assert table.var["gene_ids"].tolist() == ["gene-id-a", "gene-id-b", "antibody-id"]
    assert table.var["feature_types"].tolist() == ["Gene Expression", "Gene Expression", "Antibody Capture"]
    assert table.obs["in_tissue"].tolist() == [1, 1, 1]
    assert table.obs["spot_id"].tolist() == ["barcode-a", "barcode-b", "barcode-c"]
    assert table.obs["region"].tolist() == ["spot_circles"] * 3
    np.testing.assert_array_equal(table.obsm["spatial_pixels"], np.asarray([[20, 10], [40, 30], [60, 50]]))

    assert table.uns["spatial"]["sample"]["scalefactors"]["fiducial_diameter_fullres"] == 8.0
    assert get_table_keys(table) == ("spot_circles", "region", "spot_id")


def _check_staged_conversion(root: Path, args: list[str], expected: SpatialData, *, dataset_id: str) -> None:
    """Compare the CLI store with Python after moving the staged dataset out of reach."""
    # Snapshot the tiny lazy images while their source files still exist.
    pixels = {}
    transforms = {}
    for key, image in expected.images.items():
        assert isinstance(image, DataArray)
        pixels[key] = image.to_numpy()
        transforms[key] = _xy_transforms(image)
    circles = expected.shapes["spot_circles"]
    circle_transforms = _xy_transforms(circles)

    output = root.with_name("out.zarr")
    result = CliRunner().invoke(visium_command, ["-i", root.name, "-o", output.name, *args])
    assert result.exit_code == 0, (result.output, result.exception)
    root.rename(root.with_name("removed input"))

    restored = SpatialData.read(output)
    assert restored.attrs == expected.attrs
    assert set(restored.coordinate_systems) == {
        f"{dataset_id}_pixels",
        f"{dataset_id}_hires_pixels",
        f"{dataset_id}_lowres_pixels",
    }
    assert restored.shapes.keys() == expected.shapes.keys()
    assert restored.tables.keys() == expected.tables.keys()
    assert restored.images.keys() == pixels.keys()
    for key, image in restored.images.items():
        assert isinstance(image, DataArray)
        np.testing.assert_array_equal(image.to_numpy(), pixels[key], strict=True)
        np.testing.assert_equal(_xy_transforms(image), transforms[key])

    actual = restored.shapes["spot_circles"]
    assert actual.index.tolist() == circles.index.tolist()
    np.testing.assert_array_equal(actual.geometry, circles.geometry)
    np.testing.assert_array_equal(actual.radius, circles.radius)
    np.testing.assert_equal(_xy_transforms(actual), circle_transforms)

    table = restored.tables["table"]
    assert get_table_keys(table) == ("spot_circles", "region", "spot_id")
    assert table.obs["spot_id"].tolist() == actual.index.tolist()
    assert isinstance(table.X, sparse.csr_array | sparse.csr_matrix)
    assert_equal(table, expected.tables["table"], exact=True)


class TestVisium:
    @pytest.mark.parametrize(
        ("counts_kind", "position_version"),
        [("h5", "v1"), ("mex_gz", "v2"), ("mex_plain", "v1_headered")],
    )
    def test_exact_scientific_contract(
        self,
        tmp_path: Path,
        counts_kind: Literal["h5", "mex_gz", "mex_plain"],
        position_version: Literal["v1", "v1_headered", "v2"],
    ) -> None:
        if counts_kind == "h5":
            _write_h5(tmp_path / "filtered_feature_bc_matrix.h5")
            dataset_id = None
        else:
            _write_mex(tmp_path / "filtered_feature_bc_matrix", compressed=counts_kind == "mex_gz")
            dataset_id = "sample"

        _write_spatial(tmp_path, version=position_version)
        fullres = tmp_path / "fullres.tif"
        fullres_data = np.arange(3 * 6 * 8, dtype=np.uint16).reshape(3, 6, 8)
        tifffile.imwrite(fullres, fullres_data, metadata={"axes": "CYX"}, photometric="minisblack", tile=(16, 16))

        result = visium(
            tmp_path,
            dataset_id=dataset_id,
            fullres_image_file=fullres,
            scale_factors=(2,),
            chunks=(1, 3, 4),
        )

        assert set(result.images) == {"fullres_image", "hires_image", "lowres_image"}
        assert set(result.shapes) == {"spot_circles"}
        assert set(result.tables) == {"table"}
        # Without a verifiable calibration no element is placed in micrometres.
        assert sorted(result.coordinate_systems) == ["sample_hires_pixels", "sample_lowres_pixels", "sample_pixels"]

        dataset: dict[str, JsonValue] = {"dataset_id": "sample"}
        if counts_kind == "h5":
            dataset["source"] = {"spaceranger_version": "9.9.9", "count_matrix": {"format_version": 2}}
        assert result.attrs == {
            "spatialdata_io": {"reader": "visium", "package_version": __version__, "dataset": dataset}
        }

        full_pyramid = result.images["fullres_image"]
        assert isinstance(full_pyramid, DataTree)
        assert list(full_pyramid.children) == ["scale0", "scale1"]
        assert full_pyramid["scale1"]["image"].shape == (3, 3, 4)

        full_image = full_pyramid["scale0"]["image"]
        assert full_image.dims == ("c", "y", "x")
        assert full_image.shape == (3, 6, 8)
        assert full_image.dtype == np.dtype(np.uint16)
        assert full_image.chunksizes == {"c": (1, 1, 1), "y": (3, 3), "x": (4, 4)}
        np.testing.assert_array_equal(full_image.data.compute(), fullres_data)

        hires = result.images["hires_image"]
        assert isinstance(hires, DataArray)
        assert hires.shape == (3, 4, 5)
        assert hires.chunksizes == {"c": (1, 1, 1), "y": (3, 1), "x": (4, 1)}
        np.testing.assert_array_equal(_affine_matrix(hires, "sample_pixels"), np.diag([2.0, 2.0, 1.0]))

        circles = result.shapes["spot_circles"]
        assert circles.index.tolist() == ["barcode-a", "barcode-b", "barcode-c"]
        assert circles.index.name == "spot_id"
        np.testing.assert_array_equal(circles.geometry.x, np.asarray([20.0, 40.0, 60.0]))
        np.testing.assert_array_equal(circles.geometry.y, np.asarray([10.0, 30.0, 50.0]))
        np.testing.assert_array_equal(circles["radius"], np.asarray([3.0, 3.0, 3.0]))

        _assert_table_contract(result)

    @pytest.mark.cli
    @pytest.mark.parametrize("explicit", [False, True], ids=["defaults", "selected"])
    def test_staged_cli_matches_python(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, explicit: bool
    ) -> None:
        """Convert both the default slide and a selection that skips a broken preview."""
        root = tmp_path / "staged input"
        root.mkdir()
        write_spots(root, version="v1")
        monkeypatch.chdir(tmp_path)

        args = []
        if explicit:
            (root / "filtered_feature_bc_matrix.h5").rename(root / "matrix.h5")
            (root / "spatial/tissue_lowres_image.png").write_bytes(b"broken")
            original = np.arange(80, dtype=np.uint8).reshape(8, 10)
            (root / "original.png").write_bytes(imagecodecs.png_encode(original))

            # Relative overrides must ignore conflicting paths in the task directory.
            (tmp_path / "original.png").mkdir()
            (tmp_path / "matrix.h5").mkdir()
            expected = visium(
                root,
                elements=("spots", "fullres_image", "hires_image"),
                dataset_id="slide",
                counts_source="matrix.h5",
                fullres_image_file="original.png",
            )
            args.extend(["--elements", "hires_image", "--elements", "fullres_image", "--elements", "spots"])
            args.extend(["--dataset-id", "slide", "--counts-source", "matrix.h5"])
            args.extend(["--fullres-image-file", "original.png"])
            assert set(expected.images) == {"hires_image", "fullres_image"}
            dataset = json_object(expected.attrs, "spatialdata_io", "dataset")
            assert dataset["dataset_id"] == "slide"
            assert dataset["library_id"] == "sample"
        else:
            expected = visium(root)
            assert set(expected.images) == {"hires_image", "lowres_image"}

        _check_staged_conversion(root, args, expected, dataset_id="slide" if explicit else "sample")

    @pytest.mark.cli
    def test_cli_missing_required_preview(self, tmp_path: Path) -> None:
        """Report the missing preview itself and leave no partial store."""
        _write_spatial(tmp_path, version="v1")
        missing = tmp_path / "spatial/tissue_hires_image.png"
        missing.unlink()
        output = tmp_path / "missing.zarr"

        failed = CliRunner().invoke(
            visium_command, ["-i", str(tmp_path), "-o", str(output), "--elements", "hires_image"]
        )
        assert failed.exit_code != 0
        assert isinstance(failed.exception, FileNotFoundError)
        assert failed.exception.filename == str(missing)
        assert not output.exists()

    def test_store_roundtrip_preserves_public_elements(self, tmp_path: Path) -> None:
        source = tmp_path / "source"
        source.mkdir()
        write_spots(source)
        fullres = source / "fullres.tif"
        tifffile.imwrite(fullres, np.arange(48, dtype=np.uint16).reshape(6, 8), metadata={"axes": "YX"})
        result = visium(source, fullres_image_file=fullres.name)
        store = tmp_path / "result.zarr"

        assert_position_roundtrip(result.tables["table"], tmp_path / "positions")
        result.write(store)
        restored = SpatialData.read(store)

        for data in (result, restored):
            _check_spot_frames(data)
            assert "global" not in data.coordinate_systems
            assert set(data.tables["table"].obsm) == {"spatial_pixels"}
        assert restored.attrs == result.attrs
        assert restored.tables["table"].uns["spatial"]["sample"]["metadata"]["software_version"] == "spaceranger-9.9.9"
        assert set(restored.images) == {"fullres_image", "hires_image", "lowres_image"}
        # The full-resolution fixture fits within the automatic pyramid threshold.
        assert isinstance(restored.images["fullres_image"], DataArray)
        assert set(restored.shapes) == {"spot_circles"}
        assert restored.tables["table"].shape == (3, 3)

    @pytest.mark.parametrize(("prefix", "legacy_gzip"), [("sample_", False), ("", True)])
    def test_modern_mex_ignores_legacy_features(self, tmp_path: Path, prefix: str, *, legacy_gzip: bool) -> None:
        """A plausible legacy file must never relabel the mixed-compression matrix."""
        mex = tmp_path / "filtered_feature_bc_matrix"
        _write_mex(mex, compressed=False)
        _gzip(mex / "barcodes.tsv")
        _gzip(mex / "matrix.mtx")
        if prefix:
            for member in list(mex.iterdir()):
                member.rename(mex / f"{prefix}{member.name}")

        legacy = mex / f"{prefix}genes.tsv"
        legacy.write_text("wrong-id-a\twrong-a\nwrong-id-b\twrong-b\nwrong-id-c\twrong-c\n", encoding="utf-8")
        if legacy_gzip:
            _gzip(legacy)
            legacy.mkdir()
        _write_spatial(tmp_path, version="v2")

        _assert_table_contract(visium(tmp_path, dataset_id="sample"))


class TestProductSelection:
    def test_preview_without_spots(self, tmp_path: Path) -> None:
        _write_spatial(tmp_path, version="v2")
        (tmp_path / "filtered_feature_bc_matrix.h5").write_bytes(b"broken")
        (tmp_path / "spatial/tissue_positions.csv").unlink()
        (tmp_path / "spatial/tissue_lowres_image.png").unlink()
        result = visium(tmp_path, elements=("hires_image",))
        assert set(result.images) == {"hires_image"}
        assert result.images["hires_image"].chunksizes == {"c": (1, 1, 1), "y": (4,), "x": (5,)}
        assert not result.shapes
        assert not result.tables
        assert set(result.coordinate_systems) == {"hires_pixels", "pixels"}
        np.testing.assert_array_equal(_affine_matrix(result.images["hires_image"], "pixels"), np.diag([2.0, 2.0, 1.0]))
        with pytest.raises(FileNotFoundError) as caught:
            visium(tmp_path, elements=("lowres_image",))
        assert caught.value.filename == str(tmp_path / "spatial/tissue_lowres_image.png")

    def test_calibrated_original_alone(self, tmp_path: Path) -> None:
        path = tmp_path / "source"
        tifffile.imwrite(
            path, np.zeros((8, 10), dtype=np.uint8), ome=True, metadata={"PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5}
        )
        (tmp_path / "slide.tif").symlink_to(path)
        # A standalone original has no dependency on the Space Ranger tree.
        (tmp_path / "spatial").touch()

        tasks = []
        with Callback(pretask=lambda key, *_: tasks.append(key)):
            result = visium(tmp_path, elements=("fullres_image",), fullres_image_file="slide.tif")
        assert not tasks
        assert set(result.images) == {"fullres_image"}
        assert set(result.coordinate_systems) == {"pixels", "global"}
        np.testing.assert_array_equal(
            _affine_matrix(result.images["fullres_image"], "global"), np.diag([0.5, 0.5, 1.0])
        )

    def test_discover_original_without_previews(self, tmp_path: Path) -> None:
        root = tmp_path / "source"
        root.mkdir()
        original = "slide.tiff"
        tifffile.imwrite(root / original, np.arange(80, dtype=np.uint8).reshape(8, 10))
        expected = visium(root, elements=("fullres_image",), fullres_image_file=original)
        spatial = root / "spatial"
        for _ in range(2):
            assert_spatial_data_objects_are_identical(
                visium(root, elements="all", fullres_image_file=original), expected
            )
            spatial.mkdir(exist_ok=True)
        spatial.rmdir()
        output = tmp_path / "out.zarr"
        result = CliRunner().invoke(
            visium_command, ["-i", str(root), "-o", str(output), "--elements", "all", "--fullres-image-file", original]
        )
        assert result.exit_code == 0, (result.exception, result.output)
        reopened = read_zarr(output)
        assert set(reopened.images) == {"fullres_image"}
        np.testing.assert_array_equal(reopened.images["fullres_image"].to_numpy()[0], np.arange(80).reshape(8, 10))
        with pytest.raises(FileNotFoundError):
            visium(root, elements=("hires_image",))
        with pytest.raises(ReaderFormatError, match="no available elements"):
            visium(root, elements="all")
        spatial.touch()
        with pytest.raises(NotADirectoryError):
            visium(root, elements="all", fullres_image_file=original)
        spatial.unlink()
        spatial.symlink_to(root / "absent")
        with pytest.raises(FileNotFoundError):
            visium(root, elements="all", fullres_image_file=original)

    def test_spots_validate_unused_grid_sites(self, tmp_path: Path) -> None:
        write_spots(tmp_path)
        preview = tmp_path / "spatial/tissue_hires_image.png"
        preview.write_bytes(b"broken PNG")
        with pytest.raises(RasterFormatError) as caught:
            visium(tmp_path, elements=("hires_image",))
        assert sum(str(preview) in detail for detail in (str(caught.value), *caught.value.__notes__)) == 1
        result = visium(tmp_path, elements=("spots",))
        assert not result.images
        _assert_table_contract(result)
        path = tmp_path / "spatial/tissue_positions.csv"
        path.write_text(path.read_text().replace("3,3,70,80", "0,2,70,80"))
        with pytest.raises(ReaderFormatError, match=r"duplicate array sites.*barcode-a.*unused-grid-spot"):
            visium(tmp_path, elements=("spots",))

    @pytest.mark.parametrize("format_name", ["h5", "mex"])
    def test_absolute_artifact_overrides_may_live_outside_root(self, tmp_path: Path, format_name: str) -> None:
        root = tmp_path / "dataset"
        external = tmp_path / "external"
        root.mkdir()
        external.mkdir()
        if format_name == "h5":
            counts = external / "counts.h5"
            _write_h5(counts)
        else:
            counts = external / "counts"
            _write_mex(counts, compressed=False)
            _gzip(counts / "features.tsv")
        _write_spatial(root, version="v2")

        result = visium(
            root,
            dataset_id="sample",
            counts_source=counts,
        )

        _assert_table_contract(result)


class TestSpotPositions:
    def test_named_positions_accept_reordered_fields_and_project_extensions(self, tmp_path: Path) -> None:
        """Named positions accept reordered fields and project extensions."""
        path = write_spots(tmp_path)
        positions = pd.read_csv(path)
        positions["quality"] = "good"
        positions[list(reversed(positions.columns))].to_csv(path, index=False)

        result = visium(tmp_path)

        _assert_table_contract(result)
        assert "quality" not in result.tables["table"].obs
        assert result.tables["table"].obs["in_tissue"].dtype == np.dtype(np.uint8)
        for column in ("array_row", "array_col"):
            assert result.tables["table"].obs[column].dtype == np.dtype(np.uint64)

    @pytest.mark.parametrize("version", ["v1_headered", "v2"])
    def test_named_positions_preserve_multiline_extension_header(
        self, tmp_path: Path, version: Literal["v1_headered", "v2"]
    ) -> None:
        """Classify the complete logical header before projecting an unused multiline field."""
        path = write_spots(tmp_path, version=version)
        header, *rows = path.read_text(encoding="utf-8").splitlines()
        path.write_text(
            '"quality\ncontinued",' + header + "\n" + "".join("good," + row + "\n" for row in rows), encoding="utf-8"
        )

        result = visium(tmp_path)

        _assert_table_contract(result)
        assert "quality\ncontinued" not in result.tables["table"].obs

    @pytest.mark.parametrize("grid_row", [0, 2**64 - 1])
    def test_table_h5ad_roundtrip_preserves_values_and_annotations(self, tmp_path: Path, grid_row: int) -> None:
        """Table h5ad roundtrip preserves values and annotations."""
        positions = write_spots(tmp_path)
        positions.write_text(positions.read_text().replace("barcode-a,1,0,2,10,20", f"barcode-a,1,{grid_row},2,10,20"))
        result = visium(tmp_path)
        path = tmp_path / "table.h5ad"

        result.tables["table"].write_h5ad(path, convert_strings_to_categoricals=False)
        restored = read_h5ad(path)

        assert isinstance(restored.obs, pd.DataFrame)
        assert isinstance(restored.var, pd.DataFrame)
        assert isinstance(result.tables["table"].obs, pd.DataFrame)
        assert isinstance(result.tables["table"].var, pd.DataFrame)
        assert restored.obs["array_row"].tolist()[0] == grid_row
        assert restored.obs["array_row"].dtype == np.dtype(np.uint64)
        assert restored.obs["in_tissue"].dtype == np.dtype(np.uint8)
        pd.testing.assert_frame_equal(restored.obs, result.tables["table"].obs, check_exact=True)
        pd.testing.assert_frame_equal(restored.var, result.tables["table"].var, check_exact=True)
        expression = restored.X
        expected = result.tables["table"].X
        assert isinstance(expression, sparse.csr_array | sparse.csr_matrix)
        assert isinstance(expected, sparse.csr_array)
        np.testing.assert_array_equal(expression.data, expected.data)
        np.testing.assert_array_equal(expression.indices, expected.indices)
        np.testing.assert_array_equal(expression.indptr, expected.indptr)

    def test_full_uint64_grid_preserves_spatialdata_zarr_linkage(self, tmp_path: Path) -> None:
        """Persist the largest grid coordinate without changing textual spot identity."""
        positions = write_spots(tmp_path)
        positions.write_text(
            positions.read_text().replace("barcode-a,1,0,2,10,20", f"barcode-a,1,{2**64 - 1},{2**64 - 1},10,20")
        )
        scale_path = tmp_path / "spatial/scalefactors_json.json"
        extensions = {"slide_code": "007", "count": 2, "flag": True}
        scale_path.write_text(json.dumps({**json.loads(scale_path.read_text()), **extensions}))
        result = visium(tmp_path)
        store = tmp_path / "result.zarr"

        result.write(store)
        restored = SpatialData.read(store)
        result.tables["table"].write_h5ad(tmp_path / "table.h5ad")
        assert_equal(read_h5ad(tmp_path / "table.h5ad").uns["spatial"], restored.tables["table"].uns["spatial"])

        for actual in (result, restored):
            table = actual.tables["table"]
            assert table.obs_names.tolist() == ["barcode-a", "barcode-b", "barcode-c"]
            scales = table.uns["spatial"]["sample"]["scalefactors"]
            assert {key: scales[key] for key in extensions} == extensions
            assert actual.shapes["spot_circles"].index.name == "spot_id"
            assert table.obs["spot_id"].tolist() == actual.shapes["spot_circles"].index.tolist()
            assert get_table_keys(table) == ("spot_circles", "region", "spot_id")
            assert table.obs["in_tissue"].dtype == np.dtype(np.uint8)
            for column in ("array_row", "array_col"):
                assert table.obs[column].dtype == np.dtype(np.uint64)
                assert table.obs[column].tolist()[0] == 2**64 - 1
            np.testing.assert_array_equal(table.obsm["spatial_pixels"], [[20, 10], [40, 30], [60, 50]])


class TestRegistration:
    def test_isotropic_original_registered_to_all_elements_and_persisted(self, tmp_path: Path) -> None:
        source_pixels = np.arange(80 * 96, dtype=np.uint8).reshape(80, 96)
        _write_calibrated_grid(tmp_path, source_pixels)
        original = tmp_path / "original.ome.tif"
        with tifffile.TiffWriter(original, ome=True) as writer:
            writer.write(np.zeros((40, 48), dtype=np.uint8), metadata={"PhysicalSizeX": 1.0, "PhysicalSizeY": 1.0})
            writer.write(
                source_pixels,
                tile=(16, 16),
                metadata={"PhysicalSizeX": 500, "PhysicalSizeXUnit": "nm", "PhysicalSizeY": 0.5},
            )
        pixel_tasks: list[object] = []
        with Callback(pretask=lambda key, *_: pixel_tasks.append(key)):
            result = visium(tmp_path, fullres_image_file=original, tiff_series=1, scale_factors=(2,))
        assert not pixel_tasks
        _assert_table_contract(result)
        store = tmp_path / "calibrated.zarr"
        result.write(store)
        restored = SpatialData.read(store)
        expected_um = np.asarray([[10.0, 5.0], [20.0, 15.0], [30.0, 25.0]])

        for actual in (result, restored):
            assert set(actual.coordinate_systems) == {
                "global",
                "sample_pixels",
                "sample_hires_pixels",
                "sample_lowres_pixels",
            }
            table = actual.tables["table"]
            np.testing.assert_array_equal(table.obsm["spatial"], expected_um)
            np.testing.assert_array_equal(table.obsm["spatial_pixels"], [[20, 10], [40, 30], [60, 50]])
            assert get_table_keys(table) == ("spot_circles", "region", "spot_id")
            description = table.uns["spatialdata_io_positions"]["coordinates"]["spatial"]
            assert description["frame"] == "global"
            assert description["units"] == "micrometer"
            np.testing.assert_array_equal(description["axes"], ["x", "y"])

            circles = actual.shapes["spot_circles"]
            assert table.obs["spot_id"].tolist() == circles.index.tolist()
            _check_spot_frames(actual)
            np.testing.assert_array_equal(circles.radius, [3.0, 3.0, 3.0])
            in_um = transform(circles, to_coordinate_system="global")
            np.testing.assert_array_equal(np.column_stack((in_um.geometry.x, in_um.geometry.y)), expected_um)
            np.testing.assert_array_equal(in_um.radius, [1.5, 1.5, 1.5])

            fullres = actual.images["fullres_image"]
            assert isinstance(fullres, DataTree)
            base = fullres["scale0"]["image"]
            np.testing.assert_array_equal(base.data[0, :4, :8].compute(), source_pixels[:4, :8])
            check_grid(fullres, "global", first=(0.25, 0.25), spacing=(0.5, 0.5))
            np.testing.assert_array_equal(_affine_matrix(fullres["scale1"]["image"], "global"), np.eye(3))
            for name, step in (("hires", 2), ("lowres", 4)):
                image = actual.images[f"{name}_image"]
                assert isinstance(image, DataArray)
                np.testing.assert_array_equal(image.data.compute()[0], source_pixels[::step, ::step])
                check_grid(image, "global", first=(step / 4, step / 4), spacing=(step / 2, step / 2))

    def test_isotropic_original_rejects_nonfinite_calibrated_centres(self, tmp_path: Path) -> None:
        pixels = np.zeros((80, 96), dtype=np.uint8)
        _write_calibrated_grid(tmp_path, pixels)
        positions_path = tmp_path / "spatial" / "tissue_positions.csv"
        positions_path.write_text(positions_path.read_text().replace(",10,20", ",10,1e308"))
        original = tmp_path / "original.ome.tif"
        tifffile.imwrite(original, pixels, ome=True, metadata={"PhysicalSizeX": 2, "PhysicalSizeY": 2})

        with pytest.raises(ReaderFormatError, match="finite spot centres in micrometres") as caught:
            visium(tmp_path, fullres_image_file=original)

        assert any("tissue positions" in note for note in caught.value.__notes__)
        assert any(str(positions_path) in note for note in caught.value.__notes__)

    @pytest.mark.parametrize(
        ("metadata", "data_axes"),
        [
            ({"PhysicalSizeX": 0.5}, None),
            ({"PhysicalSizeX": 0.5, "PhysicalSizeY": 0.75}, None),
            ({"PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5}, "XY"),
        ],
        ids=["partial", "anisotropic", "reassigned-axes"],
    )
    def test_pixel_frames_without_usable_ome_spacing(
        self, tmp_path: Path, metadata: dict[str, float], data_axes: str | None
    ) -> None:
        source_pixels = np.zeros((80, 96), dtype=np.uint8)
        _write_calibrated_grid(tmp_path, source_pixels.T if data_axes == "XY" else source_pixels)
        original = tmp_path / "original.ome.tif"
        tifffile.imwrite(original, source_pixels, ome=True, metadata=metadata)

        with pytest.warns(UserWarning, match="visium.*isotropic XY spacing.*pixels"):
            result = visium(tmp_path, fullres_image_file=original, data_axes=data_axes)

        assert "global" not in result.coordinate_systems
        assert set(result.tables["table"].obsm) == {"spatial_pixels"}
        _assert_table_contract(result)

    @pytest.mark.parametrize(
        ("spacing", "message"),
        [(1e308, "finite full-resolution extent"), (1.6e307, "finite extent derived")],
    )
    def test_calibration_must_cover_the_returned_grids(self, tmp_path: Path, spacing: float, message: str) -> None:
        _write_spatial(tmp_path, version="v2")
        # A rounded 3-pixel preview spans 12 original pixels, beyond the 10-pixel original.
        tifffile.imwrite(
            tmp_path / "slide.tif",
            np.zeros((8, 10), dtype=np.uint8),
            ome=True,
            metadata={"PhysicalSizeX": spacing, "PhysicalSizeY": spacing},
        )
        with pytest.raises(ReaderFormatError, match=message):
            visium(tmp_path, elements=("fullres_image", "lowres_image"), fullres_image_file="slide.tif")

    def test_preview_extent_must_fit_in_full_resolution_pixels(self, tmp_path: Path) -> None:
        _write_spatial(tmp_path, version="v2")
        path = tmp_path / "spatial/scalefactors_json.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), "tissue_hires_scalef": 1e-308}))
        with pytest.raises(ReaderFormatError, match="finite preview extent"):
            visium(tmp_path, elements=("hires_image",))

    @pytest.mark.parametrize(("name", "shape"), [("hires", (37, 48)), ("lowres", (20, 21))])
    @pytest.mark.parametrize("ome", [False, True])
    def test_original_rejects_incompatible_png_grid(
        self, tmp_path: Path, name: str, shape: tuple[int, int], *, ome: bool
    ) -> None:
        source_pixels = np.zeros((80, 96), dtype=np.uint8)
        _write_calibrated_grid(tmp_path, source_pixels)
        original = tmp_path / "original.tif"
        metadata = {"PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5} if ome else None
        tifffile.imwrite(original, source_pixels, ome=ome, metadata=metadata)
        path = tmp_path / "spatial" / f"tissue_{name}_image.png"
        path.write_bytes(imagecodecs.png_encode(np.zeros(shape, dtype=np.uint8)))

        with pytest.raises(ReaderFormatError, match="full-resolution") as caught:
            visium(tmp_path, fullres_image_file=original)

        assert any(f"{name} image" in note for note in caught.value.__notes__)
        assert any(str(path) in note for note in caught.value.__notes__)

    def test_only_previews_reject_incompatible_grid(self, tmp_path: Path) -> None:
        _write_calibrated_grid(tmp_path, np.zeros((80, 96), dtype=np.uint8))
        lowres = tmp_path / "spatial/tissue_lowres_image.png"
        lowres.write_bytes(imagecodecs.png_encode(np.zeros((16, 24), dtype=np.uint8)))
        with pytest.raises(ReaderFormatError, match="hires image") as error:
            visium(tmp_path)
        assert any(str(lowres) in note for note in error.value.__notes__)

    @pytest.mark.parametrize("calibrated", [False, True])
    def test_preserves_spot_centres_outside_the_microscope_grid(self, tmp_path: Path, *, calibrated: bool) -> None:
        pixels = np.zeros((80, 96), dtype=np.uint8)
        _write_calibrated_grid(tmp_path, pixels)
        positions_path = tmp_path / "spatial" / "tissue_positions.csv"
        positions_path.write_text(
            positions_path.read_text().replace(",10,20", ",90.25,-0.5").replace(",30,40", ",-2,99")
        )
        original = tmp_path / "original.tif"
        metadata = {"PhysicalSizeX": 0.5, "PhysicalSizeY": 0.5} if calibrated else None
        tifffile.imwrite(original, pixels, ome=calibrated, metadata=metadata)

        result = visium(tmp_path, fullres_image_file=original)

        table = result.tables["table"]
        expected_xy = [[-0.5, 90.25], [99, -2], [60, 50]]
        np.testing.assert_array_equal(table.obsm["spatial_pixels"], expected_xy)
        circles = result.shapes["spot_circles"]
        np.testing.assert_array_equal(np.column_stack((circles.geometry.x, circles.geometry.y)), expected_xy)
        assert table.obs["spot_id"].tolist() == circles.index.tolist()
        if calibrated:
            expected_um = [[-0.25, 45.125], [49.5, -1], [30, 25]]
            np.testing.assert_array_equal(table.obsm["spatial"], expected_um)
            in_um = transform(circles, to_coordinate_system="global")
            np.testing.assert_array_equal(np.column_stack((in_um.geometry.x, in_um.geometry.y)), expected_um)
        else:
            assert set(table.obsm) == {"spatial_pixels"}


class TestImages:
    def test_png_pyramid_keeps_previews_single_scale(self, tmp_path: Path) -> None:
        pixels = np.arange(80 * 96, dtype=np.uint8).reshape(80, 96)
        _write_calibrated_grid(tmp_path, pixels)
        (tmp_path / "slide.png").write_bytes(imagecodecs.png_encode(pixels))

        result = visium(tmp_path, fullres_image_file="slide.png", scale_factors=(2,), chunks=(1, 8, 8))

        assert list(result.images) == ["fullres_image", "hires_image", "lowres_image"]
        original = result.images["fullres_image"]
        assert isinstance(original, DataTree)
        assert set(original.children) == {"scale0", "scale1"}
        np.testing.assert_array_equal(original["scale0"]["image"].to_numpy(), pixels[None])

        for key in ("hires_image", "lowres_image"):
            preview = result.images[key]
            assert isinstance(preview, DataArray)
            assert preview.chunksizes["x"][0] == 8

    @pytest.mark.parametrize(
        ("kind", "expected"),
        [
            ("rgb", ["r", "g", "b"]),
            ("if_ome", ["DAPI", "CD3", "CD8", "PanCK"]),
            ("if_plain", [0, 1, 2, 3]),
        ],
    )
    def test_channel_coordinates_are_exact(self, tmp_path: Path, kind: str, expected: list[object]) -> None:
        write_spots(tmp_path)
        (tmp_path / "spatial" / "tissue_lowres_image.png").write_bytes(
            imagecodecs.png_encode(np.zeros((2, 3, 4), dtype=np.uint8))
        )
        fullres = tmp_path / "fullres.tif"
        if kind == "rgb":
            values = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)
            tifffile.imwrite(fullres, values, photometric="rgb")
            values = np.moveaxis(values, -1, 0)
        else:
            values = np.arange(4 * 6 * 8, dtype=np.uint16).reshape(4, 6, 8)
            metadata: dict[str, object] = {"axes": "CYX"}
            if kind == "if_ome":
                metadata["Channel"] = {"Name": expected}
            tifffile.imwrite(fullres, values, ome=kind == "if_ome", photometric="minisblack", metadata=metadata)

        result = visium(tmp_path, fullres_image_file=fullres.name)

        full = result.images["fullres_image"]
        assert full.coords["c"].to_numpy().tolist() == expected
        assert full.dtype == values.dtype
        np.testing.assert_array_equal(full.data.compute(), values)
        assert result.images["hires_image"].coords["c"].to_numpy().tolist() == ["r", "g", "b"]
        assert result.images["lowres_image"].coords["c"].to_numpy().tolist() == ["r", "g", "b", "a"]

        store = tmp_path / "result.zarr"
        result.write(store)
        restored = SpatialData.read(store)
        assert restored.images["fullres_image"].coords["c"].to_numpy().tolist() == expected

    def test_multi_series_tiff_requires_a_selection(self, tmp_path: Path) -> None:
        write_spots(tmp_path)
        fullres = tmp_path / "fullres.tif"
        with tifffile.TiffWriter(fullres) as writer:
            writer.write(np.zeros((5, 7), dtype=np.uint8), photometric="minisblack")
            writer.write(np.ones((9, 11), dtype=np.uint8), photometric="minisblack")

        with pytest.raises(ReaderFormatError, match="2 TIFF series") as caught:
            visium(tmp_path, fullres_image_file=fullres)
        assert any("9.9.9" in note for note in caught.value.__notes__)

        result = visium(tmp_path, fullres_image_file=fullres, tiff_series=1)
        assert result.images["fullres_image"].shape == (1, 9, 11)


class TestPathPolicy:
    @pytest.mark.parametrize("counts", ["h5", "mex"])
    def test_out_of_root_symlinks_require_the_relaxed_policy(
        self, tmp_path: Path, link_outside_root: Callable[[Path], Path], counts: Literal["h5", "mex"]
    ) -> None:
        if counts == "h5":
            _write_h5(tmp_path / "filtered_feature_bc_matrix.h5")
            linked = [tmp_path / "filtered_feature_bc_matrix.h5"]
        else:
            _write_mex(tmp_path / "filtered_feature_bc_matrix", compressed=False)
            # The MEX reader opens these three files below the discovered directory.
            _gzip(tmp_path / "filtered_feature_bc_matrix" / "matrix.mtx")
            linked = [tmp_path / "filtered_feature_bc_matrix" / "matrix.mtx.gz"]
        _write_spatial(tmp_path, version="v2")
        linked += [tmp_path / "spatial" / "tissue_positions.csv", tmp_path / "spatial" / "tissue_hires_image.png"]
        expected = visium(tmp_path, dataset_id="sample")
        for artifact in linked:
            link_outside_root(artifact)

        with pytest.raises(ReaderFormatError, match="path_policy='relaxed'"):
            visium(tmp_path, dataset_id="sample")

        relaxed = visium(tmp_path, dataset_id="sample", path_policy="relaxed")
        assert_spatial_data_objects_are_identical(relaxed, expected)

    def test_mex_compression_uses_the_member_spelling_before_symlink_resolution(self, tmp_path: Path) -> None:
        mex = tmp_path / "filtered_feature_bc_matrix"
        _write_mex(mex, compressed=False)
        _write_spatial(tmp_path, version="v2")
        _gzip(mex / "barcodes.tsv")
        for name, canonical_name in (("matrix.mtx", "matrix.payload.gz"), ("barcodes.tsv.gz", "barcodes.payload")):
            source = mex / name
            target = source.rename(tmp_path / canonical_name)
            source.symlink_to(target)

        _assert_table_contract(visium(tmp_path, dataset_id="sample"))

        # These targets are inside the dataset but outside the MEX directory.
        # Only an absolute override makes that directory the containment boundary.
        _assert_table_contract(visium(tmp_path, dataset_id="sample", counts_source=mex.name))
        with pytest.raises(ReaderFormatError, match="resolving outside the dataset root") as caught:
            visium(tmp_path, dataset_id="sample", counts_source=mex)
        assert any(str(mex / "matrix.mtx") in note for note in caught.value.__notes__)

    @pytest.mark.cli
    def test_staged_mex_ancestor(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        root = tmp_path / "outs"
        cache = tmp_path / "cache"
        root.mkdir()
        cache.mkdir()
        _write_mex(cache / "mex", compressed=False)
        _write_spatial(root, version="v2")
        (root / "staged").symlink_to(cache, target_is_directory=True)
        (root / "direct").symlink_to(cache / "mex", target_is_directory=True)
        monkeypatch.chdir(tmp_path)

        expected = visium(root, elements=("spots",), dataset_id="sample", counts_source="direct", path_policy="relaxed")
        actual = visium(
            root, elements=("spots",), dataset_id="sample", counts_source="staged/mex", path_policy="relaxed"
        )
        assert_spatial_data_objects_are_identical(actual, expected)
        _assert_table_contract(actual)

        args = [
            "-i",
            "outs",
            "-o",
            "out.zarr",
            "--elements",
            "spots",
            "--dataset-id",
            "sample",
            "--counts-source",
            "staged/mex",
        ]
        failed = CliRunner().invoke(visium_command, args)
        assert failed.exit_code != 0
        assert isinstance(failed.exception, ReaderFormatError)
        assert "path_policy='relaxed'" in str(failed.exception)
        assert not (tmp_path / "out.zarr").exists()
        result = CliRunner().invoke(visium_command, [*args, "--path-policy", "relaxed"])
        assert result.exit_code == 0, result.exception
        restored = SpatialData.read(tmp_path / "out.zarr")
        assert_equal(restored.tables["table"], expected.tables["table"], exact=True)
        assert restored.shapes["spot_circles"].index.tolist() == expected.tables["table"].obs_names.tolist()

    @pytest.mark.parametrize("absolute", [False, True])
    def test_mex_member_follows_the_path_policy(
        self, tmp_path: Path, link_outside_root: Callable[[Path], Path], *, absolute: bool
    ) -> None:
        mex = tmp_path / "selected"
        _write_mex(mex, compressed=False)
        _gzip(mex / "features.tsv")
        _write_spatial(tmp_path, version="v2")
        link_outside_root(mex / "features.tsv.gz")
        source = mex if absolute else mex.name

        with pytest.raises(ReaderFormatError, match="resolving outside the dataset root"):
            visium(tmp_path, dataset_id="sample", counts_source=source)

        _assert_table_contract(visium(tmp_path, dataset_id="sample", counts_source=source, path_policy="relaxed"))

    def test_relative_overrides_follow_the_path_policy(
        self, tmp_path: Path, link_outside_root: Callable[[Path], Path]
    ) -> None:
        _write_h5(tmp_path / "selected.h5")
        _write_spatial(tmp_path, version="v2")
        options = {"counts_source": "selected.h5"}
        expected = visium(tmp_path, dataset_id="sample", **options)
        link_outside_root(tmp_path / "selected.h5")

        with pytest.raises(ReaderFormatError, match="path_policy='relaxed'"):
            visium(tmp_path, dataset_id="sample", **options)

        relaxed = visium(tmp_path, dataset_id="sample", path_policy="relaxed", **options)
        assert_spatial_data_objects_are_identical(relaxed, expected)

    def test_strict_rejects_each_discovered_artifact(
        self, tmp_path: Path, link_outside_root: Callable[[Path], Path]
    ) -> None:
        _write_mex(tmp_path / "filtered_feature_bc_matrix", compressed=False)
        _write_spatial(tmp_path, version="v2")
        artifacts = [
            "filtered_feature_bc_matrix/barcodes.tsv",
            "filtered_feature_bc_matrix/features.tsv",
            "spatial/scalefactors_json.json",
            "spatial/tissue_lowres_image.png",
        ]
        for artifact in artifacts:
            target = link_outside_root(tmp_path / artifact)
            with pytest.raises(ReaderFormatError, match="resolving outside the dataset root"):
                visium(tmp_path, dataset_id="sample")
            (tmp_path / artifact).unlink()
            target.rename(tmp_path / artifact)


def test_all_available_products(tmp_path: Path) -> None:
    root = tmp_path / "input"
    root.mkdir()
    write_spots(root)
    expected = visium(root, elements=("spots", "hires_image", "lowres_image"))
    check_all_products("visium", root, tmp_path / "available.zarr", expected)


def test_all_preview_only(tmp_path: Path) -> None:
    """Discovery can return a preview alone, making feature options inapplicable."""
    _write_spatial(tmp_path, version="v2")
    (tmp_path / "spatial/tissue_hires_image.png").unlink()

    result = visium(tmp_path, elements="all", chunks=(1, 2, 2))
    assert result.attrs == {"spatialdata_io": {"reader": "visium", "package_version": __version__}}
    assert list(result.images) == ["lowres_image"]
    assert result.images["lowres_image"].chunksizes["x"] == (2, 1)
    assert not result.tables

    with pytest.raises(ValueError, match="Feature name options require spots"):
        visium(tmp_path, elements="all", make_var_names_unique=False)

    with pytest.raises(FileNotFoundError) as caught:
        visium(tmp_path, elements="all", fullres_image_file="missing.tif")
    assert caught.value.filename == str(tmp_path / "missing.tif")


def test_docstring_visium(tmp_path: Path, run_docstring: RunDocstring) -> None:
    root = tmp_path / "outs"
    root.mkdir()
    write_spots(root)
    run_docstring(visium)


def test_guide_calibration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Manual calibration uses the caller's slide ID and leaves the saved pixel grid intact."""
    root = tmp_path / "outs"
    root.mkdir()
    write_spots(root)
    monkeypatch.chdir(tmp_path)
    namespace: dict[str, object] = {}
    run_guide("readers/visium.md", namespace)

    slide = namespace["sdata"]
    assert isinstance(slide, SpatialData)
    np.testing.assert_allclose(_affine_matrix(slide.shapes["spot_circles"], "global"), np.diag([0.7, 0.7, 1]))
    np.testing.assert_allclose(_affine_matrix(slide.images["hires_image"], "global"), np.diag([1.4, 1.4, 1]))
    assert "spatial" not in slide.tables["table"].obsm

    saved = SpatialData.read(tmp_path / "sample.zarr")
    assert "slide_pixels" in saved.coordinate_systems
    assert "global" not in saved.coordinate_systems
