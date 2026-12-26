"""Registered and independent CODEX masks, centroid linkage and spatial queries."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import tifffile
from dask.callbacks import Callback
from scipy import sparse
from spatialdata import read_zarr
from spatialdata.models import get_table_keys
from spatialdata.transformations import Affine, BaseTransformation, get_transformation

from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.codex import codex
from tests._assertions import json_object, numeric_array
from tests.integration._coordinates import check_grid
from tests.integration.readers.codex._fixtures import (
    cell_frame,
    write_csv,
    write_image,
    write_processor_markers,
    write_processor_table,
)

if TYPE_CHECKING:
    from pathlib import Path


class TestLabelLinkage:
    def test_flat_mask_owns_instances_after_round_trip(self, tmp_path: Path) -> None:
        write_csv(tmp_path / "cells.csv")
        write_image(tmp_path / "stitched.tif")
        pixels = np.zeros((16, 20), dtype=np.uint32)
        pixels[2, 1:4] = [11, 2, 7]
        tifffile.imwrite(tmp_path / "instances.tif", pixels)
        xy = ("x", "y")
        tasks: list[str] = []
        with Callback(pretask=lambda key, *_: tasks.append(str(key))):
            result = codex(
                tmp_path,
                elements=("table", "cell_labels"),
                table_target="cell_labels",
                label_files={"flat": "instances.tif"},
                labels_to_image={"flat": Affine(np.diag([2, 2, 1]), xy, xy)},
                image_to_table=Affine(np.array([[1, 0, 10], [0, 1, 20], [0, 0, 1]]), xy, xy),
                table_pixel_size_um=0.5,
                scale_factors=(2,),
            )
        assert not tasks
        output = tmp_path / "result.zarr"
        result.write(output)
        stored = read_zarr(output)
        assert list(stored.labels) == ["cell_labels"]
        assert not stored.shapes
        table = stored.tables["table"]
        assert table.uns["spatialdata_io_source_region"] == "1"
        assert list(table.obs["region"].cat.categories) == ["cell_labels"]
        assert table.obs["region"].tolist() == ["cell_labels"] * 3
        assert table.obs["cell_id"].tolist() == [7, 2, 11]
        assert table.uns["spatialdata_attrs"]["instance_key"] == "cell_id"
        mask = stored.labels["cell_labels"]["scale0"]["image"]
        np.testing.assert_array_equal(mask.values, pixels)
        # Double mask coordinates, translate in table pixels, then apply the 0.5 µm table pitch.
        for data in (result, stored):
            check_grid(data.labels["cell_labels"], "global", first=(5.5, 10.5), spacing=(1, 1))
        query = stored.query.bounding_box(
            axes=xy,
            min_coordinate=np.array([5.0, 11.0]),
            max_coordinate=np.array([7.0, 13.0]),
            target_coordinate_system="global",
        )
        assert query.tables["table"].obs["cell_id"].tolist() == [11]

    def test_unregistered_mask_keeps_centroid_queries_after_round_trip(self, tmp_path: Path) -> None:
        region = "Labels"
        centroids = "cell_circles"
        write_csv(tmp_path / "cells.csv", cell_frame().assign(region=region))
        write_image(tmp_path / "stitched.tif")
        pixels = np.zeros((32, 40), dtype=np.uint16)
        pixels[1, :3] = [11, 2, 7]
        tifffile.imwrite(tmp_path / "mask.tif", pixels)

        tasks: list[str] = []
        with Callback(pretask=lambda key, *_: tasks.append(str(key))):
            result = codex(
                tmp_path,
                elements=("fullres_image", "table", "cell_circles", "cell_labels"),
                label_files={"flat": "mask.tif"},
                table_pixel_size_um=0.5,
            )
        assert not tasks
        output = tmp_path / "result.zarr"
        result.write(output)
        stored = read_zarr(output)
        assert list(stored.labels) == ["cell_labels"]
        assert list(stored.shapes) == [centroids]
        for data in (result, stored):
            for raster in (data.images["fullres_image"], data.labels["cell_labels"]):
                assert set(get_transformation(raster, get_all=True)) == {"image_pixels"}
                check_grid(raster, "image_pixels", first=(0.5, 0.5), spacing=(1, 1))
        table = stored.tables["table"]
        assert table.uns["spatialdata_io_mask_region"] == "cell_labels"
        assert table.uns["spatialdata_io_source_region"] == region
        assert get_table_keys(table) == (centroids, "region", "cell_id")
        assert table.obs["cell_id"].tolist() == [7, 2, 11]
        positions = numeric_array(table.obsm["spatial"])
        np.testing.assert_allclose(positions, [[10, 0.75], [1.25, 15], [6.5, 4]])
        query = stored.query.bounding_box(
            axes=("x", "y"),
            min_coordinate=np.array([9.0, 0.0]),
            max_coordinate=np.array([11.0, 2.0]),
            target_coordinate_system="global",
        )
        assert list(query.shapes) == [centroids]
        assert not query.labels
        assert query.tables["table"].obs["cell_id"].tolist() == [7]

    @pytest.mark.parametrize("bad_id", [0, 256])
    def test_link_requires_nonbackground_representable_ids(self, tmp_path: Path, bad_id: int) -> None:
        cells = cell_frame()
        cells.loc[0, "cell_id"] = bad_id
        write_csv(tmp_path / "cells.csv", cells)
        write_image(tmp_path / "stitched.tif")
        tifffile.imwrite(tmp_path / "mask.tif", np.zeros((32, 40), dtype=np.uint8))
        with pytest.raises(ReaderFormatError, match="nonzero cell IDs representable"):
            codex(
                tmp_path,
                elements=("fullres_image", "table", "cell_circles", "cell_labels"),
                label_files={"flat": "mask.tif"},
            )

    def test_unregistered_regional_mask_preserves_both_centroid_elements(self, tmp_path: Path) -> None:
        for index in (1, 2):
            write_processor_markers(tmp_path, f"reg{index:03d}")
            write_processor_table(tmp_path, index)
        path = tmp_path / "reg001_labels.tif"
        # This mask contains the same IDs used by both regional tables.
        pixels = np.zeros((32, 40), dtype=np.uint16)
        pixels[0, :3] = [2, 11, 7]
        tifffile.imwrite(path, pixels)
        result = codex(
            tmp_path, elements=("fullres_image", "table", "cell_circles", "cell_labels"), label_files={"reg001": path}
        )
        assert list(result.labels) == ["reg001_cell_labels"]
        assert list(result.shapes) == ["reg001_cell_circles", "reg002_cell_circles"]
        assert result.tables["reg001_table"].obs["region"].tolist() == ["reg001_cell_circles"] * 3
        assert result.tables["reg001_table"].uns["spatialdata_io_mask_region"] == "reg001_cell_labels"
        assert result.tables["reg002_table"].obs["region"].tolist() == ["reg002_cell_circles"] * 3
        assert get_transformation(result.labels["reg001_cell_labels"], get_all=True) == get_transformation(
            result.images["reg001_fullres_image"], get_all=True
        )


def test_independent_ome_mask_uses_final_grid(tmp_path: Path) -> None:
    image = tmp_path / "slide.ome.tif"
    mask = tmp_path / "mask.ome.tif"
    pixels = np.ones((16, 24), dtype=np.uint16)
    sizes = {"axes": "YX", "PhysicalSizeX": 0.5, "PhysicalSizeY": 0.75}
    tifffile.imwrite(image, pixels, metadata=sizes)
    tifffile.imwrite(mask, pixels, metadata=sizes)
    result = codex(image, elements=("fullres_image", "cell_labels"), label_files={"flat": mask})
    for raster in (result.images["fullres_image"], result.labels["cell_labels"]):
        transform = get_transformation(raster, "global")
        assert not isinstance(transform, dict)
        np.testing.assert_allclose(transform.to_affine_matrix(("x", "y"), ("x", "y")), np.diag([0.5, 0.75, 1]))
    tifffile.imwrite(mask, pixels, metadata=sizes | {"PhysicalSizeY": 0.5})
    with pytest.raises(ReaderFormatError, match="pixel size"):
        codex(image, elements=("fullres_image", "cell_labels"), label_files={"flat": mask})


def test_cim_mask_alias_preserves_preference(tmp_path: Path) -> None:
    high = tmp_path / "A.er.qptiff"
    high.touch()
    (tmp_path / "A.qptiff").touch()
    (tmp_path / "cells.tif").symlink_to(high)
    with pytest.raises(ValueError, match="same file"):
        codex(tmp_path, elements=("cell_labels",), label_files={"A": "cells.tif"})


def test_registered_target_switch(tmp_path: Path) -> None:
    """Changing the target changes membership in the query window alone."""
    root = tmp_path / "source"
    root.mkdir()
    write_csv(root / "reg001_compensated.csv", cell_frame().assign(region="001"))
    write_image(root / "stitched.tif")
    pixels = np.zeros((32, 40), np.uint16)
    # The window contains centroid 7 but a section of label 11.
    pixels[1, 20], pixels[30, 2], pixels[8, 13] = 11, 2, 7
    tifffile.imwrite(root / "mask.tif", pixels)
    xy = ("x", "y")
    registration = Affine(np.eye(3), input_axes=xy, output_axes=xy)
    for target in ("cell_circles", "cell_labels"):
        result = codex(
            root,
            elements=("table", "cell_circles", "cell_labels"),
            regions=("reg001",),
            label_files={"flat": "mask.tif"},
            image_to_table=registration,
            table_pixel_size_um=0.5,
            table_target=target,
        )
        assert not result.images
        assert list(result.shapes) == ["reg001_cell_circles"]
        assert list(result.labels) == ["cell_labels"]
        result.write(tmp_path / f"{target}.zarr")
    circles = codex(root, elements=("cell_circles",))
    record = json_object(circles.attrs, "spatialdata_io")
    assert "acquisitions" not in record
    assert record["elements"] == {"reg001_cell_circles": {"region_id": "reg001", "source": {"region": "001"}}}
    root.rename(tmp_path / "offline")
    for key, link, cell in (("cell_circles", "reg001_cell_circles", 7), ("cell_labels", "cell_labels", 11)):
        stored = read_zarr(tmp_path / f"{key}.zarr")
        record = json_object(stored.attrs, "spatialdata_io")
        assert record["elements"] == {
            "cell_labels": {"acquisition_id": "flat", "labels_to_image": np.eye(3).tolist()},
            "reg001_table": {"region_id": "reg001"},
        }
        grid = json_object(record, "acquisitions", "flat")
        assert grid["image_to_table"] == np.eye(3).tolist()
        assert grid["source"] == {"shape_yx": [32, 40]}
        table = stored.tables["reg001_table"]
        assert get_table_keys(table) == (link, "region", "cell_id")
        if key == "cell_circles":
            assert table.uns["spatialdata_io_mask_region"] == "cell_labels"
        else:
            assert "spatialdata_io_mask_region" not in table.uns
        assert table.uns["spatialdata_io_source_region"] == "001"
        assert table.uns["spatialdata_io_compensation"] == "compensated"
        assert table.obs["cell_id"].tolist() == [7, 2, 11]
        assert table.var_names.tolist() == ["cyc002_ch001", "cyc001_ch002"]
        assert isinstance(table.X, (sparse.csr_array, sparse.csr_matrix))
        np.testing.assert_array_equal(table.X.data, [2.0, 3.25, -1.5, 5.5])
        np.testing.assert_array_equal(table.X.indices, [1, 0, 0, 1])
        np.testing.assert_array_equal(table.X.indptr, [0, 1, 2, 4])
        np.testing.assert_array_equal(table.obsm["spatial"], [[10, 0.75], [1.25, 15], [6.5, 4]])
        positions = table.uns[POSITIONS_KEY]["coordinates"]["spatial"]
        assert positions["frame"] == "global"
        assert positions["units"] == "micrometer"
        for spatial in (stored.shapes["reg001_cell_circles"], stored.labels["cell_labels"]):
            transform = get_transformation(spatial, "global")
            assert isinstance(transform, BaseTransformation)
            np.testing.assert_allclose(transform.to_affine_matrix(xy, xy), np.diag([0.5, 0.5, 1.0]))
        query = stored.query.bounding_box(
            axes=xy,
            min_coordinate=np.array([9.0, 0.0]),
            max_coordinate=np.array([11.0, 2.0]),
            target_coordinate_system="global",
        )
        assert query.tables["reg001_table"].obs["cell_id"].tolist() == [cell]
