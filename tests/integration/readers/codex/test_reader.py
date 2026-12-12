"""Format-faithful CODEX cell-table and stitched-image workflows."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import TYPE_CHECKING, cast

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import readfcs
import tifffile
from dask.callbacks import Callback
from scipy import sparse
from spatialdata import concatenate, read_zarr
from spatialdata.models import get_table_keys
from spatialdata.testing import assert_spatial_data_objects_are_identical
from spatialdata.transformations import Affine, BaseTransformation, get_transformation
from xarray import DataArray, DataTree

from spatialdata_io import __version__
from spatialdata_io import codex as root_codex
from spatialdata_io._cli import cli
from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.codex import codex
from tests.integration.readers.codex._fixtures import (
    cell_frame,
    experiment_metadata,
    write_csv,
    write_fcs,
    write_image,
    write_processor_markers,
    write_processor_table,
    write_uploader_montage,
)
from tests.integration.readers.phenocycler._fixtures import CIM_PROFILE, write_qptiff

if TYPE_CHECKING:
    from collections.abc import Callable

    from click.testing import CliRunner
    from pytest_mock import MockerFixture


class TestCodex:
    """Prove actual CSV/FCS decoding, scientific linkage, and lazy TIFF composition."""

    @pytest.mark.cli
    def test_staged_cli_matches_python(
        self, tmp_path: Path, runner: CliRunner, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = tmp_path / "staged run"
        write_processor_markers(root, "reg001")
        write_processor_table(root, 1)
        mask = np.zeros((32, 40), np.uint16)
        mask[1, 20], mask[30, 2], mask[8, 13] = 7, 2, 11
        tifffile.imwrite(root / "reg001_mask.tif", mask)
        monkeypatch.chdir(tmp_path)
        (tmp_path / "reg001_mask.tif").mkdir()
        (tmp_path / "cells.csv").mkdir()
        xy = ("x", "y")
        expected = codex(
            root,
            elements=("table", "cell_labels"),
            regions=("reg001",),
            label_files={"reg001": "reg001_mask.tif"},
            compensation="compensated",
            pixel_size_um=0.5,
            image_to_table=Affine(np.eye(3), input_axes=xy, output_axes=xy),
            table_target="cell_labels",
            scale_factors=(),
        )
        args = [
            "codex",
            "-i",
            str(root),
            "-o",
            "cells.zarr",
            "--elements",
            "table",
            "--elements",
            "cell_labels",
            "--regions",
            "reg001",
            "--label-files",
            "reg001",
            "reg001_mask.tif",
            "--compensation",
            "compensated",
            "--pixel-size-um",
            "0.5",
            "--image-to-table",
            "1",
            "0",
            "0",
            "0",
            "1",
            "0",
            "--table-target",
            "cell_labels",
            "--scale-factors",
            "none",
        ]
        result = runner.invoke(cli, args)
        assert result.exit_code == 0, (result.output, result.exception)
        write_csv(root / "cells.csv")
        result = runner.invoke(
            cli,
            [
                "codex",
                "-i",
                str(root),
                "-o",
                "circles.zarr",
                "--elements",
                "table",
                "--elements",
                "cell_circles",
                "--cell-table-file",
                "cells.csv",
            ],
        )
        assert result.exit_code == 0, (result.output, result.exception)
        assert list(read_zarr("circles.zarr").shapes) == ["cell_circles"]
        (root / "reg001_mask.tif").unlink()
        args[4] = "missing.zarr"
        failure = runner.invoke(cli, args)
        assert failure.exit_code != 0
        assert "reg001_mask.tif" in str(failure.exception)
        assert not (tmp_path / "missing.zarr").exists()
        root.rename(tmp_path / "offline")
        stored = read_zarr("cells.zarr")
        assert list(stored.tables) == ["reg001_table"]
        assert list(stored.labels) == ["reg001_cell_labels"]
        assert not stored.images
        assert not stored.shapes
        table = stored.tables["reg001_table"]
        original = expected.tables["reg001_table"]
        assert get_table_keys(table) == ("reg001_cell_labels", "region", "cell_id")
        assert table.obs["cell_id"].tolist() == [7, 2, 11]
        np.testing.assert_array_equal(table.obsm["spatial"], [[10, 0.75], [1.25, 15], [6.5, 4]])
        assert isinstance(original.X, sparse.csr_array)
        # AnnData may reopen persisted CSR as a matrix under its default settings.
        assert isinstance(table.X, (sparse.csr_array, sparse.csr_matrix))
        reopened = table.X
        np.testing.assert_array_equal(reopened.data, original.X.data)
        np.testing.assert_array_equal(reopened.indices, original.X.indices)
        np.testing.assert_array_equal(reopened.indptr, original.X.indptr)
        assert stored.attrs["akoya"] == expected.attrs["akoya"]
        np.testing.assert_array_equal(stored.labels["reg001_cell_labels"].values, mask)
        query = stored.query.bounding_box(
            axes=xy,
            min_coordinate=np.array([9.0, 0.0]),
            max_coordinate=np.array([11.0, 2.0]),
            target_coordinate_system="global",
        )
        assert query.tables["reg001_table"].obs["cell_id"].tolist() == [7]

    @pytest.mark.cli
    def test_selects_one_native_region(self, tmp_path: Path, runner: CliRunner) -> None:
        root = tmp_path / "processed_2020-01-01"
        plane = np.arange(32 * 48, dtype=np.uint16).reshape(32, 48)
        for region in ["reg001", "reg002"]:
            folder = root / "stitched" / region
            folder.mkdir(parents=True)
            tifffile.imwrite(folder / f"{region}_cyc010_ch002_CD3.tif", plane + 7)
            tifffile.imwrite(folder / f"{region}_cyc002_cha001_DAPI.tif", plane)

        output = tmp_path / "out.zarr"
        result = runner.invoke(
            cli, ["codex", "-i", str(root), "-o", str(output), "--regions", "reg002", "--elements", "fullres_image"]
        )
        assert result.exit_code == 0, (result.output, result.exception)
        stored = read_zarr(output)
        assert list(stored.images) == ["reg002_fullres_image"]
        assert not stored.tables
        image = stored.images["reg002_fullres_image"]
        assert image.coords["c"].to_numpy().tolist() == ["DAPI", "CD3"]
        assert stored.attrs["akoya"]["regions"]["reg002"]["channels"] == [
            {"biomarker": "DAPI", "cycle": 2, "channel": 1},
            {"biomarker": "CD3", "cycle": 10, "channel": 2},
        ]
        np.testing.assert_array_equal(image.data.compute(), np.stack([plane, plane + 7]))

    def test_csv_and_fcs_regions_concatenate(self, tmp_path: Path) -> None:
        """Both containers give uint64 instance IDs, so their linked tables concatenate."""
        frame = cell_frame()
        frame["region"] = 2
        (tmp_path / "csv").mkdir()
        (tmp_path / "fcs").mkdir()
        write_csv(tmp_path / "csv" / "cells.csv", frame)
        write_fcs(tmp_path / "fcs" / "cells.fcs")

        result = concatenate({"csv": codex(tmp_path / "csv"), "fcs": codex(tmp_path / "fcs")}, concatenate_tables=True)

        table = result.tables["table"]
        assert sorted(result.shapes) == ["cell_circles-csv", "cell_circles-fcs"]
        assert table.obs["cell_id"].dtype == np.dtype(np.uint64)
        assert table.obs["cell_id"].tolist() == [7, 2, 11, 7, 2, 11]
        assert table.obs["region"].tolist() == ["cell_circles-csv"] * 3 + ["cell_circles-fcs"] * 3

    def test_reordered_named_fields_and_metadata_extensions(self, tmp_path: Path) -> None:
        """Reordered source names retain metadata and distinguish complete cycle feature names."""
        frame = cell_frame()
        frame["cyc001_ch002_note"] = ["DNA", "DNA", "DNA"]
        frame["extra_metadata"] = ["NA", "NULL", "sample"]
        columns = ["extra_metadata", "cyc001_ch002", "y", "cell_id", "cyc001_ch002_note", "x", "region"]
        write_csv(tmp_path / "cells.csv", frame[columns])

        result = codex(tmp_path)
        table = result.tables["table"]

        assert table.var_names.tolist() == ["cyc001_ch002"]
        assert table.obs.columns.tolist() == ["extra_metadata", "y", "cell_id", "cyc001_ch002_note", "x", "region"]
        assert table.obs["extra_metadata"].tolist() == ["NA", "NULL", "sample"]
        assert table.obs["cyc001_ch002_note"].tolist() == ["DNA"] * 3
        assert table.obs["cell_id"].tolist() == [7, 2, 11]
        assert isinstance(table.X, sparse.csr_array)
        np.testing.assert_array_equal(table.X.data, [2, 5.5])
        assert "spatial" not in table.obsm
        np.testing.assert_array_equal(
            cast("pd.DataFrame", table.obs)[["x", "y"]].to_numpy(), [[20, 1.5], [2.5, 30], [13, 8]]
        )

    def test_metadata_field_names_are_sanitized(self, tmp_path: Path) -> None:
        frame = cell_frame()
        frame["CD45 RO"] = ["a", "b", "c"]
        frame["Region"] = ["r", "r", "r"]
        frame["tile num"] = ["1", "2", "3"]
        write_csv(tmp_path / "cells.csv", frame)

        with pytest.warns(UserWarning, match="column names") as caught:
            result = codex(tmp_path)

        # AnnData separately reports its own index conversion.
        assert [str(warning.message) for warning in caught if str(warning.message).startswith("codex")] == [
            (
                "codex: the cell table header has column names that a SpatialData table does not accept; using "
                "'CD45 RO' -> 'CD45_RO', 'Region' -> 'Region_1', 'tile num' -> 'tile_num_1'. Rename the source columns "
                "to choose the names explicitly."
            )
        ]
        table = result.tables["table"]
        assert table.obs.columns.tolist()[-3:] == ["CD45_RO", "Region_1", "tile_num_1"]
        assert table.obs["tile_num"].tolist() == ["2", "1", "2"]
        assert table.obs["tile_num_1"].tolist() == ["1", "2", "3"]
        assert get_table_keys(table) == ("cell_circles", "region", "cell_id")
        result.write(tmp_path / "output.zarr")
        assert read_zarr(tmp_path / "output.zarr").tables["table"].obs.columns.tolist() == table.obs.columns.tolist()

    @pytest.mark.parametrize("large", [2**63, 2**64 - 1])
    def test_metadata_types_independent_of_csv_batches(self, tmp_path: Path, mocker: MockerFixture, large: int) -> None:
        """Arbitrary batch boundaries cannot round or reject exact unsigned metadata."""
        frame = cell_frame().iloc[:2].copy()
        frame["extra_integer"] = np.asarray([2**63 - 1, large], dtype=np.uint64)
        write_csv(tmp_path / "cells.csv", frame)
        whole = codex(tmp_path).tables["table"]

        mocker.patch("spatialdata_io.readers.codex._counts._CSV_BLOCK_BYTES", 512)
        partitioned = codex(tmp_path).tables["table"]

        assert isinstance(whole.obs, pd.DataFrame)
        assert isinstance(partitioned.obs, pd.DataFrame)
        pd.testing.assert_frame_equal(partitioned.obs, whole.obs, check_exact=True)
        assert partitioned.obs["extra_integer"].tolist() == [str(2**63 - 1), str(large)]
        assert isinstance(whole.X, sparse.csr_array)
        assert isinstance(partitioned.X, sparse.csr_array)
        np.testing.assert_array_equal(partitioned.X.data, whole.X.data)
        np.testing.assert_array_equal(partitioned.X.indices, whole.X.indices)
        np.testing.assert_array_equal(partitioned.X.indptr, whole.X.indptr)

    def test_zero_and_full_uint64_ids_link_and_persist_exactly(self, tmp_path: Path) -> None:
        """Zero and unsigned identifiers retain exact target membership through storage."""
        frame = cell_frame()
        identifiers = [0, 2**63, 2**64 - 1]
        frame["cell_id"] = pd.Series(identifiers, dtype="uint64")
        frame["region"] = "reg001"
        write_csv(tmp_path / "cells.csv", frame)

        result = codex(tmp_path)
        table = result.tables["table"]
        assert table.obs["cell_id"].tolist() == identifiers
        assert result.shapes["cell_circles"].index.tolist() == identifiers
        assert get_table_keys(table) == ("cell_circles", "region", "cell_id")
        assert isinstance(table.X, sparse.csr_array)
        np.testing.assert_array_equal(table.X.data, [2, 3.25, -1.5, 5.5])

        destination = tmp_path / "identifiers.zarr"
        result.write(destination)
        restored = read_zarr(destination)
        assert restored.tables["table"].obs["cell_id"].tolist() == identifiers
        assert restored.shapes["cell_circles"].index.tolist() == identifiers
        assert get_table_keys(restored.tables["table"]) == ("cell_circles", "region", "cell_id")

    @pytest.mark.parametrize("source_format", ["csv", "fcs"])
    @pytest.mark.parametrize("storage", ["h5ad", "zarr"])
    def test_annotation_roundtrip(self, tmp_path: Path, source_format: str, storage: str) -> None:
        """Persist primitive cell metadata, marker strings, exact linkage IDs, and sparse signals."""
        if source_format == "csv":
            frame = cell_frame()
            frame["optional"] = [0.25, np.nan, 0.75]
            frame["note"] = ["NA", "NULL", "sample"]
            frame["cell_id"] = [str(2**53 + 1), "2", "11"]
            write_csv(tmp_path / "cells.csv", frame)
        else:
            write_fcs(tmp_path / "cells.fcs")
        table = codex(tmp_path).tables["table"]
        destination = tmp_path / f"converted.{storage}"

        if storage == "h5ad":
            table.write_h5ad(destination)
            loaded = ad.read_h5ad(destination)
        else:
            table.write_zarr(destination)
            loaded = ad.read_zarr(destination)

        assert loaded.obs["cell_id"].tolist() == table.obs["cell_id"].tolist()
        assert loaded.var_names.tolist() == table.var_names.tolist()
        if source_format == "csv":
            assert loaded.obs["optional"].tolist() == ["0.25", "", "0.75"]
            assert loaded.obs["note"].tolist() == ["NA", "NULL", "sample"]
        else:
            assert loaded.var["marker"].tolist() == ["CD45", "DNA"]
        assert isinstance(table.X, sparse.csr_array)
        assert isinstance(loaded.X, sparse.csr_matrix | sparse.csr_array)
        np.testing.assert_array_equal(loaded.X.data, table.X.data)

    @pytest.mark.parametrize("storage", ["h5ad", "zarr"])
    def test_unknown_csv_annotations_remain_exact_lexemes(
        self, tmp_path: Path, mocker: MockerFixture, storage: str
    ) -> None:
        """Preserve unknown values and explicit empties across batches and persistence."""
        lexemes = ["0042", "42", "18446744073709551615", "1e-400", "NA", "NULL", "mixed text", ""]
        frame = pd.DataFrame(
            {
                "cell_id": np.arange(1, len(lexemes) + 1),
                "region": 1,
                "x": np.arange(len(lexemes)),
                "y": 0,
                "cyc001_ch001": 0,
                "note": lexemes,
                "numeric_note": ["0042"] * len(lexemes),
                "underflow_note": ["1e-400"] * len(lexemes),
            }
        )
        write_csv(tmp_path / "cells.csv", frame)
        mocker.patch("spatialdata_io.readers.codex._counts._CSV_BLOCK_BYTES", 1024)

        table = codex(tmp_path).tables["table"]
        destination = tmp_path / f"lexemes.{storage}"
        if storage == "h5ad":
            table.write_h5ad(destination)
            loaded = ad.read_h5ad(destination)
        else:
            table.write_zarr(destination)
            loaded = ad.read_zarr(destination)

        for observation_frame in (table.obs, loaded.obs):
            assert observation_frame["note"].tolist() == lexemes
            assert not observation_frame["note"].isna().any()
            assert observation_frame["numeric_note"].tolist() == ["0042"] * len(lexemes)
            assert observation_frame["underflow_note"].tolist() == ["1e-400"] * len(lexemes)
            assert observation_frame["cell_id"].tolist() == list(range(1, len(lexemes) + 1))
        assert isinstance(table.X, sparse.csr_array)
        assert table.X.nnz == 0

    @pytest.mark.parametrize(("source_format", "image_mode"), [("csv", "none"), ("fcs", "none"), ("csv", "deflate")])
    def test_scientific_contract(self, tmp_path: Path, source_format: str, image_mode: str) -> None:
        """Verify exact table values, metadata order, coordinates, linkage, and lazy image composition."""
        if source_format == "csv":
            write_csv(tmp_path / "reg001_compensated.csv")
        else:
            write_fcs(tmp_path / "reg001_compensated.fcs")
        image = (
            None if image_mode == "none" else write_image(tmp_path / "stitched.tif", compressed=image_mode == "deflate")
        )
        tasks: list[str] = []

        with Callback(pretask=lambda key, *_: tasks.append(str(key))):
            result = codex(tmp_path)

        assert not tasks
        assert root_codex is codex
        assert list(result.tables) == ["reg001_table"]
        assert list(result.shapes) == ["reg001_cell_circles"]
        assert list(result.images) == (["fullres_image"] if image is not None else [])
        assert not result.labels
        assert not result.points
        assert result.attrs["spatialdata_io_reader"] == "codex"
        assert result.attrs["spatialdata_io_software_version"] == __version__
        assert result.attrs["akoya"]["regions"]["reg001"]["source_region"] == "1"

        table = result.tables["reg001_table"]
        assert isinstance(table.X, sparse.csr_array)
        assert not isinstance(table.X, sparse.spmatrix)
        assert table.X.has_canonical_format
        assert table.X.dtype == np.dtype(np.float32 if source_format == "fcs" else np.float64)
        np.testing.assert_array_equal(table.X.toarray(), [[0, 2], [3.25, 0], [-1.5, 5.5]])
        assert table.obs_names.tolist() == ["0", "1", "2"]
        assert table.var_names.tolist() == ["cyc002_ch001", "cyc001_ch002"]
        if source_format == "fcs":
            assert table.var["marker"].tolist() == ["CD45", "DNA"]
        assert table.obs.columns.tolist() == [
            "cell_id",
            "region",
            "tile_num",
            "x",
            "y",
            "z",
            "x_tile",
            "y_tile",
            "size",
            "tsne_x",
            "tsne_y",
            "homogeneity",
        ]
        assert table.obs["cell_id"].tolist() == [7, 2, 11]
        assert table.obs["cell_id"].dtype == np.dtype(np.uint64)
        assert table.obs["region"].tolist() == ["reg001_cell_circles"] * 3
        assert isinstance(table.obs["region"].dtype, pd.CategoricalDtype)
        assert "spatial" not in table.obsm
        np.testing.assert_array_equal(
            cast("pd.DataFrame", table.obs)[["x", "y"]].to_numpy(), [[20, 1.5], [2.5, 30], [13, 8]]
        )
        assert get_table_keys(table) == ("reg001_cell_circles", "region", "cell_id")

        circles = result.shapes["reg001_cell_circles"]
        assert circles.index.tolist() == [7, 2, 11]
        assert circles.index.dtype == np.dtype(np.uint64)
        np.testing.assert_array_equal(circles.geometry.x, [20, 2.5, 13])
        np.testing.assert_array_equal(circles.geometry.y, [1.5, 30, 8])
        np.testing.assert_array_equal(circles["radius"], [1, 1, 1])

        transform = get_transformation(circles, to_coordinate_system="table_pixels")
        assert isinstance(transform, BaseTransformation)
        np.testing.assert_array_equal(transform.to_affine_matrix(("x", "y"), ("x", "y")), np.eye(3))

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

    def test_fcs_fixture_is_independently_decoded(self, tmp_path: Path) -> None:
        """Verify that the fixture is actual FCS with the expected parameter and marker metadata."""
        path = tmp_path / "reg001_compensated.fcs"
        write_fcs(path)

        source = readfcs.ReadFCS(path)

        assert source.header["version"] == "3.1"
        assert source.channels["PnN"].tolist() == cell_frame().columns.tolist()
        assert source.channels["PnS"].tolist()[9:11] == ["CD45", "DNA"]
        np.testing.assert_array_equal(source.data, cell_frame().to_numpy(dtype=np.float32))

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

    def test_multiple_sources_require_explicit_selection(self, tmp_path: Path) -> None:
        """Require a caller selection for unrelated table exports."""
        write_csv(tmp_path / "cells.csv")
        write_fcs(tmp_path / "other.fcs")

        with pytest.raises(ReaderFormatError, match="2 candidates"):
            codex(tmp_path)

        result = codex(tmp_path, cell_table_file="other.fcs")

        assert result.tables["table"].var["marker"].tolist() == ["CD45", "DNA"]

    def test_csv_is_preferred_for_a_matching_fcs_export(self, tmp_path: Path) -> None:
        csv = tmp_path / "cells_compensated.csv"
        fcs = tmp_path / "Cells_Compensated.FCS"
        precise = 3.2500000000000004
        write_csv(csv, cell_frame().assign(cyc002_ch001=[0.0, precise, -1.5]))
        write_fcs(fcs)

        selected = codex(tmp_path, compensation="compensated").tables["table"].X
        default = codex(tmp_path).tables["table"].X
        overridden = codex(tmp_path, cell_table_file=fcs).tables["table"].X

        assert isinstance(selected, sparse.csr_array)
        assert isinstance(default, sparse.csr_array)
        assert isinstance(overridden, sparse.csr_array)
        assert selected.dtype == default.dtype == np.dtype(np.float64)
        np.testing.assert_array_equal(default.data, selected.data)
        assert selected[1, 0] == precise
        assert overridden.dtype == np.dtype(np.float32)
        assert overridden[1, 0] == np.float32(3.25)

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

    def test_csv_multiple_batches_and_exact_identifiers(self, tmp_path: Path, mocker: MockerFixture) -> None:
        """Keep sparse values and large lexical IDs exact across the production CSV batch boundary."""
        path = tmp_path / "cells.csv"
        with path.open("w", encoding="utf-8") as stream:
            stream.write("cell_id,region,x,y,cyc002_ch001,cyc001_ch002,note\n")
            for row in range(10_001):
                expression = "1.25" if row == 10_000 else "1"
                stream.write(f"{9007199254740993 + row},1,{row},0,{expression},0,{'fixture' * 20}\n")

        mocker.patch.object(sparse.csr_array, "toarray", side_effect=AssertionError("densification"))
        result = codex(tmp_path)
        table = result.tables["table"]
        assert isinstance(table.X, sparse.csr_array)
        assert table.X.shape == (10_001, 2)
        assert table.X.dtype == np.dtype(np.float64)
        assert table.obs_names[[0, 10_000]].tolist() == ["0", "10000"]
        assert table.obs["cell_id"].iloc[np.asarray([0, 10_000], dtype=np.int64)].tolist() == [
            9007199254740993,
            9007199254750993,
        ]
        np.testing.assert_array_equal(table.X.data, [1] * 10_000 + [1.25])
        np.testing.assert_array_equal(table.X.indptr, np.arange(10_002))
        np.testing.assert_array_equal(table.X.indices, np.zeros(10_001))
        assert table.X.nnz == 10_001

    @pytest.mark.parametrize("region", ["table", "reg 1"])
    def test_literal_region_is_metadata(self, tmp_path: Path, region: str) -> None:
        write_csv(tmp_path / "cells.csv", cell_frame().assign(region=region))
        table = codex(tmp_path).tables["table"]
        assert table.uns["spatialdata_io_source_region"] == region
        assert get_table_keys(table) == ("cell_circles", "region", "cell_id")

    def test_unsigned_integer_ids_with_leading_zero_spellings(self, tmp_path: Path) -> None:
        (tmp_path / "cells.csv").write_text(
            "cell_id,region,x,y,cyc001_ch001\n9007199254740993,001,0,0,1\n002,001,1,1,-2\n", encoding="utf-8"
        )
        result = codex(tmp_path)
        assert result.tables["table"].obs["cell_id"].tolist() == [9007199254740993, 2]
        assert result.shapes["cell_circles"].index.tolist() == [9007199254740993, 2]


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
            assert caught.value.context.reader == "codex"
            assert caught.value.path == path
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

    @pytest.mark.parametrize(
        ("pixel_size_um", "native_scale"),
        [(5e-324, 0.1), (1e200, 1e200), (5e-324, 1.0)],
        ids=["underflow", "overflow", "inverse_overflow"],
    )
    def test_rejects_unrepresentable_physical_image_registration(
        self, tmp_path: Path, pixel_size_um: float, native_scale: float
    ) -> None:
        write_csv(tmp_path / "cells.csv", cell_frame().assign(x=1.0, y=1.0))
        write_image(tmp_path / "stitched.tif")
        mapping = Affine(np.diag([native_scale, native_scale, 1.0]), input_axes=("x", "y"), output_axes=("x", "y"))

        with pytest.raises(ValueError, match="finite and invertible"):
            codex(tmp_path, pixel_size_um=pixel_size_um, image_to_table=mapping)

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
            result = codex(tmp_path, pixel_size_um=0.5, image_to_table=mapping)
        assert not tasks
        np.testing.assert_array_equal(mapping.matrix, [[factor, 0, 10], [0, -factor, 40], [0, 0, 1]])
        table = result.tables["table"]
        np.testing.assert_array_equal(table.obsm["spatial"], [[10, 0.75], [1.25, 15], [6.5, 4]])
        np.testing.assert_array_equal(
            cast("pd.DataFrame", table.obs)[["x", "y"]].to_numpy(), [[20, 1.5], [2.5, 30], [13, 8]]
        )
        assert set(table.obsm) == {"spatial"}
        assert table.obsm["spatial"].dtype == np.float64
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
        assert result.attrs["akoya"]["experiment_version"] == version
        calibration = result.tables["table"].uns[POSITIONS_KEY]["coordinates"]["spatial"]["calibration"]["global"]
        assert calibration.startswith("Caller-associated Akoya experiment")
        with pytest.raises(ValueError, match="conflicts"):
            codex(tmp_path, experiment_file=selected, pixel_size_um=0.6)
        matching = codex(tmp_path, experiment_file=selected, pixel_size_um=0.5)
        assert matching.attrs["akoya"]["experiment_version"] == version
        assert "spatialdata_io_format_version" not in codex(tmp_path, pixel_size_um=0.5).attrs

    def test_no_automatic_sidecar_or_image_association(self, tmp_path: Path) -> None:
        write_csv(tmp_path / "cells.csv")
        write_image(tmp_path / "stitched.tif")
        (tmp_path / "experiment.json").write_text(json.dumps(experiment_metadata()))
        result = codex(tmp_path, pixel_size_um=0.5)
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
        result = codex(source, pixel_size_um=0.5)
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

    @pytest.mark.parametrize("scale", [None, 0.5])
    def test_real_akoya_qualified_header(self, tmp_path: Path, scale: float | None) -> None:
        # Original public Akoya sample, pinned to phenomenalist c35f531d0035ac6ea879bfe1b0340c6b5cc6b09e.
        # https://github.com/igordot/phenomenalist/blob/c35f531d0035ac6ea879bfe1b0340c6b5cc6b09e/inst/extdata/tonsil-akoya-2018-500.csv
        source = Path(__file__).parent / "data" / "akoya-tonsil-three-rows.csv"
        result = codex(tmp_path, cell_table_file=source, pixel_size_um=scale)
        table = result.tables["table"]
        assert table.obs["cell_id"].tolist() == [72993, 19306, 77026]
        assert table.var_names.tolist()[:5] == [
            "cyc001_ch001",
            "cyc001_ch002",
            "cyc001_ch003",
            "cyc001_ch004",
            "cyc002_ch001",
        ]
        assert table.var["marker"].tolist()[:5] == ["DAPI1", "Blank", "Blank", "Blank", "DAPI2"]
        assert table.obs.columns.tolist() == [
            "cell_id",
            "region",
            "tile_num",
            "x",
            "y",
            "z",
            "x_tile",
            "y_tile",
            "size",
            "homogeneity",
        ]
        native = np.asarray([[6447, 1556], [2047, 754], [5396, 3917]])
        np.testing.assert_array_equal(cast("pd.DataFrame", table.obs)[["x", "y"]].to_numpy(), native)
        assert isinstance(table.X, sparse.csr_array)
        assert table.X.shape == (3, 32)
        expected = np.genfromtxt(source, delimiter=",", skip_header=1, usecols=range(9, 41))
        np.testing.assert_array_equal(table.X.toarray(), expected)
        if scale is None:
            assert "spatial" not in table.obsm
        else:
            np.testing.assert_array_equal(table.obsm["spatial"], [[3223.5, 778], [1023.5, 377], [2698, 1958.5]])

    def test_qualified_duplicate_short_names(self, tmp_path: Path) -> None:
        (tmp_path / "cells.csv").write_text(
            "cell_id:id,region:region,x:x,y:y,cyc001_ch001:A,cyc001_ch001:B\n1,1,1,1,1,2\n"
        )
        with pytest.raises(ReaderFormatError, match="duplicate column"):
            codex(tmp_path)

    def test_explicit_native_registration(self, tmp_path: Path) -> None:
        write_csv(tmp_path / "cells.csv")
        write_image(tmp_path / "stitched.tif")
        matrix = np.asarray([[2, 0, 10], [0, -2, 40], [0, 0, 1]], dtype=np.float64)
        mapping = Affine(matrix, input_axes=("x", "y"), output_axes=("x", "y"))
        result = codex(tmp_path, image_to_table=mapping)
        transform = get_transformation(result.images["fullres_image"], to_coordinate_system="table_pixels")
        assert isinstance(transform, BaseTransformation)
        np.testing.assert_array_equal(transform.to_affine_matrix(("x", "y"), ("x", "y")), matrix)
        np.testing.assert_array_equal(mapping.to_affine_matrix(("x", "y"), ("x", "y")), matrix)
        assert "spatial" not in result.tables["table"].obsm

    def test_physical_overflow(self, tmp_path: Path) -> None:
        write_csv(tmp_path / "cells.csv")
        with np.errstate(over="ignore"), pytest.raises(ValueError, match="nonfinite physical"):
            codex(tmp_path, pixel_size_um=1e308)


class TestCodexPathPolicy:
    """Discovered artifacts follow the dataset root's symlink policy."""

    @pytest.mark.parametrize("target_name", ["payload", "export_uncompensated.fcs"])
    def test_selected_link_declares_compensation_and_encoding(self, tmp_path: Path, target_name: str) -> None:
        storage = tmp_path / "storage"
        storage.mkdir()
        target = storage / target_name
        write_csv(target)
        (tmp_path / "reg001_compensated.csv").symlink_to(target)

        table = codex(tmp_path, compensation="compensated").tables["reg001_table"]

        assert table.uns["spatialdata_io_compensation"] == "compensated"
        assert table.obs["cell_id"].tolist() == [7, 2, 11]

    @pytest.mark.parametrize("kind", ["csv", "fcs"])
    def test_in_root_links_preserve_discovered_formats(self, tmp_path: Path, kind: str) -> None:
        cells = tmp_path / f"cells.{kind}"
        image = tmp_path / "stitched.tif"
        (write_csv if kind == "csv" else write_fcs)(cells)
        write_image(image)
        expected = codex(tmp_path)
        payloads = tmp_path / "payloads"
        payloads.mkdir()
        cells.symlink_to(cells.rename(payloads / "cells"))
        image.symlink_to(image.rename(payloads / "image"))

        assert_spatial_data_objects_are_identical(codex(tmp_path), expected)
        assert_spatial_data_objects_are_identical(codex(tmp_path, path_policy="relaxed"), expected)

    def test_out_of_root_symlinks_require_the_relaxed_policy(
        self, tmp_path: Path, link_outside_root: Callable[[Path], Path]
    ) -> None:
        write_csv(tmp_path / "cells.csv")
        write_image(tmp_path / "stitched.tif")
        expected = codex(tmp_path)
        link_outside_root(tmp_path / "cells.csv")
        link_outside_root(tmp_path / "stitched.tif")

        with pytest.raises(ReaderFormatError, match="path_policy='relaxed'"):
            codex(tmp_path)

        assert_spatial_data_objects_are_identical(codex(tmp_path, path_policy="relaxed"), expected)

    def test_relative_overrides_follow_the_path_policy(
        self, tmp_path: Path, link_outside_root: Callable[[Path], Path]
    ) -> None:
        write_csv(tmp_path / "first.csv")
        write_csv(tmp_path / "second.csv")
        write_image(tmp_path / "stitched.tif")
        expected = codex(tmp_path, cell_table_file="second.csv", fullres_image_file="stitched.tif")
        for name in ("second.csv", "stitched.tif"):
            link_outside_root(tmp_path / name)

        with pytest.raises(ReaderFormatError, match="path_policy='relaxed'"):
            codex(tmp_path, cell_table_file="second.csv", fullres_image_file="stitched.tif")

        relaxed = codex(
            tmp_path, cell_table_file="second.csv", fullres_image_file="stitched.tif", path_policy="relaxed"
        )
        assert_spatial_data_objects_are_identical(relaxed, expected)


class TestCodexNativeLayouts:
    """Verify discovery, optional cells, registration, and channel semantics."""

    def test_processor_markers_and_tables_across_regions(self, tmp_path: Path) -> None:
        pixels = write_processor_markers(tmp_path, "reg002")
        write_processor_markers(tmp_path, "reg001")
        write_processor_table(tmp_path, 1)
        write_processor_table(tmp_path, 2)
        write_processor_table(tmp_path, 3)
        directory = tmp_path / "processed_2019-05-01" / "stitched" / "reg002"
        (directory / "reg002_mask.tiff").touch()
        (directory / "reg002_cyc001_ch001_mask.tif").touch()
        tasks: list[str] = []

        with Callback(pretask=lambda key, *_: tasks.append(str(key))):
            result = codex(tmp_path, scale_factors=())

        assert tasks == []
        assert list(result.images) == ["reg001_fullres_image", "reg002_fullres_image"]
        assert list(result.tables) == ["reg001_table", "reg002_table", "reg003_table"]
        assert list(result.shapes) == ["reg001_cell_circles", "reg002_cell_circles", "reg003_cell_circles"]
        image = result.images["reg002_fullres_image"]
        assert isinstance(image, DataArray)
        assert image.dims == ("c", "y", "x")
        assert image.c.to_numpy().tolist() == ["DAPI", "CD45", "CD3"]
        assert image.dtype == np.dtype(np.uint16)
        np.testing.assert_array_equal(image.data.compute(), pixels)
        image_frames = get_transformation(image, get_all=True)
        assert isinstance(image_frames, dict)
        assert list(image_frames) == ["reg002_image_pixels"]
        cell_frames = get_transformation(result.shapes["reg002_cell_circles"], get_all=True)
        assert isinstance(cell_frames, dict)
        assert list(cell_frames) == ["reg002_table_pixels"]
        table = result.tables["reg002_table"]
        assert get_table_keys(table) == ("reg002_cell_circles", "region", "cell_id")
        assert table.obs["region"].tolist() == ["reg002_cell_circles"] * 3
        assert table.obs["cell_id"].tolist() == [7, 2, 11]
        assert table.var_names.tolist() == ["cyc002_ch001", "cyc001_ch002"]
        assert isinstance(table.X, sparse.csr_array)
        np.testing.assert_array_equal(table.X.data, [2, 3.25, -1.5, 5.5])

    def test_uploader_needs_explicit_montage_registration(self, tmp_path: Path) -> None:
        names = ["DAPI", "CD3", "CD45", "DAPI2", "CD8", "CD4"]
        _, pixels = write_uploader_montage(tmp_path, "reg001", labels=names)
        write_processor_table(tmp_path, 1)

        result = codex(tmp_path, pixel_size_um=0.4, scale_factors=())

        image = result.images["reg001_fullres_image"]
        assert isinstance(image, DataArray)
        assert image.c.to_numpy().tolist() == names
        np.testing.assert_array_equal(image.data.compute(), pixels)
        image_frames = get_transformation(image, get_all=True)
        assert isinstance(image_frames, dict)
        assert list(image_frames) == ["image_pixels"]
        cell_frames = get_transformation(result.shapes["reg001_cell_circles"], get_all=True)
        assert isinstance(cell_frames, dict)
        assert list(cell_frames) == ["global"]

        registration = Affine(np.diag([2.0, 2.0, 1.0]), input_axes=("x", "y"), output_axes=("x", "y"))
        explicit = codex(tmp_path, pixel_size_um=0.4, image_to_table=registration, scale_factors=())
        transform = get_transformation(explicit.images["reg001_fullres_image"], to_coordinate_system="global")
        assert isinstance(transform, BaseTransformation)
        np.testing.assert_allclose(transform.to_affine_matrix(("x", "y"), ("x", "y")), np.diag([0.8, 0.8, 1]))

    def test_uploader_uses_sidecar_and_accepts_one_image(self, tmp_path: Path) -> None:
        path, _ = write_uploader_montage(tmp_path, "reg002")
        names = ["A", "B", "C", "D", "E", "F"]
        (path.parent / "channelNames.txt").write_text("\n".join(names), encoding="utf-8")

        result = codex(path, scale_factors=())

        assert not result.tables
        image = result.images["reg002_fullres_image"]
        assert isinstance(image, DataArray)
        assert image.c.to_numpy().tolist() == names

    def test_image_only_bypasses_ambiguous_tables(self, tmp_path: Path) -> None:
        write_processor_markers(tmp_path, "reg001")
        selected = write_processor_table(tmp_path, 1)
        write_processor_table(tmp_path, 1, compensation="uncompensated")

        with pytest.raises(ValueError, match="2 candidates"):
            codex(tmp_path)
        no_tables = codex(tmp_path, elements=("fullres_image",))
        assert list(no_tables.images) == ["reg001_fullres_image"]
        assert not no_tables.tables
        assert not no_tables.shapes
        explicit = codex(tmp_path, cell_table_file=selected)
        assert list(explicit.tables) == ["reg001_table"]

    def test_compensation_selects_one_signal_product_across_regions(self, tmp_path: Path) -> None:
        paired = write_processor_table(tmp_path, 1)
        write_fcs(paired.with_suffix(".fcs"))
        write_processor_table(tmp_path, 2)
        for number in (1, 2):
            raw = write_processor_table(tmp_path, number, compensation="uncompensated")
            write_csv(raw, cell_frame().assign(region=number, cyc002_ch001=[1.0, 4.0, 2.0]))
        write_processor_markers(tmp_path, "reg003")

        compensated = codex(tmp_path, compensation="compensated")
        uncompensated = codex(tmp_path, compensation="uncompensated")

        assert list(compensated.tables) == list(uncompensated.tables) == ["reg001_table", "reg002_table"]
        assert list(uncompensated.images) == ["reg003_fullres_image"]
        for name in uncompensated.tables:
            assert compensated.tables[name].uns["spatialdata_io_compensation"] == "compensated"
            assert uncompensated.tables[name].uns["spatialdata_io_compensation"] == "uncompensated"
            compensated_x = compensated.tables[name].X
            uncompensated_x = uncompensated.tables[name].X
            assert isinstance(compensated_x, sparse.csr_array)
            assert isinstance(uncompensated_x, sparse.csr_array)
            assert compensated_x.dtype == np.dtype(np.float64)
            np.testing.assert_array_equal(compensated_x.data, [2, 3.25, -1.5, 5.5])
            np.testing.assert_array_equal(uncompensated_x.data, [1, 2, 4, 2, 5.5])

    def test_missing_compensation_variant_does_not_skip_a_region(self, tmp_path: Path) -> None:
        write_processor_table(tmp_path, 1)
        write_processor_table(tmp_path, 2, compensation="uncompensated")

        with pytest.raises(ReaderFormatError, match=r"'compensated'.*reg002_uncompensated"):
            codex(tmp_path, compensation="compensated")

        selected = codex(tmp_path, regions=("reg001",), compensation="compensated")
        assert list(selected.tables) == ["reg001_table"]

    def test_cim_scan_uses_its_own_calibration(self, tmp_path: Path) -> None:
        path = tmp_path / "example_reg002.qptiff"
        pixels = write_qptiff(path, software="CODEX Instrument Manager", scan_profile=CIM_PROFILE)
        tasks: list[str] = []
        with Callback(pretask=lambda key, *_: tasks.append(str(key))):
            result = codex(path, scale_factors=())
        assert tasks == []
        assert list(result.images) == ["reg002_fullres_image"]
        assert not result.tables
        image = result.images["reg002_fullres_image"]
        assert isinstance(image, DataArray)
        assert image.c.to_numpy().tolist() == ["DAPI", "CD3"]
        np.testing.assert_array_equal(image.data.compute(), pixels)
        transform = get_transformation(image, to_coordinate_system="global")
        assert isinstance(transform, BaseTransformation)
        np.testing.assert_allclose(transform.to_affine_matrix(("x", "y"), ("x", "y")), np.diag([0.5, 0.5, 1]))

    def test_unnamed_table_needs_unambiguous_association(self, tmp_path: Path) -> None:
        write_processor_markers(tmp_path, "reg001")
        write_csv(tmp_path / "cells.csv")
        (tmp_path / "channels.csv").write_text("description")
        result = codex(tmp_path)
        assert get_table_keys(result.tables["table"]) == ("cell_circles", "region", "cell_id")
        assert result.shapes["cell_circles"].index.tolist() == [7, 2, 11]
        write_processor_markers(tmp_path, "reg002")
        with pytest.raises(ReaderFormatError, match="possible owners"):
            codex(tmp_path, regions=("reg001",))
        selected = codex(tmp_path, regions=("reg001",), cell_table_file="cells.csv")
        assert list(selected.tables) == ["table"]

    def test_multiple_named_flat_tables_are_separate_regions(self, tmp_path: Path) -> None:
        write_csv(tmp_path / "reg001_compensated.csv")
        write_csv(tmp_path / "export_reg002_uncompensated.csv", cell_frame().assign(region="002"))

        result = codex(tmp_path)

        assert list(result.tables) == ["reg001_table", "reg002_table"]
        assert list(result.shapes) == ["reg001_cell_circles", "reg002_cell_circles"]
        assert not result.images
        assert result.tables["reg002_table"].obs["region"].tolist() == ["reg002_cell_circles"] * 3

    def test_cim_reads_only_the_selected_variant(self, tmp_path: Path) -> None:
        standard = tmp_path / "example_reg002.qptiff"
        extended = tmp_path / "example_reg002.er.qptiff"
        # A stale companion must be irrelevant to the extended-range read.
        standard.mkdir()
        pixels = write_qptiff(extended, software="CODEX Instrument Manager", scan_profile=CIM_PROFILE)
        result = codex(tmp_path)
        image = result.images["reg002_fullres_image"]
        assert isinstance(image, DataArray)
        assert image.dtype == np.dtype(np.uint16)
        np.testing.assert_array_equal(image.data.compute(), pixels)

        standard.rmdir()
        ordinary = write_qptiff(
            standard, software="CODEX Instrument Manager", scan_profile=CIM_PROFILE, dtype="uint8", shape=(16, 32)
        )
        for selected in (codex(standard), codex(tmp_path, fullres_image_file=standard.name)):
            image = selected.images["reg002_fullres_image"]
            assert isinstance(image, DataArray)
            assert image.dtype == np.dtype(np.uint8)
            np.testing.assert_array_equal(image.data.compute(), ordinary)

    def test_cim_region_selection_defers_path_validation(self, tmp_path: Path) -> None:
        write_qptiff(tmp_path / "reg001.qptiff", software="CODEX Instrument Manager", scan_profile=CIM_PROFILE)
        (tmp_path / "reg002.qptiff").symlink_to(tmp_path / "missing")

        assert list(codex(tmp_path, regions=["reg001"]).images) == ["reg001_fullres_image"]
        with pytest.raises(FileNotFoundError, match=r"reg002\.qptiff"):
            codex(tmp_path, regions=["reg002"])

    def test_codex_restricts_qptiff_to_cim(self, tmp_path: Path) -> None:
        path = tmp_path / "fusion.qptiff"
        write_qptiff(path)
        with pytest.raises(ReaderFormatError, match="a CODEX Instrument Manager scan"):
            codex(path)

    def test_native_options_need_matching_artifacts(self, tmp_path: Path) -> None:
        path = tmp_path / "reg002.qptiff"
        write_qptiff(path, software="CODEX Instrument Manager", scan_profile=CIM_PROFILE)
        affine = Affine(np.diag([2.0, 2.0, 1.0]), input_axes=("x", "y"), output_axes=("x", "y"))
        with pytest.raises(ValueError, match="data_axes and tiff_series cannot be used with a CIM QPTIFF"):
            codex(path, tiff_series=0)
        with pytest.raises(ValueError, match="one selected region with both a table and an image"):
            codex(path, image_to_table=affine)
        with pytest.raises(ValueError, match="experiment_file require a CODEX cell table"):
            codex(path, pixel_size_um=0.5)

    def test_cim_and_native_cell_table_require_explicit_registration(self, tmp_path: Path) -> None:
        path = tmp_path / "reg001.qptiff"
        write_qptiff(path, software="CODEX Instrument Manager", scan_profile=CIM_PROFILE)
        write_processor_table(tmp_path, 1)
        version = "2031.4.0-beta.2"
        experiment = tmp_path / "experiment.json"
        experiment.write_text(json.dumps(experiment_metadata(version, 250)))
        separate = codex(tmp_path, experiment_file=experiment)
        assert separate.attrs["akoya"]["experiment_version"] == version
        assert separate.attrs["akoya"]["regions"]["reg001"]["description_version"] == "5"
        assert separate.attrs["spatialdata_io_format_version"] == "5"
        transform = get_transformation(separate.images["reg001_fullres_image"], to_coordinate_system="image_um")
        assert isinstance(transform, BaseTransformation)
        np.testing.assert_allclose(transform.to_affine_matrix(("x", "y"), ("x", "y")), np.diag([0.5, 0.5, 1]))

        affine = Affine(np.diag([2.0, 2.0, 1.0]), input_axes=("x", "y"), output_axes=("x", "y"))
        aligned = codex(tmp_path, pixel_size_um=0.25, image_to_table=affine)
        transform = get_transformation(aligned.images["reg001_fullres_image"], to_coordinate_system="global")
        assert isinstance(transform, BaseTransformation)
        np.testing.assert_allclose(transform.to_affine_matrix(("x", "y"), ("x", "y")), np.diag([0.5, 0.5, 1]))

    def test_selected_native_table_verifies_declared_region(self, tmp_path: Path) -> None:
        write_processor_markers(tmp_path, "reg001")
        table = write_processor_table(tmp_path, 2)

        with pytest.raises(ReaderFormatError, match="a cell table for selected region 'reg001'"):
            codex(tmp_path, regions=("reg001",), cell_table_file=table)

    def test_native_table_only_calibration_keeps_regional_origins(self, tmp_path: Path) -> None:
        for region in (2, 1):
            write_processor_table(tmp_path, region)
        result = codex(tmp_path, pixel_size_um=0.4, regions=("reg002", "reg001"))
        assert list(result.tables) == ["reg002_table", "reg001_table"]
        assert list(result.shapes) == ["reg002_cell_circles", "reg001_cell_circles"]
        assert not result.images
        for region in ("reg001", "reg002"):
            frame = f"{region}_table_um"
            element = result.shapes[f"{region}_cell_circles"]
            transform = get_transformation(element, to_coordinate_system=frame)
            assert isinstance(transform, BaseTransformation)
            np.testing.assert_allclose(transform.to_affine_matrix(("x", "y"), ("x", "y")), np.diag([0.4, 0.4, 1]))
            table = result.tables[f"{region}_table"]
            assert table.uns[POSITIONS_KEY]["coordinates"]["spatial"]["frame"] == frame
            positions = table.obsm["spatial"]
            assert isinstance(positions, np.ndarray)
            np.testing.assert_allclose(positions, [[8, 0.6], [1, 12], [5.2, 3.2]])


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
                pixel_size_um=0.5,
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
        matrix = get_transformation(mask, "global")
        assert not isinstance(matrix, dict)
        np.testing.assert_allclose(matrix.to_affine_matrix(xy, xy), [[1, 0, 5], [0, 1, 10], [0, 0, 1]])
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
                pixel_size_um=0.5,
            )
        assert not tasks
        output = tmp_path / "result.zarr"
        result.write(output)
        stored = read_zarr(output)
        assert list(stored.labels) == ["cell_labels"]
        assert list(stored.shapes) == [centroids]
        assert get_transformation(stored.labels["cell_labels"], get_all=True) == get_transformation(
            stored.images["fullres_image"], get_all=True
        )
        table = stored.tables["table"]
        assert table.uns["spatialdata_io_mask_region"] == "cell_labels"
        assert table.uns["spatialdata_io_source_region"] == region
        assert get_table_keys(table) == (centroids, "region", "cell_id")
        assert table.obs["cell_id"].tolist() == [7, 2, 11]
        positions = table.obsm["spatial"]
        assert isinstance(positions, np.ndarray)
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
    with pytest.raises(ReaderFormatError, match="mask OME physical sizes"):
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
            pixel_size_um=0.5,
            table_target=target,
        )
        assert not result.images
        assert list(result.shapes) == ["reg001_cell_circles"]
        assert list(result.labels) == ["cell_labels"]
        result.write(tmp_path / f"{target}.zarr")
    root.rename(tmp_path / "offline")
    for key, link, cell in (("cell_circles", "reg001_cell_circles", 7), ("cell_labels", "cell_labels", 11)):
        stored = read_zarr(tmp_path / f"{key}.zarr")
        products = stored.attrs["akoya"]["regions"]["reg001"]["products"]
        assert products["cell_labels"] == {"key": "cell_labels", "source_region": "flat"}
        assert products["table"] == {"key": "reg001_table", "source_region": "reg001"}
        table = stored.tables["reg001_table"]
        assert get_table_keys(table) == (link, "region", "cell_id")
        assert table.uns["spatialdata_io_source_region"] == "001"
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


def test_cim_ranks_and_product_subsets(tmp_path: Path) -> None:
    first = "Patient A_Scan1"
    second = "Patient A_Scan2"
    for stem in (first, "Patient_reg004"):
        write_qptiff(tmp_path / f"{stem}.qptiff", software="CODEX Instrument Manager", scan_profile=CIM_PROFILE)
    assert set(codex(tmp_path).images) == {"reg004_fullres_image", "fullres_image"}
    standard = tmp_path / f"{second}.qptiff"
    write_qptiff(standard, software="CODEX Instrument Manager", scan_profile=CIM_PROFILE, dtype="uint8")
    write_qptiff(tmp_path / f"{second}.er.qptiff", software="CODEX Instrument Manager", scan_profile=CIM_PROFILE)
    tifffile.imwrite(tmp_path / "mask.tif", np.ones((32, 48), np.uint16))
    masks = {second: "mask.tif"}
    result = codex(
        tmp_path,
        elements=("fullres_image", "cell_labels"),
        regions=(second,),
        label_files=masks,
        fullres_image_file=standard.name,
    )
    assert list(result.images) == ["scan_002_fullres_image"]
    assert result.images["scan_002_fullres_image"].dtype == np.uint8
    assert list(result.labels) == ["scan_002_cell_labels"]
    assert result.attrs["akoya"]["regions"][second]["scan_stem"] == second
    labels = codex(tmp_path, elements=("cell_labels",), label_files=masks)
    assert list(labels.labels) == ["scan_002_cell_labels"]
    assert "channels" not in labels.attrs["akoya"]["regions"][second]
    assert list(codex(standard).images) == ["fullres_image"]
    images = codex(tmp_path, regions=(second, first)).images
    assert list(images) == ["scan_002_fullres_image", "scan_001_fullres_image"]
    assert images["scan_002_fullres_image"].dtype == np.uint16


def test_cim_numeric_population_requires_binding(tmp_path: Path) -> None:
    scan = tmp_path / "Slide_Scan1.qptiff"
    write_qptiff(scan, software="CODEX Instrument Manager", scan_profile=CIM_PROFILE)
    write_fcs(tmp_path / "cells.fcs")
    with pytest.raises(ReaderFormatError, match="Slide_Scan1"):
        codex(tmp_path)
    result = codex(scan, cell_table_file="cells.fcs", elements=("fullres_image", "cell_circles"))
    assert not result.tables
    assert result.shapes["cell_circles"].index.tolist() == [7, 2, 11]
    assert result.attrs["akoya"]["regions"]["Slide_Scan1"]["source_region"] == "1"


def test_registration_owns_coefficients(tmp_path: Path) -> None:
    write_image(tmp_path / "stitched.tif")
    write_csv(tmp_path / "cells.csv")
    xy = ("x", "y")
    affine = Affine(np.array([[0.0, -1.0, 10.0], [2.0, 0.0, 20.0], [0.0, 0.0, 1.0]]), xy, xy)
    result = codex(tmp_path, image_to_table=affine)
    affine.matrix[0, 2] = 1700
    placement = get_transformation(result.images["fullres_image"], "table_pixels")
    assert isinstance(placement, BaseTransformation)
    np.testing.assert_allclose(placement.to_affine_matrix(xy, xy) @ [2.0, 3.0, 1.0], [7.0, 24.0, 1.0])
