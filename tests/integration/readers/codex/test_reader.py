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
from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.codex import codex
from tests.integration.readers.codex._fixtures import cell_frame, experiment_metadata, write_csv, write_fcs, write_image

if TYPE_CHECKING:
    from collections.abc import Callable

    from pytest_mock import MockerFixture


class TestCodex:
    """Prove actual CSV/FCS decoding, scientific linkage, and lazy TIFF composition."""

    def test_csv_and_fcs_regions_concatenate(self, tmp_path: Path) -> None:
        """Both containers give uint64 instance IDs, so their linked tables concatenate."""
        frame = cell_frame()
        frame["region"] = 2
        (tmp_path / "csv").mkdir()
        (tmp_path / "fcs").mkdir()
        write_csv(tmp_path / "csv" / "cells.csv", frame)
        write_fcs(tmp_path / "fcs" / "cells.fcs")

        result = concatenate([codex(tmp_path / "csv"), codex(tmp_path / "fcs")], concatenate_tables=True)

        table = result.tables["table"]
        assert sorted(result.shapes) == ["1", "2"]
        assert table.obs["cell_id"].dtype == np.dtype(np.uint64)
        assert table.obs["cell_id"].tolist() == [7, 2, 11, 7, 2, 11]
        assert table.obs["region"].tolist() == ["2"] * 3 + ["1"] * 3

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
        assert get_table_keys(table) == ("1", "region", "cell_id")
        result.write(tmp_path / "output.zarr")
        assert read_zarr(tmp_path / "output.zarr").tables["table"].obs.columns.tolist() == table.obs.columns.tolist()

    @pytest.mark.parametrize("large", [2**63, 2**64 - 1])
    def test_metadata_types_independent_of_csv_batches(self, tmp_path: Path, mocker: MockerFixture, large: int) -> None:
        """Arbitrary batch boundaries cannot round or reject exact unsigned metadata."""
        frame = cell_frame().iloc[:2].copy()
        frame["extra_integer"] = np.asarray([2**63 - 1, large], dtype=np.uint64)
        write_csv(tmp_path / "cells.csv", frame)
        whole = codex(tmp_path).tables["table"]

        mocker.patch("spatialdata_io.readers.codex._tables._CSV_BLOCK_BYTES", 512)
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
        assert result.shapes["reg001"].index.tolist() == identifiers
        assert get_table_keys(table) == ("reg001", "region", "cell_id")
        assert isinstance(table.X, sparse.csr_array)
        np.testing.assert_array_equal(table.X.data, [2, 3.25, -1.5, 5.5])

        destination = tmp_path / "identifiers.zarr"
        result.write(destination)
        restored = read_zarr(destination)
        assert restored.tables["table"].obs["cell_id"].tolist() == identifiers
        assert restored.shapes["reg001"].index.tolist() == identifiers
        assert get_table_keys(restored.tables["table"]) == ("reg001", "region", "cell_id")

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

    @pytest.mark.parametrize("batch_bytes", [1024, 1024 * 1024])
    @pytest.mark.parametrize("storage", ["h5ad", "zarr"])
    def test_unknown_csv_annotations_remain_exact_lexemes(
        self, tmp_path: Path, mocker: MockerFixture, batch_bytes: int, storage: str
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
        mocker.patch("spatialdata_io.readers.codex._tables._CSV_BLOCK_BYTES", batch_bytes)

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

    @pytest.mark.parametrize("source_format", ["csv", "fcs"])
    @pytest.mark.parametrize("image_mode", ["none", "plain", "deflate"])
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
        assert list(result.tables) == ["table"]
        assert list(result.shapes) == ["1"]
        assert list(result.images) == (["images"] if image is not None else [])
        assert not result.labels
        assert not result.points
        assert result.attrs == {
            "spatialdata_io_reader": "codex",
            "spatialdata_io_software_version": __version__,
        }

        table = result.tables["table"]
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
        assert table.obs["region"].tolist() == ["1"] * 3
        assert isinstance(table.obs["region"].dtype, pd.CategoricalDtype)
        assert "spatial" not in table.obsm
        np.testing.assert_array_equal(
            cast("pd.DataFrame", table.obs)[["x", "y"]].to_numpy(), [[20, 1.5], [2.5, 30], [13, 8]]
        )
        assert get_table_keys(table) == ("1", "region", "cell_id")

        circles = result.shapes["1"]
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
        raster = result.images["images"]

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
        pyramid = result.images["images"]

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
        raster = result.images["images"]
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
            image_file=tmp_path / "stack.tif",
            data_axes="CYX",
            chunks=(1, 8, 10),
            scale_factors=(),
        )
        raster = result.images["images"]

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
        raster = result.images["images"]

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
        raster = result.images["images"]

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
        raster = result.images["images"]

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

        raster = codex(tmp_path).images["images"]

        assert raster.coords["c"].to_numpy().tolist() == ["r", "g", "b", "a"]
        np.testing.assert_array_equal(raster.data.compute(), image.transpose(2, 0, 1))

    def test_csv_multiple_batches_and_exact_identifiers(self, tmp_path: Path) -> None:
        """Keep sparse values and large lexical IDs exact across the production CSV batch boundary."""
        path = tmp_path / "cells.csv"
        with path.open("w", encoding="utf-8") as stream:
            stream.write("cell_id,region,x,y,cyc002_ch001,cyc001_ch002,note\n")
            for row in range(10_001):
                expression = "1.25" if row == 10_000 else "1"
                stream.write(f"{9007199254740993 + row},1,{row},0,{expression},0,{'fixture' * 20}\n")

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
        np.testing.assert_array_equal(table.X[[0, 10_000], :].toarray(), [[1, 0], [1.25, 0]])
        assert table.X.nnz == 10_001

    @pytest.mark.parametrize("region", ["table", "reg 1"])
    def test_region_must_name_a_shapes_element(self, tmp_path: Path, region: str) -> None:
        """A region that cannot name the shapes element fails as a malformed table."""
        frame = cell_frame()
        frame["region"] = region
        write_csv(tmp_path / "cells.csv", frame)

        with pytest.raises(ReaderFormatError, match="valid element name"):
            codex(tmp_path)

    def test_unsigned_integer_ids_with_leading_zero_spellings(self, tmp_path: Path) -> None:
        (tmp_path / "cells.csv").write_text(
            "cell_id,region,x,y,cyc001_ch001\n9007199254740993,001,0,0,1\n002,001,1,1,-2\n", encoding="utf-8"
        )
        result = codex(tmp_path)
        assert result.tables["table"].obs["cell_id"].tolist() == [9007199254740993, 2]
        assert result.shapes["001"].index.tolist() == [9007199254740993, 2]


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
                codex(tmp_path, read_tables=False, scale_factors=())
            assert caught.value.context.reader == "codex"
            assert caught.value.path == path
            return

        executed: list[object] = []
        with Callback(pretask=lambda key, *_: executed.append(key)):
            image = codex(tmp_path, read_tables=False, scale_factors=()).images["images"]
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

    @pytest.mark.parametrize("source_format", ["csv", "fcs"])
    @pytest.mark.parametrize("factor", [1, 2])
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
        circle_transform = get_transformation(result.shapes["1"], to_coordinate_system="global")
        image_transform = get_transformation(result.images["images"], to_coordinate_system="global")
        assert isinstance(circle_transform, BaseTransformation)
        assert isinstance(image_transform, BaseTransformation)
        np.testing.assert_array_equal(circle_transform.to_affine_matrix(("x", "y"), ("x", "y")), np.diag([0.5, 0.5, 1]))
        # Raster point (1.5, 2.5) maps independently to table (10+1.5*f, 40-2.5*f).
        actual = image_transform.to_affine_matrix(("x", "y"), ("x", "y")) @ [1.5, 2.5, 1]
        np.testing.assert_array_equal(actual, [5 + 0.75 * factor, 20 - 1.25 * factor, 1])
        assert result.shapes["1"]["radius"].tolist() == [1, 1, 1]

    @pytest.mark.parametrize("absolute", [False, True])
    @pytest.mark.parametrize("version", ["1.7.0.6", "2031.4.0-beta.2"])
    def test_explicit_experiment_association(self, tmp_path: Path, version: str, *, absolute: bool) -> None:
        write_csv(tmp_path / "cells.csv")
        sidecar = tmp_path / "experiment.json"
        sidecar.write_text(json.dumps(experiment_metadata(version)))
        selected = sidecar if absolute else Path("experiment.json")
        result = codex(tmp_path, experiment_file=selected)
        np.testing.assert_array_equal(result.tables["table"].obsm["spatial"], [[10, 0.75], [1.25, 15], [6.5, 4]])
        assert result.attrs == {
            "spatialdata_io_reader": "codex",
            "spatialdata_io_software_version": __version__,
            "akoya": {"experiment_version": version},
        }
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
        frames = get_transformation(result.images["images"], get_all=True)
        assert isinstance(frames, dict)
        assert set(frames) == {"image_pixels"}
        assert "spatial" not in codex(tmp_path).tables["table"].obsm

    def test_mapping_requires_image(self, tmp_path: Path) -> None:
        write_csv(tmp_path / "cells.csv")
        with pytest.raises(ValueError, match="require an image"):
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
        transform = get_transformation(result.images["images"], to_coordinate_system="table_pixels")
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

        table = codex(tmp_path, compensation="compensated").tables["table"]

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
        expected = codex(tmp_path, cell_table_file="second.csv", image_file="stitched.tif")
        for name in ("second.csv", "stitched.tif"):
            link_outside_root(tmp_path / name)

        with pytest.raises(ReaderFormatError, match="path_policy='relaxed'"):
            codex(tmp_path, cell_table_file="second.csv", image_file="stitched.tif")

        relaxed = codex(tmp_path, cell_table_file="second.csv", image_file="stitched.tif", path_policy="relaxed")
        assert_spatial_data_objects_are_identical(relaxed, expected)
