"""Exercise scientific composition, lazy products, and MERSCOPE storage ownership."""

from __future__ import annotations

import pickle
import shutil
from functools import partial
from typing import TYPE_CHECKING, Literal, cast

import anndata as ad
import dask.array as da
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import tifffile
from anndata.tests.helpers import assert_equal
from dask.callbacks import Callback
from numpy.testing import assert_array_equal
from scipy import sparse
from shapely.geometry import MultiPolygon
from spatialdata import read_zarr
from spatialdata.models import get_table_keys
from spatialdata.testing import assert_spatial_data_objects_are_identical
from spatialdata.transformations import Identity, get_transformation
from xarray import DataArray

from spatialdata_io import __version__
from spatialdata_io.readers._utils.csv.blocks import read_csv_blocks
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.image.tiff import read as tiff_dask
from spatialdata_io.readers.merscope import merscope
from tests._assertions import json_object
from tests._fixtures.positions import assert_position_roundtrip
from tests.integration._coordinates import before_and_after, check_grid, check_mapping, check_pixels
from tests.integration._elements import check_all_products
from tests.integration.readers.merscope._fixtures import MerscopeFixture, write_merscope_dataset

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import NotRequired, TypedDict

    from anndata import AnnData
    from dask.dataframe import DataFrame
    from pytest_mock import MockerFixture

    from tests.integration._docstrings import RunDocstring

    class _PointMetadata(TypedDict):
        feature_key: str
        instance_key: NotRequired[str]

    class _PointAttributes(TypedDict):
        spatialdata_attrs: _PointMetadata


def _instance_key(points: DataFrame) -> str | None:
    """Read SpatialData's dynamically attached metadata absent from Dask stubs."""
    return cast("_PointAttributes", points.attrs)["spatialdata_attrs"].get("instance_key")


def _assert_table(table: AnnData, fixture: MerscopeFixture) -> None:
    """Compare sparse source measurements without constructing dense expression."""
    increment = 0 if fixture.profile == "standard" else 100
    assert isinstance(table.X, sparse.csr_array)
    assert not isinstance(table.X, sparse.spmatrix)
    assert table.X.shape == (3, 3)
    assert table.X.dtype == np.dtype("float32")
    np.testing.assert_array_equal(table.X.data, [1 + increment, 4 + increment, 3 + increment, 1 + increment])
    np.testing.assert_array_equal(table.X.indices, [0, 1, 0, 1])
    np.testing.assert_array_equal(table.X.indptr, [0, 1, 2, 4])
    assert table.obs_names.tolist() == list(fixture.cell_ids)
    assert table.var_names.tolist() == ["GeneB", "GeneA", "ZeroGene"]
    blanks = table.obsm["blank"]
    assert isinstance(blanks, sparse.csr_array)
    assert blanks.shape == (3, 1)
    np.testing.assert_array_equal(blanks.data, [2 + increment, 5 + increment])
    np.testing.assert_array_equal(blanks.indices, [0, 0])
    np.testing.assert_array_equal(blanks.indptr, [0, 1, 2, 2])
    assert table.uns["blank_names"] == ["Blank-1"]
    np.testing.assert_array_equal(table.obsm["spatial"], [[2, 2], [10, 1], [21, 1]])
    assert table.obs["annotation"].tolist() == ["A", "B", "C"]
    # Decimal integer spellings (12.0) and empty fields become nullable unsigned integers.
    for column, values in (("fov", [12, None, 13]), ("transcript_count", [1, 3, None])):
        assert table.obs[column].dtype == pd.UInt64Dtype()
        assert table.obs[column].astype(object).where(table.obs[column].notna(), None).tolist() == values
    assert table.obs["EntityID"].tolist() == list(fixture.cell_ids)
    assert get_table_keys(table) == ("cell_boundaries", "cells_region", "EntityID")


class TestProfiles:
    @pytest.mark.parametrize("profile", ["standard", "cellpose", "cellpose2", "watershed"])
    def test_supported_profiles_preserve_values_and_frames(
        self, tmp_path: Path, profile: Literal["standard", "cellpose", "cellpose2", "watershed"]
    ) -> None:
        fixture = write_merscope_dataset(tmp_path, profile=profile)
        result = merscope(
            fixture.root,
            vpt_directory=fixture.vpt_directory,
            mosaic_z_layers=(2, 0),
            chunks=(1, 16, 20),
            scale_factors=(),
        )
        assert list(result.images) == ["mosaic_z2", "mosaic_z0"]
        assert list(result.points) == ["transcripts"]
        assert list(result.shapes) == ["cell_boundaries"]
        assert list(result.tables) == ["table"]
        assert not result.labels
        for z in (2, 0):
            image = result.images[f"mosaic_z{z}"]
            assert image.dims == ("c", "y", "x")
            assert image.shape == (2, 64, 80)
            assert image.dtype == np.dtype("uint16")
            assert image.coords["c"].to_numpy().tolist() == ["Cyto", "DAPI"]
            image_transform = get_transformation(image, to_coordinate_system="global")
            assert not isinstance(image_transform, dict)
            np.testing.assert_array_equal(
                image_transform.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y")),
                np.linalg.inv([[2, 0.25, 10], [0, 3, -7], [0, 0, 1]]),
            )
            for channel, offset in (("DAPI", 0), ("Cyto", 10_000)):
                np.testing.assert_array_equal(
                    image.sel(c=channel).data[2:4, 3:5].compute(),
                    np.asarray([[163, 164], [243, 244]]) + offset + z * 100,
                )
        _assert_table(result.tables["table"], fixture)
        boundaries = result.shapes["cell_boundaries"]
        assert boundaries.index.tolist() == list(fixture.cell_ids)
        first = boundaries.geometry.iloc[0]
        assert isinstance(first, MultiPolygon)
        assert len(first.geoms) == 2
        assert sum(len(polygon.interiors) for polygon in first.geoms) == 1
        np.testing.assert_array_equal(sorted(polygon.area for polygon in first.geoms), [1, 18])
        np.testing.assert_array_equal(boundaries.geometry.area.to_numpy(), [19, 4, 4])
        points = result.points["transcripts"]
        for element in (boundaries, points):
            check_mapping(get_transformation(element, "global"), [[2, 2], [10, 1], [21, 1]], [[2, 2], [10, 1], [21, 1]])
        materialized = points.compute()
        assert materialized["gene"].tolist() == ["GeneB", "GeneA", "Blank-1", "ZeroGene"]
        assert materialized["gene"].cat.categories.tolist() == ["GeneB", "Blank-1", "GeneA", "ZeroGene"]
        assignment = "cell_id" if profile == "standard" else "original_cell_id"
        assert materialized[assignment].tolist() == ["1001", "2002", "3003", "-1"]
        assert _instance_key(points) == ("cell_id" if profile == "standard" else None)
        assert "z" not in materialized
        np.testing.assert_array_equal(materialized[["x", "y"]], [[2, 2], [10, 1], [21, 1], [8, 6]])
        assert str(materialized["z_raw"].dtype) == "double[pyarrow]"
        np.testing.assert_array_equal(materialized["z_raw"], [0.0, 2.0, 2.0, 0.0])

    def test_vpt_plugin_requires_cell_identity(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path, profile="cellpose2", reassigned_transcripts=True)
        path = fixture.boundaries.rename(fixture.analysis / "instanseg_micron_space.parquet")
        result = merscope(fixture.root, vpt_directory="vpt", elements="all", scale_factors=())
        assert json_object(result.attrs, "spatialdata_io", "dataset", "source")["segmentation"] == "instanseg"
        assert result.shapes["cell_boundaries"].index.tolist() == list(fixture.cell_ids)
        _assert_table(result.tables["table"], fixture)

        gpd.read_parquet(path).drop(columns="Type").to_parquet(path)
        with pytest.raises(ReaderFormatError, match="Type"):
            merscope(fixture.root, vpt_directory="vpt", elements=["cell_boundaries"])

    def test_default_read_publishes_sources_without_computing_pixels_or_events(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path)
        tasks: list[object] = []
        with Callback(pretask=lambda key, *_: tasks.append(key)):
            result = merscope(fixture.root)
        assert not tasks
        assert list(result.images) == ["mosaic_z0", "mosaic_z2"]
        assert result.images["mosaic_z0"].coords["c"].to_numpy().tolist() == ["Cyto", "DAPI"]
        assert result.attrs == {
            "spatialdata_io": {
                "reader": "merscope",
                "package_version": __version__,
                "dataset": {
                    "slide_id": "slide",
                    "region_id": "region",
                    "dataset_id": "slide_region",
                    "source": {"analysis": "instrument", "segmentation": "instrument"},
                },
                "elements": {"transcripts": {"source": {"event_origin": "instrument"}}},
            }
        }


class TestSelection:
    def test_selected_stain_matches_full_image_and_skips_other_tiffs(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path)
        full = merscope(fixture.root, elements=("mosaics",), mosaic_z_layers=(2, 0))
        for path in (fixture.root / "images").glob("mosaic_Cyto_*.tif"):
            path.write_bytes(b"unreadable TIFF")
        selected = merscope(fixture.root, elements=("mosaics",), stains=["DAPI"], mosaic_z_layers=(2, 0))
        assert list(selected.images) == list(full.images)
        for name, image in selected.images.items():
            assert image.coords["c"].to_numpy().tolist() == ["DAPI"]
            np.testing.assert_array_equal(image.to_numpy(), full.images[name].sel(c=["DAPI"]).to_numpy())
            assert get_transformation(image, get_all=True) == get_transformation(full.images[name], get_all=True)

    def test_image_only_needs_no_counts_geometry_transcripts_or_affine(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path)
        for artifact in fixture.root.iterdir():
            if artifact.is_file():
                artifact.unlink()
        (fixture.root / "images" / "micron_to_mosaic_pixel_transform.csv").unlink()
        result = merscope(fixture.root, elements=("mosaics",))
        assert list(result.images) == ["mosaic_z0", "mosaic_z2"]
        for image in result.images.values():
            assert get_transformation(image, get_all=True) == {"mosaic_pixels": Identity()}
        assert not result.points
        assert not result.shapes
        assert not result.tables

    @pytest.mark.parametrize("profile", ["standard", "cellpose"])
    def test_table_only_needs_no_affine_images_transcripts_or_geometry(
        self, tmp_path: Path, profile: Literal["standard", "cellpose", "watershed"]
    ) -> None:
        fixture = write_merscope_dataset(tmp_path, profile=profile)
        shutil.rmtree(fixture.root / "images")
        (fixture.root / "detected_transcripts.csv").unlink()
        for folder in {fixture.root, fixture.analysis}:
            for artifact in folder.glob("*.parquet"):
                artifact.unlink()
        if profile != "standard":
            (fixture.root / "cell_by_gene.csv").unlink()
            (fixture.root / "cell_metadata.csv").unlink()
        result = merscope(fixture.root, elements=("table",), vpt_directory=fixture.vpt_directory)
        table = result.tables["table"]
        assert isinstance(table.X, sparse.csr_array)
        assert table.obs_names.tolist() == list(fixture.cell_ids)
        assert "spatialdata_attrs" not in table.uns
        assert not result.images
        assert not result.points
        assert not result.shapes

    @pytest.mark.parametrize("profile", ["standard", "cellpose"])
    def test_points_only_reads_vocabulary_header_without_expression_body_or_metadata(
        self, tmp_path: Path, profile: Literal["standard", "cellpose", "watershed"]
    ) -> None:
        fixture = write_merscope_dataset(tmp_path, profile=profile)
        count_source = fixture.root / "cell_by_gene.csv"
        header = count_source.read_text(encoding="utf-8").splitlines()[0]
        count_source.write_text(header + "\nthis is not a count row\n", encoding="utf-8")
        for folder in {fixture.root, fixture.analysis}:
            (folder / "cell_metadata.csv").unlink()
            for artifact in folder.glob("*.parquet"):
                artifact.unlink()
        result = merscope(fixture.root, elements=("transcripts",), vpt_directory=fixture.vpt_directory)
        points = result.points["transcripts"].compute()
        assert points["gene"].tolist() == ["GeneB", "GeneA", "Blank-1", "ZeroGene"]
        assert not result.tables
        assert not result.shapes
        assert not result.images

    def test_metadata_column_names_are_sanitized(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path)
        metadata = pd.read_csv(fixture.root / "cell_metadata.csv", dtype=str)
        metadata["CD45 RO"] = ["x", "y", "z"]
        metadata["Region"] = ["r", "r", "r"]
        metadata.to_csv(fixture.root / "cell_metadata.csv", index=False)

        with pytest.warns(UserWarning, match="column names") as caught:
            result = merscope(fixture.root, elements=("table", "cell_boundaries"))

        assert sum("cell_metadata.csv" in str(warning.message) for warning in caught) == 1
        table = result.tables["table"]
        assert table.obs.columns.tolist() == [
            "fov",
            "center_x",
            "center_y",
            "volume",
            "transcript_count",
            "annotation",
            "CD45_RO",
            "Region_1",
            "region",
            "slide",
            "dataset_id",
            "cells_region",
            "EntityID",
        ]
        assert table.obs["CD45_RO"].tolist() == ["x", "y", "z"]
        result.write(tmp_path / "output.zarr")
        assert read_zarr(tmp_path / "output.zarr").tables["table"].obs.columns.tolist() == table.obs.columns.tolist()

    @pytest.mark.parametrize("reassigned", [False, True], ids=["instrument", "vpt"])
    def test_vpt_events_require_their_own_vocabulary(self, tmp_path: Path, *, reassigned: bool) -> None:
        fixture = write_merscope_dataset(
            tmp_path, profile="watershed" if reassigned else "cellpose", reassigned_transcripts=reassigned
        )
        source = fixture.analysis if reassigned else fixture.root
        vocabulary = source / "cell_by_gene.csv"
        vocabulary.unlink()

        with pytest.raises(FileNotFoundError) as error:
            merscope(fixture.root, elements=("cell_boundaries", "transcripts", "mosaics"), vpt_directory="vpt")
        assert error.value.filename == str(vocabulary)

        if not reassigned:
            result = merscope(fixture.root, elements=("table", "cell_boundaries", "mosaics"), vpt_directory="vpt")
            assert result.tables["table"].obs_names.tolist() == list(fixture.cell_ids)


class TestCoordinates:
    def test_native_vectors_do_not_require_images_or_pixel_transform(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path)
        shutil.rmtree(fixture.root / "images")
        result = merscope(fixture.root, elements=("table", "cell_boundaries", "transcripts"))
        for element in (result.shapes["cell_boundaries"], result.points["transcripts"]):
            assert get_transformation(element, to_coordinate_system="global") == Identity()

    @pytest.mark.parametrize("with_affine", [True, False])
    def test_table_and_image_frames_without_other_vectors(self, tmp_path: Path, *, with_affine: bool) -> None:
        fixture = write_merscope_dataset(tmp_path)
        if not with_affine:
            (fixture.root / "images" / "micron_to_mosaic_pixel_transform.csv").unlink()
        result = merscope(fixture.root, elements=("table", "mosaics"))
        description = result.tables["table"].uns["spatialdata_io_positions"]["coordinates"]["spatial"]
        assert description["frame"] == "global"
        assert description["units"] == "micrometer"
        image_frames = get_transformation(result.images["mosaic_z0"], get_all=True)
        assert isinstance(image_frames, dict)
        assert set(image_frames) == ({"global"} if with_affine else {"mosaic_pixels"})
        np.testing.assert_array_equal(result.tables["table"].obsm["spatial"], [[2, 2], [10, 1], [21, 1]])

    def test_image_only_uses_full_inverse_affine(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path)
        result = merscope(fixture.root, elements=("mosaics",))
        transform = get_transformation(result.images["mosaic_z0"], to_coordinate_system="global")
        assert not isinstance(transform, dict)
        inverse = transform.to_affine_matrix(input_axes=("x", "y"), output_axes=("x", "y"))
        np.testing.assert_allclose(inverse @ [14.5, -1, 1], [2, 2, 1], rtol=1e-15, atol=1e-15)

    def test_uncalibrated_images_stay_in_mosaic_pixels_and_vectors_in_global(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path)
        (fixture.root / "images" / "micron_to_mosaic_pixel_transform.csv").unlink()
        with pytest.warns(UserWarning, match="merscope.*micron_to_mosaic_pixel_transform.*mosaic_pixels"):
            result = merscope(fixture.root)
        for data in before_and_after(result, tmp_path / "uncalibrated.zarr"):
            for image in data.images.values():
                assert get_transformation(image, get_all=True) == {"mosaic_pixels": Identity()}
                check_grid(image, "mosaic_pixels", first=(0.5, 0.5), spacing=(1, 1))
        for element in (result.shapes["cell_boundaries"], result.points["transcripts"]):
            assert get_transformation(element, get_all=True) == {"global": Identity()}
        positions = result.tables["table"].uns["spatialdata_io_positions"]["coordinates"]["spatial"]
        assert positions["frame"] == "global"


class TestLazyProducts:
    def test_transcripts_use_the_literal_local_dataset_path(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path / "run::2026", profile="standard")
        header = "gene,global_x,global_y\n"
        (fixture.root / "detected_transcripts.csv").write_text(header + "GeneA,1,2\n")
        (tmp_path / "run").write_text(header + "GeneB,8,9\n")

        result = merscope(fixture.root, elements=("table", "transcripts"))
        points = result.points["transcripts"].compute()

        assert points["gene"].tolist() == ["GeneA"]
        assert points[["x", "y"]].to_numpy().tolist() == [[1.0, 2.0]]

    def test_projected_quoted_transcripts_validate_only_requested_partition(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        fixture = write_merscope_dataset(tmp_path)
        counts_source = fixture.root / "cell_by_gene.csv"
        counts = pd.read_csv(counts_source, index_col=0)
        counts = counts.rename(columns={"GeneB": "Gene,B"})
        counts.to_csv(counts_source)
        pd.DataFrame(
            {
                "global_x": np.arange(80, dtype=np.float64) / 4,
                "global_y": ["0.5"] * 79 + ["nan"],
                "global_z": np.zeros(80, dtype=np.int64),
                "gene": ["Gene,B", "GeneA"] * 40,
                "cell_id": [1001, -1] * 40,
                "x": np.full(80, 9999),
                "y": np.full(80, 8888),
                "ignored": ['a comma, and a "quote"'] * 80,
            }
        ).to_csv(fixture.root / "detected_transcripts.csv", index=False)
        mocker.patch(
            "spatialdata_io.readers.merscope._transcripts.read_csv_blocks", partial(read_csv_blocks, block_bytes=256)
        )
        completed: list[str] = []
        with Callback(posttask=lambda key, *_: completed.append(str(key))):
            result = merscope(fixture.root)
        assert completed == []
        points = result.points["transcripts"]
        assert points.npartitions > 3
        assert "ignored" not in points.columns
        executed: list[str] = []
        with Callback(posttask=lambda key, *_: executed.append(str(key))):
            first = points.partitions[0].compute()
        assert set(first["gene"]) <= {"Gene,B", "GeneA"}
        assert first["x"].max() < 100
        assert_array_equal(first["y"], np.full(len(first), 0.5))
        assert len(executed) < points.npartitions
        with pytest.raises(ReaderFormatError, match="detected_transcripts"):
            points.partitions[-1].compute()

    @pytest.mark.parametrize("record", ["1,2,0,GeneB,1001,excess", "1,2,0,GeneB"])
    def test_transcript_record_width_fails_even_for_projected_fields(self, tmp_path: Path, record: str) -> None:
        fixture = write_merscope_dataset(tmp_path)
        (fixture.root / "detected_transcripts.csv").write_text(
            "global_x,global_y,global_z,gene,cell_id\n1,2,0,GeneB,1001\n" + record + "\n", encoding="utf-8"
        )
        result = merscope(fixture.root)
        with pytest.raises(ReaderFormatError, match="detected_transcripts"):
            result.points["transcripts"].compute()

    def test_transcript_coordinates_use_correctly_rounded_source_lexemes(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path)
        (fixture.root / "detected_transcripts.csv").write_text(
            "global_x,global_y,global_z,gene,cell_id\n12.947243945462901,2,0,GeneB,1001\n",
            encoding="utf-8",
        )
        points = merscope(fixture.root).points["transcripts"].compute()
        assert_array_equal(points["x"], [12.947243945462901])
        assert points["x"].iloc[0] != 12.9472439454629

    def test_partial_image_reads_one_row_band_and_graphs_serialize(self, tmp_path: Path, mocker: MockerFixture) -> None:
        fixture = write_merscope_dataset(tmp_path)
        source_read = mocker.spy(tiff_dask, "_read_tiff_selection")
        decoder = mocker.spy(tifffile.TiffPage, "asarray")
        completed: list[str] = []
        with Callback(posttask=lambda key, *_: completed.append(str(key))):
            result = merscope(fixture.root, chunks=(1, 16, 16), scale_factors=())
        source_read.assert_not_called()
        decoder.assert_not_called()
        assert completed == []
        image = result.images["mosaic_z0"]
        assert isinstance(image.data, da.Array)
        restored = pickle.loads(pickle.dumps(image.data))  # noqa: S301, RUF100 - Test-owned lazy graph.
        assert_array_equal(restored[1, :1, :1].compute(), [[0]])
        source_read.assert_called_once()
        # The first output chunk intersects only the first two 8-row strips.
        assert source_read.call_args.args[1] == (slice(0, 16), slice(0, 80))
        points = pickle.loads(pickle.dumps(result.points["transcripts"]))  # noqa: S301, RUF100 - Test-owned lazy graph.
        assert points.compute()["cell_id"].tolist() == ["1001", "2002", "3003", "-1"]

    def test_multiband_images_preserve_channels_and_bounded_serialized_crops(
        self, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        fixture = write_merscope_dataset(tmp_path)
        images = fixture.root / "images"
        for path in images.glob("*.tif"):
            path.unlink()
        width = 4096
        rows_per_strip = 128
        bytes_per_strip = rows_per_strip * width * np.dtype(np.uint16).itemsize
        band_rows = rows_per_strip * (tiff_dask.STRIP_BAND_BYTES // bytes_per_strip)
        height = band_rows + rows_per_strip
        source = np.arange(height * width, dtype=np.uint16).reshape(height, width)
        for stain, offset in (("DAPI", 0), ("Cyto", 10_000)):
            tifffile.imwrite(
                images / f"mosaic_{stain}_z0.tif",
                source + offset,
                photometric="minisblack",
                metadata={"axes": "YX"},
                rowsperstrip=rows_per_strip,
            )
        assert source.nbytes > tiff_dask.STRIP_BAND_BYTES
        source_read = mocker.spy(tiff_dask, "_read_tiff_selection")
        tasks = mocker.Mock()
        with Callback(posttask=tasks):
            result = merscope(fixture.root, elements=("mosaics",), scale_factors=(), chunks=(1, band_rows, width))
        tasks.assert_not_called()
        source_read.assert_not_called()
        image = result.images["mosaic_z0"]
        assert image.coords["c"].to_numpy().tolist() == ["Cyto", "DAPI"]
        assert isinstance(image.data, da.Array)
        restored = pickle.loads(pickle.dumps(image.data))  # noqa: S301, RUF100 - Test-owned path-backed graph.
        assert restored.dtype == source.dtype
        assert restored.chunks == ((1, 1), (band_rows, rows_per_strip), (width,))

        assert_array_equal(restored[1, :2, 9:12].compute(), source[:2, 9:12])
        source_read.assert_called_once()
        assert source_read.call_args.args[0].path == images / "mosaic_DAPI_z0.tif"
        assert source_read.call_args.args[1] == (slice(0, band_rows), slice(0, width))

        source_read.reset_mock()
        assert_array_equal(
            restored[0, band_rows : band_rows + 2, 9:12].compute(), source[band_rows : band_rows + 2, 9:12] + 10_000
        )
        source_read.assert_called_once()
        assert source_read.call_args.args[0].path == images / "mosaic_Cyto_z0.tif"
        assert source_read.call_args.args[1] == (slice(band_rows, height), slice(0, width))

        source_read.reset_mock()
        assert_array_equal(
            restored[1, band_rows - 1 : band_rows + 2, 9:12].compute(), source[band_rows - 1 : band_rows + 2, 9:12]
        )
        assert source_read.call_count == 2
        assert {tuple((part.start, part.stop) for part in call.args[1]) for call in source_read.call_args_list} == {
            ((0, band_rows), (0, width)),
            ((band_rows, height), (0, width)),
        }
        assert all(call.args[0].path == images / "mosaic_DAPI_z0.tif" for call in source_read.call_args_list)


class TestPersistence:
    @pytest.mark.parametrize("identifier", [str(2**64 - 1), "007"])
    def test_large_integer_cell_id_is_exact_across_all_public_products(self, tmp_path: Path, identifier: str) -> None:
        fixture = write_merscope_dataset(tmp_path)
        for basename in ("cell_by_gene.csv", "cell_metadata.csv"):
            source = fixture.root / basename
            frame = pd.read_csv(source, index_col=0)
            frame.index = pd.Index([identifier, "2002", "3003"], name=frame.index.name)
            frame.to_csv(source)
        boundary_source = fixture.boundaries
        boundaries = gpd.read_parquet(boundary_source)
        boundaries["EntityID"] = boundaries["EntityID"].astype("str")
        boundaries.loc[boundaries["EntityID"] == "1001", "EntityID"] = identifier
        boundaries.to_parquet(boundary_source)
        transcript_source = fixture.root / "detected_transcripts.csv"
        events = pd.read_csv(transcript_source, index_col=0)
        events["cell_id"] = events["cell_id"].astype("str")
        events.loc[events["cell_id"] == "1001", "cell_id"] = identifier
        events["transcript_id"] = ["ENST000001", "ENST000002", "control-1", "ENST000004"]
        events.to_csv(transcript_source)
        result = merscope(fixture.root)
        store = tmp_path / "identities.zarr"
        result.write(store)
        restored = read_zarr(store)
        for actual in (result, restored):
            assert actual.tables["table"].obs_names.tolist() == [identifier, "2002", "3003"]
            assert actual.shapes["cell_boundaries"].index.tolist() == [identifier, "2002", "3003"]
            points = actual.points["transcripts"].compute()
            assert points["cell_id"].tolist() == [identifier, "2002", "3003", "-1"]
            assert points["transcript_id"].tolist() == ["ENST000001", "ENST000002", "control-1", "ENST000004"]
            assert_array_equal(points["barcode_id"], [0, 1, 2, 3])
            assert_array_equal(points["fov"], [0, 0, 1, 1])
            assert_array_equal(points["z_raw"], [0, 2, 2, 0])

        # The restored table is eager; AnnData also types obs as a backed Dataset2D.
        observations = cast("pd.DataFrame", restored.tables["table"].obs)
        assert observations["fov"].dtype == pd.UInt64Dtype()
        assert observations["fov"].isna().tolist() == [False, True, False]
        assert observations["fov"].dropna().tolist() == [12, 13]
        assert observations["transcript_count"].isna().tolist() == [False, False, True]
        assert observations["transcript_count"].dropna().tolist() == [1, 3]

    def test_wide_counts_and_blank_measurements_never_densify(self, tmp_path: Path, mocker: MockerFixture) -> None:
        fixture = write_merscope_dataset(tmp_path)
        identifiers = [str(2**53 + i + 1) for i in range(1024)]
        values = np.zeros((1024, 130), dtype=np.int64)
        values[np.arange(1024), np.arange(1024) % 128] = np.arange(1024) + 1
        values[0, 128:] = [5, 7]
        pd.DataFrame(
            values,
            index=pd.Index(identifiers, name="cell"),
            columns=[f"Gene{i}" for i in range(128)] + ["Blank-1", "Blank-0"],
        ).to_csv(fixture.root / "cell_by_gene.csv")
        pd.DataFrame(
            {"center_x": np.arange(1024), "center_y": np.zeros(1024), "volume": np.ones(1024)},
            index=pd.Index(identifiers, name="EntityID"),
        ).to_csv(fixture.root / "cell_metadata.csv")
        mocker.patch.object(sparse.csr_array, "toarray", side_effect=AssertionError("counts densified"))
        mocker.patch.object(sparse.csr_array, "todense", side_effect=AssertionError("counts densified"))
        result = merscope(fixture.root, elements=("table",))
        table = result.tables["table"]
        assert isinstance(table.X, sparse.csr_array)
        assert table.X.shape == (1024, 128)
        assert table.X.nnz == 1024
        assert table.obs_names.tolist() == identifiers
        blanks = table.obsm["blank"]
        assert isinstance(blanks, sparse.csr_array)
        assert blanks.shape == (1024, 2)
        assert_array_equal(blanks.data, [5, 7])
        assert table.uns["blank_names"] == ["Blank-1", "Blank-0"]

    @pytest.mark.parametrize(("profile", "reassigned"), [("standard", False), ("cellpose", True), ("watershed", False)])
    def test_zarr_roundtrip_preserves_values_footprints_and_linkage(
        self, tmp_path: Path, profile: Literal["standard", "cellpose", "watershed"], *, reassigned: bool
    ) -> None:
        fixture = write_merscope_dataset(tmp_path / "source", profile=profile, reassigned_transcripts=reassigned)
        result = merscope(fixture.root, vpt_directory=None if profile == "standard" else "vpt")
        table = result.tables["table"]
        assert isinstance(table.X, sparse.csr_array)
        assert isinstance(table.obsm["blank"], sparse.csr_array)
        output = tmp_path / "output.zarr"
        result.write(output)
        restored = read_zarr(output)
        assert restored.attrs == result.attrs
        metadata = json_object(restored.attrs, "spatialdata_io")
        assert json_object(metadata, "dataset", "source") == {
            "analysis": "instrument" if profile == "standard" else "vpt",
            "segmentation": "instrument" if profile == "standard" else profile,
        }
        assert json_object(metadata, "elements", "transcripts", "source") == {
            "event_origin": "vpt" if reassigned else "instrument"
        }

        restored_table = restored.tables["table"]
        assert_equal(restored_table.uns["spatialdata_io_positions"], table.uns["spatialdata_io_positions"], exact=True)
        assert_position_roundtrip(table, tmp_path / "positions")
        assert isinstance(restored_table.X, sparse.csr_array | sparse.csr_matrix)
        assert_array_equal(restored_table.X.data, table.X.data)
        blanks = restored_table.obsm["blank"]
        assert isinstance(blanks, sparse.csr_array | sparse.csr_matrix)
        assert (blanks - table.obsm["blank"]).count_nonzero() == 0
        assert_array_equal(restored_table.uns["blank_names"], ["Blank-1"])
        assert get_table_keys(restored_table) == ("cell_boundaries", "cells_region", "EntityID")
        assert restored_table.obs_names.tolist() == list(fixture.cell_ids)
        assert_array_equal(restored.shapes["cell_boundaries"].geometry.area, [19, 4, 4])
        points = restored.points["transcripts"].compute()
        assignment = "original_cell_id" if profile != "standard" and not reassigned else "cell_id"
        expected = (
            ["9001", "9002", "9003", "-1"] if profile != "standard" and reassigned else ["1001", "2002", "3003", "-1"]
        )
        assert points[assignment].tolist() == expected
        assert "z" not in points.columns
        assert_array_equal(points["z_raw"], [0, 2, 2, 0])

    def test_exact_nullable_integer_persistence(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path)
        metadata = fixture.root / "cell_metadata.csv"
        frame = pd.read_csv(metadata, dtype=str, keep_default_na=False)
        frame["transcript_count"] = ["9007199254740993.0", "", str(2**64 - 1)]
        frame["fov"] = ""
        frame["anisotropy"] = "1"
        frame["solidity"] = "1.5"
        frame.to_csv(metadata, index=False)
        result = merscope(fixture.root, elements=("table",))
        table = result.tables["table"]
        result.write(tmp_path / "data.zarr")
        table.write_h5ad(tmp_path / "table.h5ad")
        for observed in (
            table,
            read_zarr(tmp_path / "data.zarr").tables["table"],
            ad.read_h5ad(tmp_path / "table.h5ad"),
        ):
            values = observed.obs["transcript_count"]
            assert values.dtype == pd.UInt64Dtype()
            assert values.tolist() == [2**53 + 1, pd.NA, 2**64 - 1]
            assert observed.obs["fov"].isna().all()
            assert observed.obs["fov"].dtype == pd.UInt64Dtype()
            assert observed.obs["solidity"].tolist() == [1.5] * 3


class TestProvenance:
    def test_filesystem_root_omits_unavailable_identity(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path, profile="cellpose2")
        data = merscope(tmp_path.anchor, elements=("table",), vpt_directory=fixture.analysis)
        assert json_object(data.attrs, "spatialdata_io", "dataset") == {"source": {"analysis": "vpt"}}
        assert {"slide", "region", "dataset_id"}.isdisjoint(data.tables["table"].obs.columns)

    def test_staged_acquisition_and_literal_overrides(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path)
        root = fixture.root.rename(fixture.root.with_name("region 1"))
        stage = tmp_path / "alias"
        stage.symlink_to(root, target_is_directory=True)
        result = merscope(stage, elements=("table",))
        metadata = json_object(result.attrs, "spatialdata_io")
        assert "elements" not in metadata
        assert metadata["dataset"] == {
            "slide_id": "slide",
            "region_id": "region 1",
            "dataset_id": "slide_region 1",
            "source": {"analysis": "instrument"},
        }
        assert result.tables["table"].obs["region"].tolist() == ["region 1"] * 3
        for slide, region in (("a_b", "c"), ("a", "b_c")):
            selected = merscope(stage, elements=("cell_boundaries", "table"), slide_id=slide, region_id=region)
            assert json_object(selected.attrs, "spatialdata_io", "dataset") == {
                "slide_id": slide,
                "region_id": region,
                "dataset_id": "a_b_c",
                "source": {"analysis": "instrument", "segmentation": "instrument"},
            }
            assert set(selected.shapes) == {"cell_boundaries"}
            assert get_table_keys(selected.tables["table"]) == ("cell_boundaries", "cells_region", "EntityID")
            assert_array_equal(selected.tables["table"].obsm["spatial"], result.tables["table"].obsm["spatial"])

    @pytest.mark.parametrize("profile", ["standard", "cellpose"])
    def test_out_of_root_symlinks_require_the_relaxed_policy(
        self,
        tmp_path: Path,
        link_outside_root: Callable[[Path], Path],
        profile: Literal["standard", "cellpose"],
    ) -> None:
        fixture = write_merscope_dataset(tmp_path, profile=profile)
        expected = merscope(fixture.root, vpt_directory=fixture.vpt_directory)
        link_outside_root(fixture.analysis / "cell_by_gene.csv")
        link_outside_root(fixture.root / "images" / "mosaic_DAPI_z0.tif")

        with pytest.raises(ReaderFormatError, match="path_policy='relaxed'"):
            merscope(fixture.root, vpt_directory=fixture.vpt_directory)

        relaxed = merscope(fixture.root, vpt_directory=fixture.vpt_directory, path_policy="relaxed")
        assert_spatial_data_objects_are_identical(relaxed, expected)

    def test_original_events_keep_their_own_vocabulary(self, tmp_path: Path) -> None:
        fixture = write_merscope_dataset(tmp_path, profile="cellpose2")
        counts = fixture.root / "cell_by_gene.csv"
        counts.write_text("cell,Unused,ZeroGene,GeneA,GeneB,Blank-1\nbroken body\n")
        with pytest.warns(UserWarning, match="merscope.*VPT.*instrument transcripts.*original_cell_id"):
            data = merscope(fixture.root, elements=("table", "transcripts"), vpt_directory="vpt")
        assert data.tables["table"].var_names.tolist() == ["GeneB", "GeneA", "ZeroGene"]
        assert json_object(data.attrs, "spatialdata_io", "dataset", "source") == {"analysis": "vpt"}
        points = data.points["transcripts"]
        assert _instance_key(points) is None
        assert points["gene"].cat.known
        before = points.compute()
        assert before["gene"].cat.categories.tolist() == ["Unused", "ZeroGene", "GeneA", "GeneB", "Blank-1"]
        assert before["original_cell_id"].tolist() == ["1001", "2002", "3003", "-1"]
        dest = tmp_path / "paired.zarr"
        data.write(dest)
        fixture.root.rename(tmp_path / "moved")
        restored = read_zarr(dest)
        assert restored.attrs == data.attrs
        after = restored.points["transcripts"].compute()
        assert after["gene"].cat.categories.tolist() == before["gene"].cat.categories.tolist()
        assert after.index.equals(before.index)
        assert after["original_cell_id"].tolist() == before["original_cell_id"].tolist()

    @pytest.mark.parametrize("reassigned", [False, True])
    def test_bad_paired_header_never_switches_origin(self, tmp_path: Path, *, reassigned: bool) -> None:
        fixture = write_merscope_dataset(tmp_path, profile="watershed", reassigned_transcripts=reassigned)
        source = fixture.analysis if reassigned else fixture.root
        (source / "cell_by_gene.csv").write_text("cell,A,A\n")
        with pytest.raises(ReaderFormatError, match=r"cell_by_gene\.csv"):
            merscope(fixture.root, elements=("transcripts",), vpt_directory="vpt")

    def test_reassignment_requires_valid_file_and_finite_heights(self, tmp_path: Path, mocker: MockerFixture) -> None:
        fixture = write_merscope_dataset(tmp_path, profile="cellpose")
        events = fixture.analysis / "detected_transcripts.csv"
        events.symlink_to(fixture.analysis / "absent")
        with pytest.raises(FileNotFoundError):
            merscope(fixture.root, elements=("transcripts",), vpt_directory="vpt")
        events.unlink()
        events.write_text("gene,global_x,global_y,global_z\n" + "GeneA,1,2,2.5\n" * 30 + "GeneB,3,4,inf\n")
        mocker.patch(
            "spatialdata_io.readers.merscope._transcripts.read_csv_blocks", partial(read_csv_blocks, block_bytes=128)
        )
        data = merscope(fixture.root, elements=("transcripts",), vpt_directory="vpt")
        assert json_object(data.attrs, "spatialdata_io", "elements", "transcripts", "source") == {"event_origin": "vpt"}
        points = data.points["transcripts"]
        assert _instance_key(points) is None
        assert {"cell_id", "original_cell_id"}.isdisjoint(points.columns)
        assert points.get_partition(0).compute()["z_raw"].eq(2.5).all()
        with pytest.raises(ReaderFormatError, match="global_z"):
            points.get_partition(points.npartitions - 1).compute()


@pytest.mark.parametrize("calibration", [True, False])
def test_all_without_mosaic_files(tmp_path: Path, *, calibration: bool) -> None:
    root = write_merscope_dataset(tmp_path / "input").root
    for image in (root / "images").glob("*.tif"):
        image.unlink()
    if not calibration:
        (root / "images/micron_to_mosaic_pixel_transform.csv").unlink()
    (root / "cell_boundaries.parquet").unlink()
    expected = merscope(root, elements=("table", "transcripts"))
    assert_spatial_data_objects_are_identical(merscope(root, elements="all"), expected)
    with pytest.raises(ReaderFormatError, match="no supported mosaic"):
        merscope(root, elements=("mosaics",))
    if calibration:
        stored = check_all_products("merscope", root, tmp_path / "products.zarr", expected)
        for data in (expected, stored):
            np.testing.assert_array_equal(data.tables["table"].obsm["spatial"], [[2, 2], [10, 1], [21, 1]])


def test_control_panel_keeps_transcript_vocabulary(tmp_path: Path) -> None:
    root = write_merscope_dataset(tmp_path).root
    counts = root / "cell_by_gene.csv"
    counts.write_text(counts.read_text().replace("ZeroGene", "Blank-0"))
    events = root / "detected_transcripts.csv"
    events.write_text(events.read_text().replace("ZeroGene", "Blank-0"))
    result = merscope(root, elements=("transcripts", "table"))
    assert result.tables["table"].uns["blank_names"] == ["Blank-1", "Blank-0"]
    assert result.points["transcripts"].compute()["gene"].tolist()[-1] == "Blank-0"
    result.write(tmp_path / "panel.zarr")
    restored = read_zarr(tmp_path / "panel.zarr")
    assert_array_equal(restored.tables["table"].uns["blank_names"], ["Blank-1", "Blank-0"])
    assert restored.points["transcripts"].compute()["gene"].tolist()[-1] == "Blank-0"


def test_vpt_fallback_rejects_reserved_instrument_feature(tmp_path: Path, mocker: MockerFixture) -> None:
    root = write_merscope_dataset(tmp_path, profile="cellpose2").root
    counts = root / "cell_by_gene.csv"
    counts.write_text("cell,__UNKNOWN_CATEGORIES__,GeneB,GeneA,ZeroGene,Blank-1\n")
    tasks = mocker.Mock()
    with Callback(pretask=tasks), pytest.raises(ReaderFormatError, match="__UNKNOWN_CATEGORIES__") as error:
        merscope(root, elements=("table", "transcripts"), vpt_directory="vpt")
    assert any(str(counts) in note for note in error.value.__notes__)
    tasks.assert_not_called()


def test_all_available_products(tmp_path: Path) -> None:
    root = tmp_path / "input"
    root.mkdir()
    root = write_merscope_dataset(root).root
    expected = merscope(
        root,
        elements=("table", "transcripts", "mosaics", "cell_boundaries", "cell_boundary_slices"),
        boundary_z_layers=(0, 2),
    )
    stored = check_all_products("merscope", root, tmp_path / "available.zarr", expected)
    for result in (expected, stored):
        for image in result.images.values():
            # The export maps µm to pixels as (2x + y/4 + 10, 3y - 7).
            assert isinstance(image, DataArray)
            check_pixels(image, "global", [[0, 0], [1, 0], [4, 3]], [[-5.0625, 2.5], [-4.5625, 2.5], [-3.1875, 3.5]])
        points = result.points["transcripts"]
        events = points.compute()
        xy = events[["x", "y"]].to_numpy(dtype=np.float64)
        check_mapping(get_transformation(points, "global"), xy, [[2, 2], [10, 1], [21, 1], [8, 6]])
        np.testing.assert_array_equal(events["z_raw"], [0, 2, 2, 0])


def test_all_events_without_cell_metadata(tmp_path: Path) -> None:
    root = write_merscope_dataset(tmp_path).root
    (root / "cell_metadata.csv").unlink()
    result = merscope(root, elements="all", boundary_z_layers=(2, 0))
    assert not result.tables
    assert list(result.points) == ["transcripts"]
    assert list(result.shapes) == ["cell_boundaries", "cell_boundaries_z2", "cell_boundaries_z0"]
    (root / "cell_by_gene.csv").unlink()
    with pytest.raises(FileNotFoundError) as caught:
        merscope(root, elements="all")
    assert caught.value.filename == str(root / "cell_by_gene.csv")


def test_docstring_merscope(tmp_path: Path, run_docstring: RunDocstring) -> None:
    write_merscope_dataset(tmp_path)
    run_docstring(merscope)


def test_all_uses_vpt_cells_and_the_available_event_pair(tmp_path: Path) -> None:
    fixture = write_merscope_dataset(tmp_path, profile="cellpose2")
    (fixture.root / "cell_by_gene.csv").write_text("cell,Unused,ZeroGene,GeneA,GeneB,Blank-1\n")
    with pytest.warns(UserWarning, match="original_cell_id"):
        result = merscope(fixture.root, elements="all", vpt_directory="vpt")
    assert result.tables["table"].obs_names.tolist() == ["9001", "9002", "9003"]
    assert list(result.shapes) == ["cell_boundaries", "cell_boundaries_z0", "cell_boundaries_z2"]
    events = result.points["transcripts"].compute()
    assert events["gene"].cat.categories.tolist() == ["Unused", "ZeroGene", "GeneA", "GeneB", "Blank-1"]
    assert events["original_cell_id"].tolist() == ["1001", "2002", "3003", "-1"]

    (fixture.analysis / "detected_transcripts.csv").write_text("global_y,gene,global_x,cell_id\n1,GeneA,2,9001\n")
    (fixture.root / "detected_transcripts.csv").unlink()
    current = merscope(fixture.root, elements="all", vpt_directory="vpt").points["transcripts"].compute()
    assert current["gene"].cat.categories.tolist() == ["GeneB", "Blank-1", "GeneA", "ZeroGene"]
    assert current["cell_id"].tolist() == ["9001"]


def test_all_requires_products_for_explicit_options(tmp_path: Path) -> None:
    (tmp_path / "cell_by_gene.csv").touch()
    (tmp_path / "cell_metadata.csv").touch()
    with pytest.raises(ValueError, match="mosaics"):
        merscope(tmp_path, elements="all", stains=("DAPI",))
    with pytest.raises(ValueError, match="invalid_geometries"):
        merscope(tmp_path, elements="all", invalid_geometries="drop")
    with pytest.raises(FileNotFoundError) as caught:
        merscope(tmp_path, elements="all", boundary_z_layers=(1,))
    assert caught.value.filename == str(tmp_path / "cell_boundaries.parquet")

    (tmp_path / "vpt").mkdir()
    with pytest.raises(ReaderFormatError, match="no available elements"):
        merscope(tmp_path, elements="all", vpt_directory="vpt")
    (tmp_path / "images").mkdir()
    (tmp_path / "images/mosaic_DAPI_z0.tif").touch()
    with pytest.raises(ValueError, match="vpt_directory"):
        merscope(tmp_path, elements="all", vpt_directory="vpt")
