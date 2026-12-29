"""Check prepared DBiT data through the public reader and stored results."""

from __future__ import annotations

import json
import pickle
import struct
from typing import TYPE_CHECKING

import anndata as ad
import imagecodecs
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import spatialdata as sd
import tifffile
import zarr
from dask.callbacks import Callback
from scipy import sparse
from spatialdata.models import get_table_keys
from spatialdata.transformations import Identity, Scale, get_transformation
from tifffile.zarr import ZarrTiffStore
from xarray import DataArray, DataTree
from zarr.codecs import ZstdCodec

import spatialdata_io.readers._utils.image._encoded as encoded
import spatialdata_io.readers._utils.image.tiff.read as tiff_tasks
from spatialdata_io import __version__, dbit
from spatialdata_io._cli import cli
from spatialdata_io.readers._utils.errors import ReaderFormatError
from tests._assertions import json_object
from tests.integration._coordinates import check_grid, check_mapping
from tests.integration._elements import check_all_products
from tests.integration.readers.dbit._fixtures import IDS, write_layout

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner
    from pytest_mock import MockerFixture

    from tests.integration._docstrings import RunDocstring


def test_source_order_and_annotations(tmp_path: Path) -> None:
    write_layout(tmp_path)
    path = tmp_path / "sample.h5ad"
    source = ad.read_h5ad(path)
    assert isinstance(source.obs, pd.DataFrame)
    source.obs = source.obs.rename(columns={"cell_type": "cell type"})
    source.uns["cell type_colors"] = source.uns.pop("cell_type_colors")
    source.write_h5ad(path)
    before = path.read_bytes()
    with pytest.warns(UserWarning, match="cell type"):
        result = dbit(tmp_path, dataset_id="table")
    assert path.read_bytes() == before
    assert list(result.tables) == ["table"]
    assert list(result.shapes) == ["spot_squares"]
    assert not result.images
    assert isinstance(result.tables["table"].X, sparse.csr_array)
    assert isinstance(result.tables["table"].layers["counts"], sparse.csr_array)
    result.tables["table"].write_h5ad(tmp_path / "out.h5ad")
    result.write(tmp_path / "out.zarr")
    stored = sd.read_zarr(tmp_path / "out.zarr")
    assert (
        stored.attrs
        == result.attrs
        == {
            "spatialdata_io": {
                "reader": "dbit",
                "package_version": __version__,
                "dataset": {"dataset_id": "table"},
                "elements": {"spot_squares": {"grid_side": 2, "grid_axes": ["B", "A"], "spot_inset": 0.125}},
            }
        }
    )
    for data in (result, stored):
        squares = data.shapes["spot_squares"]
        assert squares.index.tolist() == IDS
        assert squares.index.name == "spot_id"
        np.testing.assert_array_equal(squares.centroid.get_coordinates(), [[0.5, 1.5], [1.5, 0.5]])
        # B selects the column and A the row. The 1/8 inset changes only the edges.
        np.testing.assert_array_equal(squares.bounds, [[0.125, 1.125, 0.875, 1.875], [1.125, 0.125, 1.875, 0.875]])
        assert get_transformation(squares, get_all=True) == {"dbit_table_grid": Identity()}
    for table in (result.tables["table"], stored.tables["table"], ad.read_h5ad(tmp_path / "out.h5ad")):
        _check_table(table, source)


def _check_table(table: ad.AnnData, source: ad.AnnData) -> None:
    assert isinstance(source.obs, pd.DataFrame)
    assert table.obs_names.tolist() == IDS
    assert table.var_names.tolist() == ["007", "gene-a"]
    assert get_table_keys(table) == ("spot_squares", "region", "spot_id")
    assert isinstance(table.obs, pd.DataFrame)
    assert table.obs["spot_id"].tolist() == IDS
    assert table.obs["region"].tolist() == ["spot_squares"] * 2
    np.testing.assert_array_equal(
        table.obs[["array_B", "array_A"]].to_numpy(), np.array([[1, 2], [2, 1]], dtype=np.uint16), strict=True
    )
    np.testing.assert_array_equal(table.obsm["spatial_grid"], [[0.5, 1.5], [1.5, 0.5]], strict=True)
    assert "spatial" not in table.obsm
    np.testing.assert_array_equal(table.obsm["spatial_source"], source.obsm["spatial"], strict=True)
    assert isinstance(table.var, pd.DataFrame)
    assert isinstance(source.var, pd.DataFrame)
    pd.testing.assert_frame_equal(table.var, source.var)
    pd.testing.assert_frame_equal(
        table.obs[["sample", "pixel_id", "cell_type", "score"]],
        source.obs.rename(columns={"cell type": "cell_type"}),
    )
    assert table.obs["cell_type"].cat.categories.tolist() == ["T", "unused", "B"]
    assert table.var["class"].cat.categories.tolist() == ["x", "y", "z"]
    np.testing.assert_array_equal(table.uns["cell_type_colors"], ["red", "grey", "blue"])
    np.testing.assert_array_equal(table.uns["class_colors"], ["orange", "green", "purple"])
    assert table.uns["experiment"]["nested key"] == 4
    positions = table.uns["spatialdata_io_positions"]
    assert positions["schema_version"] == 1
    grid = positions["coordinates"]["spatial_grid"]
    assert grid["units"] == "grid"
    assert grid["frame"] == "dbit_table_grid"
    np.testing.assert_array_equal(grid["axes"], ["x", "y"])
    assert "centres" in grid["position"]
    for actual, values in ((table.X, [3, 1, 2]), (table.layers["counts"], [6, 2, 4])):
        assert isinstance(actual, sparse.csr_array | sparse.csr_matrix)
        assert actual.has_canonical_format
        np.testing.assert_array_equal(actual.data, np.array(values, dtype=np.int32), strict=True)
        np.testing.assert_array_equal(actual.indices, [0, 0, 1])
        np.testing.assert_array_equal(actual.indptr, [0, 1, 3])
    np.testing.assert_array_equal(table.layers["quality"], source.layers["quality"], strict=True)
    np.testing.assert_array_equal(table.varm["weights"], source.varm["weights"], strict=True)
    np.testing.assert_array_equal(table.varp["links"], source.varp["links"], strict=True)
    assert table.raw is not None
    assert source.raw is not None
    assert table.raw.var_names.tolist() == ["a", "b", "c"]
    for actual, expected in ((table.raw.X, source.raw.X), (table.obsp["distances"], source.obsp["distances"])):
        assert isinstance(actual, sparse.csr_array | sparse.csr_matrix)
        assert isinstance(expected, sparse.csr_array | sparse.csr_matrix)
        np.testing.assert_array_equal(actual.data, expected.data, strict=True)
        np.testing.assert_array_equal(actual.indices, expected.indices)
        np.testing.assert_array_equal(actual.indptr, expected.indptr)


class TestDbitImages:
    """Keep image semantics and grid coordinates correct without eager pixel I/O."""

    @pytest.mark.parametrize("compressed", [False, True])
    def test_stored_tile_chunks_partial_reads_serialization_and_closure(
        self, tmp_path: Path, mocker: MockerFixture, *, compressed: bool
    ) -> None:
        source = np.arange(2 * 32 * 48, dtype=np.uint16).reshape(2, 32, 48)
        path = tmp_path / "histology.tif"
        tifffile.imwrite(
            path,
            source,
            tile=(16, 16),
            compression="deflate" if compressed else None,
            photometric="minisblack",
            metadata={"axes": "CYX"},
        )
        decode = mocker.spy(tiff_tasks, "_read_tiff_selection")
        tasks: list[str] = []

        # Chunks equal to the 16-pixel stored tiles; default tiles would merge
        # every tile of a channel into one chunk.
        with Callback(pretask=lambda key, *_: tasks.append(str(key))):
            result = dbit(
                tmp_path,
                dataset_id="run",
                elements=("tissue_image",),
                tissue_image_file="histology.tif",
                chunks=(1, 16, 16),
                scale_factors=(),
            )

        assert not tasks
        assert decode.call_count == 0

        image = result.images["tissue_image"]
        assert isinstance(image, DataArray)
        assert image.dims == ("c", "y", "x")
        assert image.shape == source.shape
        assert image.dtype == np.dtype(np.uint16)
        assert image.data.chunksize == (1, 16, 16)
        assert image.coords["c"].to_numpy().tolist() == [0, 1]
        assert get_transformation(image, get_all=True) == {"dbit_run_tiff_s0_l0_pixels": Identity()}

        # Pickle before installing resource trackers: the graph must retain only paths and selection state.
        restored = pickle.loads(pickle.dumps(image.data))  # noqa: S301, RUF100 - Only deserialize this test's own graph.
        close_file = mocker.spy(tifffile.FileHandle, "close")

        np.testing.assert_array_equal(
            restored[1:, 17:19, 34:37].compute(scheduler="synchronous"), source[1:, 17:19, 34:37]
        )

        assert decode.call_count == 1
        assert decode.call_args.args[1] == (slice(1, 2), slice(16, 32), slice(32, 48))
        assert close_file.call_count >= 1

    @pytest.mark.parametrize("suffix", [".png", ".jpeg"])
    def test_encoded_rgb_is_lazy_and_closes_whole_frame_decode(
        self, tmp_path: Path, mocker: MockerFixture, suffix: str
    ) -> None:
        source = np.arange(8 * 10 * 3, dtype=np.uint8).reshape(8, 10, 3)
        path = tmp_path / f"histology{suffix}"
        if suffix == ".png":
            path.write_bytes(imagecodecs.png_encode(source))
            expected = source
        else:
            path.write_bytes(imagecodecs.jpeg8_encode(source, level=95))
            expected = imagecodecs.jpeg8_decode(path.read_bytes())
        decode = mocker.spy(encoded.imagecodecs, "png_decode" if suffix == ".png" else "jpeg8_decode")

        result = dbit(
            tmp_path,
            dataset_id="run",
            elements=("tissue_image",),
            tissue_image_file=path,
            chunks=(1, 4, 5),
            scale_factors=(),
        )

        assert decode.call_count == 0
        image = result.images["tissue_image"]
        assert isinstance(image, DataArray)
        assert image.data.chunksize == (1, 4, 5)
        assert image.coords["c"].to_numpy().tolist() == ["r", "g", "b"]

        np.testing.assert_array_equal(
            image.data[:, :2, :3].compute(scheduler="synchronous"), expected[:2, :3].transpose(2, 0, 1)
        )

        assert decode.call_count == 1
        assert decode.call_args.args[0].closed is True

    @pytest.mark.parametrize(
        ("name", "samples", "expected"),
        [
            ("rgba.png", 4, ["r", "g", "b", "a"]),
            ("gray-alpha.png", 2, [0, 1]),
            ("gray.png", 1, [0]),
            ("gray.jpeg", 1, [0]),
        ],
    )
    def test_encoded_channels_follow_the_declared_colour_type(
        self, tmp_path: Path, name: str, samples: int, expected: list[str | int]
    ) -> None:
        shape = (8, 10) if samples == 1 else (8, 10, samples)
        source = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
        path = tmp_path / name
        encode = imagecodecs.png_encode if path.suffix == ".png" else imagecodecs.jpeg8_encode
        path.write_bytes(encode(source))

        image = dbit(tmp_path, dataset_id="run", elements=("tissue_image",), tissue_image_file=path).images[
            "tissue_image"
        ]

        assert image.coords["c"].to_numpy().tolist() == expected
        assert image.shape == (samples, 8, 10)

    @pytest.mark.parametrize("fail", [False, True])
    def test_compute_closes_tiff_and_store_on_success_and_failure(
        self, tmp_path: Path, mocker: MockerFixture, *, fail: bool
    ) -> None:
        path = tmp_path / "histology.tif"
        # Compressed strips use the Zarr store whose closure is observed.
        tifffile.imwrite(path, np.ones((16, 16), dtype=np.uint8), rowsperstrip=4, compression="zlib")
        image = dbit(tmp_path, dataset_id="run", elements=("tissue_image",), tissue_image_file=path).images[
            "tissue_image"
        ]

        # Install trackers after metadata inspection to observe only task-owned resources.
        reads = mocker.spy(tiff_tasks, "_read_tiff_selection")
        closed_handles: list[tifffile.FileHandle] = []
        closed_stores: list[ZarrTiffStore] = []
        original_file_close = tifffile.FileHandle.close
        original_store_close = ZarrTiffStore.close

        def close_file(handle: tifffile.FileHandle) -> None:
            original_file_close(handle)
            closed_handles.append(handle)

        def close_store(store: ZarrTiffStore) -> None:
            original_store_close(store)
            closed_stores.append(store)

        mocker.patch.object(tifffile.FileHandle, "close", new=close_file)
        mocker.patch.object(ZarrTiffStore, "close", new=close_store)

        if fail:
            mocker.patch.object(tiff_tasks.zarr, "open_array", side_effect=RuntimeError("injected source failure"))
            with pytest.raises(RuntimeError, match="injected source failure"):
                image.data.compute(scheduler="synchronous")
        else:
            np.testing.assert_array_equal(
                image.data.compute(scheduler="synchronous"), np.ones((1, 16, 16), dtype=np.uint8)
            )

        assert closed_handles
        assert all(handle.closed for handle in closed_handles)
        assert len(closed_stores) == reads.call_count > 0

    def test_selected_series_and_level_determine_spatial_scale(self, tmp_path: Path) -> None:
        write_layout(tmp_path)
        path = tmp_path / "histology.tif"
        with tifffile.TiffWriter(path) as writer:
            writer.write(np.zeros((12, 16), dtype=np.uint8), metadata={"axes": "YX"})
            writer.write(
                np.ones((4, 12, 16), dtype=np.uint16),
                subifds=1,
                photometric="minisblack",
                metadata={"axes": "CYX"},
            )
            writer.write(
                np.full((4, 6, 8), 17, dtype=np.uint16),
                subfiletype=1,
                photometric="minisblack",
                metadata={"axes": "CYX"},
            )

        for level, width, height, marker, landmark in ((0, 16, 12, 1, [4, 9]), (1, 8, 6, 17, [2, 4.5])):
            result = dbit(
                tmp_path,
                dataset_id="sample",
                tissue_image_file=path,
                tiff_series=1,
                tiff_level=level,
                image_alignment="grid_extent",
                scale_factors=(2,),
            )
            frame = f"dbit_sample_tiff_s1_l{level}_pixels"
            dest = tmp_path / f"level{level}.zarr"
            result.write(dest)
            for data in (result, sd.read_zarr(dest)):
                elements = json_object(data.attrs, "spatialdata_io", "elements")
                assert elements["tissue_image"] == {
                    "frame": frame,
                    "units": "pixel",
                    "width": width,
                    "height": height,
                    "source": {"tiff_series": 1, "tiff_level": level},
                }
                assert json_object(elements, "spot_squares")["image_alignment"] == "grid_extent"
                image = data.images["tissue_image"]
                assert isinstance(image, DataTree)
                assert get_transformation(image, get_all=True) == {frame: Identity()}
                check_grid(image, frame, first=(0.5, 0.5), spacing=(1, 1))
                native = next(iter(image["scale0"].data_vars.values()))
                np.testing.assert_array_equal(
                    native.data.compute(), np.full((4, height, width), marker, dtype=np.uint16), strict=True
                )
                squares = data.shapes["spot_squares"]
                transform = get_transformation(squares, to_coordinate_system=frame)
                assert isinstance(transform, Scale)
                xy = squares.centroid.get_coordinates().to_numpy()
                check_mapping(transform, xy, [landmark, [width * 0.75, height * 0.25]])
            image_only = dbit(
                tmp_path,
                elements=["tissue_image"],
                dataset_id="sample",
                tissue_image_file=path,
                tiff_series=1,
                tiff_level=level,
            )
            assert image_only.coordinate_systems == [frame]
        first = dbit(tmp_path, elements=["tissue_image"], dataset_id="sample", tissue_image_file=path, tiff_series=0)
        assert first.coordinate_systems == ["dbit_sample_tiff_s0_l0_pixels"]


@pytest.mark.parametrize("height", [8, 10])
def test_unregistered_frames_and_independent_selection(tmp_path: Path, height: int) -> None:
    write_layout(tmp_path)
    path = tmp_path / "tissue_lowres_image.png"
    path.write_bytes(imagecodecs.png_encode(np.arange(height * 10, dtype=np.uint8).reshape(height, 10)))
    default = dbit(tmp_path, dataset_id="_")
    both = dbit(tmp_path, dataset_id="_", elements=["tissue_image", "spots"])
    store = tmp_path / "independent.zarr"
    both.write(store)
    for data in (default, both, sd.read_zarr(store)):
        assert set(data.coordinate_systems) == {"dbit___grid", "dbit___image_pixels"}
        assert get_transformation(data.shapes["spot_squares"], get_all=True) == {"dbit___grid": Identity()}
        image = data.images["tissue_image"]
        assert get_transformation(image, get_all=True) == {"dbit___image_pixels": Identity()}
        check_grid(image, "dbit___image_pixels", first=(0.5, 0.5), spacing=(1, 1))
        squares = json_object(data.attrs, "spatialdata_io", "elements", "spot_squares")
        assert squares["image_alignment"] == "unregistered"
        assert data.tables["table"].obs_names.tolist() == IDS
    path.rename(tmp_path / "pixels")
    path.symlink_to("missing")
    spots = dbit(tmp_path, elements=["spots"], dataset_id="other")
    assert not spots.images
    assert spots.coordinate_systems == ["dbit_other_grid"]
    np.testing.assert_array_equal(spots.tables["table"].obsm["spatial_grid"], both.tables["table"].obsm["spatial_grid"])
    path.unlink()
    path.symlink_to("pixels")
    (tmp_path / "more.h5ad").touch()
    (tmp_path / "barcode_list.txt").write_bytes(b"malformed")
    image = dbit(tmp_path, elements=["tissue_image"], dataset_id="other")
    assert not image.tables
    assert not image.shapes
    metadata = json_object(image.attrs, "spatialdata_io")
    assert metadata["dataset"] == {"dataset_id": "other"}
    assert metadata["elements"] == {
        "tissue_image": {"frame": "dbit_other_image_pixels", "units": "pixel", "width": 10, "height": height}
    }


@pytest.mark.parametrize(
    "options",
    [
        {"elements": ["tissue_image", "spots"]},
        {"tissue_image_file": "other.png"},
        {"image_alignment": "grid_extent"},
        {"scale_factors": ()},
        {"chunks": 64},
    ],
)
def test_missing_required_image(tmp_path: Path, options: dict[str, object]) -> None:
    write_layout(tmp_path)
    with pytest.raises(FileNotFoundError) as caught:
        dbit(tmp_path, **options)  # pyrefly: ignore[bad-argument-type] - Exercise independent optional keyword combinations.
    assert caught.value.filename == str(tmp_path / str(options.get("tissue_image_file", "tissue_lowres_image.png")))


def test_bad_raster_precedes_table_allocation(tmp_path: Path, mocker: MockerFixture) -> None:
    write_layout(tmp_path)
    (tmp_path / "tissue_lowres_image.png").write_bytes(b"broken")
    read = mocker.spy(ad, "read_h5ad")
    with pytest.raises(ValueError, match="PNG"):
        dbit(tmp_path)
    read.assert_not_called()


def test_sparse_fifty_channel_grid(tmp_path: Path, mocker: MockerFixture) -> None:
    # Fixed-width base-four sequences, identical on both axes.
    bases = ["".join("ACGT"[(i >> shift) & 3] for shift in range(14, -1, -2)) for i in range(50)]
    (tmp_path / "barcode_list.txt").write_text(
        "".join(f"{axis}{n}\t{seq}\n" for axis in "AB" for n, seq in enumerate(bases, 1)), encoding="utf-8"
    )
    ids = [b + a for b in reversed(bases) for a in bases]
    matrix = sparse.csr_array(
        (np.ones(2500, dtype=np.uint32), (np.arange(2500), np.arange(2500) * 10)), shape=(2500, 25000)
    )
    path = tmp_path / "source.h5ad"
    table = ad.AnnData(matrix, obs=pd.DataFrame(index=ids))
    table.write_h5ad(path)
    for cls in (sparse.csr_array, sparse.csr_matrix):
        mocker.patch.object(cls, "toarray", side_effect=AssertionError("dense expression"))
    result = dbit(tmp_path)
    actual = result.tables["table"]
    assert isinstance(actual.X, sparse.csr_array)
    np.testing.assert_array_equal(actual.X.indices, matrix.indices)
    assert actual.obs_names.tolist() == ids
    assert {"sample", "pixel_id"}.isdisjoint(actual.obs)
    np.testing.assert_array_equal(actual.obsm["spatial_grid"][[0, -1]], [[49.5, 0.5], [0.5, 49.5]])
    table[[2450, 1802]].copy().write_h5ad(path)
    tifffile.imwrite(tmp_path / "image.tif", np.zeros((100, 200), dtype=np.uint8))
    subset = dbit(tmp_path, tissue_image_file="image.tif", image_alignment="grid_extent", dataset_id="run")
    squares = subset.shapes["spot_squares"]
    assert squares.index.tolist() == [ids[2450], ids[1802]]
    np.testing.assert_array_equal(squares.centroid.get_coordinates(), [[0.5, 0.5], [13.5, 2.5]])
    assert get_transformation(squares, to_coordinate_system="dbit_run_tiff_s0_l0_pixels") == Scale(
        [4, 2], axes=("x", "y")
    )


def test_expression_slots_and_duplicate_sums(tmp_path: Path) -> None:
    write_layout(tmp_path)
    path = tmp_path / "sample.h5ad"
    source = ad.read_h5ad(path)
    source.X = sparse.csr_array((np.array([100, 100, 7], dtype=np.int8), [0, 0, 1], [0, 2, 3]), shape=(2, 2))
    source.layers["counts"] = sparse.csc_array(
        (np.array([20, 30, 7], dtype=np.uint8), [0, 0, 1], [0, 2, 3]), shape=(2, 2)
    )
    source.write_h5ad(path)
    with pytest.warns(UserWarning, match="sample.h5ad.*combined") as messages:
        table = dbit(tmp_path).tables["table"]
    assert len(messages) == 1
    assert isinstance(table.X, sparse.csr_array)
    assert table.X.has_canonical_format
    np.testing.assert_array_equal(table.X.data, np.array([200, 7], dtype=np.float32), strict=True)
    counts = table.layers["counts"]
    assert isinstance(counts, sparse.csr_array)
    np.testing.assert_array_equal(counts.data, np.array([50, 7], dtype=np.uint8), strict=True)
    source.layers["counts"] = sparse.csr_array(
        (np.array([2**63, 2**63, 1], dtype=np.uint64), [0, 0, 1], [0, 2, 3]), shape=(2, 2)
    )
    source.write_h5ad(path)
    with pytest.raises(ValueError, match="exceed"):
        dbit(tmp_path)
    source.X = np.array([[1, np.nan], [0, 1]])
    source.write_h5ad(path)
    with pytest.raises(ValueError, match="finite"):
        dbit(tmp_path)


@pytest.mark.cli
def test_staged_cli_matches_python(tmp_path: Path, runner: CliRunner, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "dataset"
    root.mkdir()
    write_layout(root)
    pixels = np.arange(2 * 8 * 10, dtype=np.uint16).reshape(2, 8, 10)
    tifffile.imwrite(root / "payload", pixels, metadata={"axes": "CYX"}, photometric="minisblack")
    (root / "crop.tif").symlink_to("payload")
    (tmp_path / "crop.tif").write_bytes(b"wrong file")
    data = dbit(
        "dataset",
        elements=("spots", "tissue_image"),
        dataset_id="embryo",
        tissue_image_file="crop.tif",
        image_alignment="grid_extent",
        spot_inset=0.0,
        scale_factors=(),
        chunks=(1, 256, 256),
    )
    data.write("python.zarr", raster_compressor={"zstd": 3}, shapes_geometry_encoding="geoarrow")
    args = [
        "dbit",
        "-i",
        "dataset",
        "-o",
        "cli.zarr",
        "--elements",
        "spots",
        "--elements",
        "tissue_image",
        "--dataset-id",
        "embryo",
        "--tissue-image-file",
        "crop.tif",
        "--image-alignment",
        "grid_extent",
        "--spot-inset",
        "0",
        "--scale-factors",
        "none",
        "--chunks",
        "1",
        "--chunks",
        "256",
        "--chunks",
        "256",
        "--raster-compressor",
        "zstd",
        "3",
        "--shapes-geometry-encoding",
        "geoarrow",
    ]
    response = runner.invoke(cli, args)
    assert response.exit_code == 0, response.exception
    array = zarr.open_array("cli.zarr", path="images/tissue_image/s0", mode="r")
    (compressor,) = array.compressors
    assert isinstance(compressor, ZstdCodec)
    assert compressor.level == 3
    parquet = next((tmp_path / "cli.zarr/shapes/spot_squares").glob("*.parquet"))
    metadata = pq.read_metadata(parquet).metadata
    assert metadata is not None
    assert json.loads(metadata[b"geo"])["columns"]["geometry"]["encoding"] == "polygon"
    (root / "crop.tif").unlink()
    failure = runner.invoke(cli, ["dbit", "-i", "dataset", "-o", "missing.zarr", "--elements", "tissue_image"])
    assert failure.exit_code != 0
    assert not (tmp_path / "missing.zarr").exists()
    root.rename(tmp_path / "removed")
    for path in ("cli.zarr", "python.zarr"):
        stored = sd.read_zarr(path)
        assert stored.attrs == data.attrs
        assert json_object(stored.attrs, "spatialdata_io", "elements", "spot_squares")["spot_inset"] == 0.0
        assert set(stored.images) == {"tissue_image"}
        assert set(stored.shapes) == {"spot_squares"}
        assert set(stored.tables) == {"table"}
        table = stored.tables["table"]
        assert get_table_keys(table) == ("spot_squares", "region", "spot_id")
        assert table.obs["spot_id"].tolist() == IDS
        assert table.obs["region"].tolist() == ["spot_squares"] * 2
        np.testing.assert_array_equal(table.obsm["spatial_grid"], [[0.5, 1.5], [1.5, 0.5]])
        squares = stored.shapes["spot_squares"]
        np.testing.assert_array_equal(squares.bounds, [[0, 1, 1, 2], [1, 0, 2, 1]])
        image = stored.images["tissue_image"]
        frame = "dbit_embryo_tiff_s0_l0_pixels"
        assert get_transformation(image, get_all=True) == {frame: Identity()}
        np.testing.assert_array_equal(image.data.compute(), pixels, strict=True)
        transform = get_transformation(squares, to_coordinate_system=frame)
        assert isinstance(transform, Scale)
        matrix = transform.to_affine_matrix(("x", "y"), ("x", "y"))
        np.testing.assert_array_equal(matrix @ [[0.5, 1.5], [1.5, 0.5], [1, 1]], [[2.5, 7.5], [6, 2], [1, 1]])


@pytest.mark.cli
def test_staged_external_image(tmp_path: Path, runner: CliRunner) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    external = tmp_path / "payload"
    pixels = np.arange(48, dtype=np.uint8).reshape(6, 8)
    tifffile.imwrite(external, pixels)
    (root / "image.tif").symlink_to(external)
    args = [
        "dbit",
        "-i",
        str(root),
        "--elements",
        "tissue_image",
        "--tissue-image-file",
        "image.tif",
        "--tiff-series",
        "0",
    ]
    strict = tmp_path / "strict.zarr"
    failed = runner.invoke(cli, [*args, "-o", str(strict)])
    assert isinstance(failed.exception, ReaderFormatError)
    assert not strict.exists()
    relaxed = tmp_path / "relaxed.zarr"
    response = runner.invoke(cli, [*args, "-o", str(relaxed), "--path-policy", "relaxed"])
    assert response.exit_code == 0, response.exception
    stored = sd.read_zarr(relaxed)
    assert stored.coordinate_systems == ["dbit_dataset_tiff_s0_l0_pixels"]
    np.testing.assert_array_equal(stored.images["tissue_image"].data.compute()[0], pixels)
    absolute = dbit(root, elements=["tissue_image"], tissue_image_file=root / "image.tif")
    assert absolute.coordinate_systems == stored.coordinate_systems
    for policy in ("strict", "relaxed"):
        with pytest.raises(ReaderFormatError):
            dbit(root, elements=["tissue_image"], tissue_image_file="../payload.tif", path_policy=policy)


def test_all_available_products(tmp_path: Path) -> None:
    root = tmp_path / "input"
    root.mkdir()
    write_layout(root)
    expected = dbit(root, elements=("spots",))
    check_all_products("dbit", root, tmp_path / "available.zarr", expected)
    with pytest.raises(ValueError, match="tissue_image"):
        dbit(root, elements="all", image_alignment="grid_extent")


def test_all_image_only_and_missing_positions(tmp_path: Path) -> None:
    write_layout(tmp_path)
    (tmp_path / "barcode_list.txt").unlink()
    with pytest.raises(FileNotFoundError) as caught:
        dbit(tmp_path, elements="all")
    assert caught.value.filename == str(tmp_path / "barcode_list.txt")
    (tmp_path / "sample.h5ad").unlink()
    with pytest.raises(ReaderFormatError, match="no available elements"):
        dbit(tmp_path, elements="all")
    (tmp_path / "tissue_lowres_image.png").write_bytes(imagecodecs.png_encode(np.zeros((8, 8), dtype=np.uint8)))
    result = dbit(tmp_path, elements="all")
    assert list(result.images) == ["tissue_image"]
    assert not result.tables
    assert not result.shapes
    with pytest.raises(ValueError, match="spots"):
        dbit(tmp_path, elements="all", spot_inset=0)
    with pytest.raises(FileNotFoundError):
        dbit(tmp_path, elements="all", barcode_positions_file="map.tsv")


def test_docstring_dbit(tmp_path: Path, run_docstring: RunDocstring) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    write_layout(root)
    run_docstring(dbit)


def test_truncated_tiff_has_reader_context(tmp_path: Path) -> None:
    path = tmp_path / "truncated.tif"
    path.write_bytes(b"II*\x00")
    with pytest.raises(struct.error) as error:
        dbit(tmp_path, dataset_id="run", elements=("tissue_image",), tissue_image_file=path)
    assert any("dbit" in note and str(path) in note for note in error.value.__notes__)
