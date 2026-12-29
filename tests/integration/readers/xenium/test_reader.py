"""Public Xenium workflows across release families, stripped bundles and linked input files."""

from __future__ import annotations

import gzip
import tarfile
from typing import TYPE_CHECKING, Literal

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import shapely
from dask.callbacks import Callback
from spatialdata import read_zarr, transform
from spatialdata.models import get_table_keys
from spatialdata.testing import assert_spatial_data_objects_are_identical
from spatialdata.transformations import Identity, Scale, Translation, get_transformation_between_coordinate_systems

from spatialdata_io import __version__
from spatialdata_io.readers._utils.errors import RasterFormatError, ReaderFormatError
from spatialdata_io.readers.xenium import xenium
from tests._assertions import json_object
from tests.integration._coordinates import before_and_after, check_grid, check_mapping
from tests.integration._elements import check_all_products
from tests.integration.readers.xenium import _fixtures as fx
from tests.integration.readers.xenium._assertions import (
    annotations_frame,
    expression,
    global_transform,
    mask_gain,
    single_scale,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from anndata import AnnData
    from numpy.typing import NDArray
    from pytest_mock import MockerFixture
    from spatialdata import SpatialData

    from tests.integration._docstrings import RunDocstring


PROFILES = [
    fx.XOA_1_0,
    fx.XOA_1_1,
    fx.XOA_1_2,
    fx.XOA_1_3,
    fx.XOA_1_9,
    fx.XOA_2_0,
    fx.XOA_3_0,
    fx.XOA_4_0,
    fx.FORMAT_6_1,
]
PROFILE_IDS = ["xoa-1.0", "xoa-1.1", "xoa-1.2", "xoa-1.3", "xoa-1.9", "xoa-2.0", "xoa-3.0", "xoa-4.0", "format-6.1"]

HALF = fx.PIXEL_SIZE / 2
STORE_COLUMNS = ("label_id", "nucleus_centroid_x", "nucleus_centroid_y", "z_level")


def _read_without_store(root: Path, *, nuclei: bool) -> SpatialData:
    """Read the products a bundle without cells.zarr.zip still supports."""
    return xenium(
        root,
        elements=("table", "cell_boundaries", "nucleus_boundaries", "transcripts")
        if nuclei
        else ("table", "cell_boundaries", "transcripts"),
        table_target="cell_boundaries",
    )


def _q20_counts(points: pd.DataFrame, table: AnnData) -> NDArray[np.int64]:
    """Count assigned q20 transcripts per table cell and table feature."""
    assigned = points[(points["qv"] >= 20) & points["cell_id"].isin(table.obs["cell_id"])]
    rows = pd.Index(table.obs["cell_id"]).get_indexer(pd.Index(assigned["cell_id"]))
    columns = table.var_names.get_indexer(pd.Index(assigned["feature_name"].astype("str")))
    counts = np.zeros(table.shape, dtype=np.int64)
    np.add.at(counts, (rows[columns >= 0], columns[columns >= 0]), 1)
    return counts


class TestXenium:
    """Verify linked expression, masks, boundaries and transcripts for each source family."""

    @pytest.mark.parametrize("profile", PROFILES, ids=PROFILE_IDS)
    def test_family_contract(self, tmp_path: Path, profile: fx.Profile) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, profile)
        tasks: list[object] = []

        with Callback(posttask=lambda *args: tasks.append(args)):
            result = xenium(bundle.root)

        assert tasks == []
        assert sorted(result.images) == ["morphology_focus"]
        assert sorted(result.labels) == ["cell_labels", "nucleus_labels"]
        assert sorted(result.shapes) == ["cell_boundaries", "nucleus_boundaries"]
        assert sorted(result.points) == ["transcripts"]
        assert sorted(result.tables) == ["table"]

        table = result.tables["table"]
        x = expression(table)
        assert x.dtype == np.float32
        assert x.has_canonical_format
        np.testing.assert_array_equal(x.toarray(), bundle.expected_expression())
        assert table.obs_names.tolist() == list(bundle.barcodes)
        assert table.var["feature_types"].tolist() == [
            kind for kind in bundle.feature_types if kind in fx.DEFAULT_TYPES
        ]
        assert get_table_keys(table) == ("cell_labels", "region", "label_id")
        np.testing.assert_array_equal(table.obs["label_id"].to_numpy(), np.asarray(bundle.cell_labels, np.uint32))
        assert table.obs["label_id"].dtype == np.uint32
        np.testing.assert_array_equal(table.obs["z_level"].to_numpy(), np.array([0.0, 1.25, 2.5, 3.75]), strict=True)
        np.testing.assert_array_equal(
            table.obsm["spatial"], annotations_frame(table.obs)[["x_centroid", "y_centroid"]].to_numpy()
        )

        cell_labels = single_scale(result.labels["cell_labels"])
        nucleus_labels = single_scale(result.labels["nucleus_labels"])
        np.testing.assert_array_equal(cell_labels.data.compute(), bundle.cell_mask)
        np.testing.assert_array_equal(nucleus_labels.data.compute(), bundle.nucleus_mask)
        image = single_scale(result.images["morphology_focus"])
        assert image.coords["c"].to_numpy().tolist() == list(profile.channels)
        np.testing.assert_array_equal(image.data.compute(), bundle.focus)
        for raster in (cell_labels, nucleus_labels):
            np.testing.assert_array_equal(mask_gain(raster), fx.MASK_GAIN_XY)
        assert global_transform(image) == Scale([fx.PIXEL_SIZE, fx.PIXEL_SIZE], axes=("y", "x"))

        cells = result.shapes["cell_boundaries"]
        nuclei = result.shapes["nucleus_boundaries"]
        assert cells.index.name == "cell_id"
        assert cells.index.tolist() == list(bundle.cell_ids)
        assert nuclei.index.name == "label_id"
        assert nuclei.index.tolist() == list(bundle.nucleus_labels)
        assert nuclei["cell_id"].tolist() == [bundle.cell_ids[owner] for owner, _ in bundle.nuclei]
        for shapes in (cells, nuclei):
            translation = global_transform(shapes)
            assert isinstance(translation, Translation)
            np.testing.assert_array_equal(translation.translation, [HALF, HALF])
        assert isinstance(global_transform(result.points["transcripts"]), Identity)

        provenance = {"reader": "xenium", "package_version": __version__}
        if profile.version is not None:
            provenance["format_version"] = ".".join(str(part) for part in profile.version if part is not None)
        metadata = json_object(result.attrs, "spatialdata_io")
        assert {k: v for k, v in metadata.items() if k not in ("dataset", "elements")} == provenance
        experiment = json_object(metadata, "dataset", "source", "experiment")
        assert experiment["pixel_size"] == fx.PIXEL_SIZE
        assert {"images", "xenium_explorer_files"}.isdisjoint(experiment)

    def test_mask_edges_survive_point_conversion_and_storage(self, tmp_path: Path) -> None:
        root = tmp_path / "input"
        fx.write_xenium_bundle(root, fx.XOA_3_0, fx.Options(mask_edges=True, images=False))
        result = xenium(root, elements=("cell_labels", "transcripts"), scale_factors=())
        labels_only = xenium(root, elements=("cell_labels",), scale_factors=())
        np.testing.assert_array_equal(mask_gain(single_scale(labels_only.labels["cell_labels"])), fx.MASK_GAIN_XY)

        destination = tmp_path / "edges.zarr"
        result.write(destination)
        assert "count_matrix" not in json_object(labels_only.attrs, "spatialdata_io", "dataset", "source")
        for data in (result, read_zarr(destination)):
            source = json_object(data.attrs, "spatialdata_io", "dataset", "source")
            assert source["cells"] == {"archive_version": "6.2"}
            assert source["count_matrix"] == {"format_version": 2}
            points = data.points["transcripts"]
            labels = single_scale(data.labels["cell_labels"])
            mapping = get_transformation_between_coordinate_systems(data, points, labels)
            pixels = transform(points, transformation=mapping, maintain_positioning=True).compute()
            xy = np.floor(pixels[["x", "y"]].to_numpy()).astype(np.int64)
            np.testing.assert_array_equal(xy, [[13, 12], [9, 7]])
            np.testing.assert_array_equal(pixels["z"], [0, 3])
            np.testing.assert_array_equal(labels.to_numpy()[xy[:, 1], xy[:, 0]], [3, 1])

    @pytest.mark.parametrize("kind", ["csv", "parquet"])
    def test_unknown_feature_categories_fail_before_event_reads(
        self, tmp_path: Path, kind: Literal["csv", "parquet"]
    ) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(transcripts=kind))
        path = tmp_path / "cell_feature_matrix.h5"
        with h5py.File(path, "r+") as handle:
            names = handle["matrix/features/name"][:].tolist()
            names[-1] = b"__UNKNOWN_CATEGORIES__"
            del handle["matrix/features/name"]
            handle["matrix/features/name"] = np.asarray(names)
        tasks: list[object] = []
        with (
            Callback(pretask=lambda *args: tasks.append(args)),
            pytest.raises(ReaderFormatError, match="__UNKNOWN_CATEGORIES__") as error,
        ):
            xenium(tmp_path, elements=("transcripts",))
        assert not tasks
        assert any(str(path) in note for note in error.value.__notes__)

    @pytest.mark.parametrize("kind", ["mtx", "mtx_archive"])
    def test_duplicate_barcode_reports_original_source(
        self, tmp_path: Path, mocker: MockerFixture, kind: fx.CountFormat
    ) -> None:
        mocker.patch.object(fx, "HEX_IDS", (fx.HEX_IDS[1], *fx.HEX_IDS[1:]))
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(counts=(kind,)))
        if kind == "mtx":
            expected = tmp_path / "cell_feature_matrix" / "barcodes.tsv.gz"
        else:
            expected = tmp_path / "cell_feature_matrix.tar.gz"
        with pytest.raises(ReaderFormatError, match="repeated barcodes") as error:
            xenium(tmp_path, elements=("transcripts",))
        assert any(str(expected) in note for note in error.value.__notes__)

    @pytest.mark.parametrize(
        ("kind", "relative"),
        [
            ("h5", "cell_feature_matrix.h5"),
            ("mtx", "cell_feature_matrix/features.tsv.gz"),
            ("mtx_archive", "cell_feature_matrix.tar.gz"),
        ],
    )
    def test_malformed_transcript_axes_identify_source(
        self, tmp_path: Path, kind: fx.CountFormat, relative: str
    ) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(counts=(kind,)))
        path = tmp_path / relative
        path.write_bytes(b"corrupt")
        with pytest.raises(OSError if kind == "h5" else ReaderFormatError) as caught:
            xenium(tmp_path, elements=("transcripts",))
        assert sum(str(path) in note for note in caught.value.__notes__) == 1

    @pytest.mark.parametrize("element", ["table", "transcripts"])
    def test_corrupt_mex_member_names_deposited_source(
        self, tmp_path: Path, element: Literal["table", "transcripts"]
    ) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(counts=("mtx",)))
        path = tmp_path / "cell_feature_matrix.tar.gz"
        directory = (tmp_path / "cell_feature_matrix").rename(tmp_path / "deposit")
        (directory / "features.tsv.gz").write_bytes(b"bad")
        with tarfile.open(path, "w:gz") as archive:
            archive.add(directory, arcname="deposit")
        with pytest.raises(ReaderFormatError, match="gzip") as error:
            xenium(tmp_path, elements=(element,), table_target=None)
        notes = "\n".join(error.value.__notes__)
        assert str(path) in notes
        assert "deposit/features.tsv.gz" in notes
        assert "xenium-mtx-" not in notes

    def test_legacy_gzip_transcripts(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        fx.write_xenium_bundle(tmp_path, fx.XOA_1_0, fx.Options(transcripts="csv"))
        path = tmp_path / "transcripts.csv"
        compressed = path.with_suffix(".csv.gz")
        data = b"\xef\xbb\xbf" + path.read_bytes().replace(b"\n", b"\r\n", 1)
        split = data.index(b"\n") + 5
        compressed.write_bytes(gzip.compress(data[:split]) + gzip.compress(data[split:]))
        expected = xenium(tmp_path, elements=("transcripts",)).points["transcripts"].compute()
        path.unlink()
        tasks: list[object] = []
        with Callback(pretask=lambda *args: tasks.append(args)):
            result = xenium(tmp_path, elements=("transcripts",))
        assert not tasks
        pd.testing.assert_frame_equal(result.points["transcripts"].compute(), expected)
        result.write(tmp_path / "points.zarr")
        assert len(read_zarr(tmp_path / "points.zarr").points["transcripts"].compute()) == len(expected)
        with monkeypatch.context() as limits:
            limits.setattr("spatialdata_io.readers.xenium._transcripts._GZIP_BYTES", len(data))
            pd.testing.assert_frame_equal(result.points["transcripts"].compute(), expected)
            limits.setattr("spatialdata_io.readers.xenium._transcripts._GZIP_BYTES", len(data) - 1)
            with pytest.raises(ReaderFormatError, match="decompress"):
                result.points["transcripts"].compute()
        compressed.write_bytes(gzip.compress(data.replace(b"qv", b"other", 1)))
        with pytest.raises(ReaderFormatError, match="changed transcript header"):
            result.points["transcripts"].compute()
        compressed.write_bytes(gzip.compress(data + b" " * 65536)[:-2])
        with pytest.raises(ReaderFormatError, match="gzip"):
            xenium(tmp_path, elements=("transcripts",)).points["transcripts"].compute()
        compressed.write_bytes(gzip.compress(b"x" * 100000))
        with pytest.raises(ReaderFormatError, match="CSV header exceeding 65536 bytes"):
            xenium(tmp_path, elements=("transcripts",))
        with pytest.raises(ReaderFormatError, match="CSV header exceeding 65536 bytes"):
            result.points["transcripts"].compute()

    @pytest.mark.parametrize("profile", [fx.XOA_1_0, fx.XOA_1_9, fx.XOA_3_0], ids=["integer", "hex", "polygon-sets"])
    def test_csv_and_native_levels_round_trip(self, tmp_path: Path, profile: fx.Profile) -> None:
        fx.write_xenium_bundle(tmp_path, profile, fx.Options(tables="csv"))
        path = tmp_path / "cells.csv"
        header, *rows = path.read_text().splitlines()
        levels = ["0.0", "1.25", "", "3.75"]
        path.write_text(
            header
            + ",z_level,Z_LEVEL\n"
            + "".join(f"{row},{level},keep\n" for row, level in zip(rows, levels, strict=True))
        )
        with pytest.warns(UserWarning, match="Z_LEVEL_1"):
            table_only = xenium(tmp_path, elements=("table",), table_target=None)
        target = tmp_path / "table.zarr"
        table_only.write(target)
        obs = read_zarr(target).tables["table"].obs
        np.testing.assert_array_equal(obs["z_level"].to_numpy(), np.array([0.0, 1.25, 2.5, 3.75]), strict=True)
        assert obs["Z_LEVEL_1"].tolist() == ["keep"] * 4

    def test_registered_vertices_fall_on_their_mask_pixels(self, tmp_path: Path) -> None:
        # The half-pixel translation moves boundary coordinates onto pixel centres.
        result = xenium(fx.write_xenium_bundle(tmp_path, fx.XOA_3_0).root)
        for data in before_and_after(result, tmp_path / "vertices.zarr"):
            raster = single_scale(data.labels["cell_labels"])
            mask = raster.data.compute()
            labels = annotations_frame(data.tables["table"].obs)["label_id"]
            shapes = data.shapes["cell_boundaries"]
            for label, geometry in zip(labels, shapes.geometry, strict=True):
                vertices = shapely.get_coordinates(geometry)
                registered = vertices + HALF
                check_mapping(global_transform(shapes), vertices, registered)
                pixels = np.floor(registered * fx.MASK_GAIN_XY).astype(np.int64)
                assert (mask[pixels[:, 1], pixels[:, 0]] == label).all()

    @pytest.mark.parametrize("profile", [fx.XOA_1_0, fx.XOA_1_3, fx.XOA_4_0], ids=["integer", "binary", "protein"])
    def test_transcript_assignments_match_masks_and_gene_counts(self, tmp_path: Path, profile: fx.Profile) -> None:
        result = xenium(fx.write_xenium_bundle(tmp_path, profile).root, feature_types=("Gene Expression",))
        table = result.tables["table"]
        points = result.points["transcripts"].compute()
        raster = single_scale(result.labels["cell_labels"])
        mask = raster.data.compute()
        labels = annotations_frame(table.obs).set_index("cell_id")["label_id"]

        assigned = points[points["cell_id"].isin(labels.index)]
        pixels = np.floor(assigned[["x", "y"]].to_numpy(dtype=np.float64) * mask_gain(raster)).astype(np.int64)
        assert len(assigned) == 24
        np.testing.assert_array_equal(mask[pixels[:, 1], pixels[:, 0]], labels[assigned["cell_id"]].to_numpy())

        np.testing.assert_array_equal(_q20_counts(points, table), expression(table).toarray())

    @pytest.mark.parametrize("profile", [fx.XOA_1_0, fx.XOA_3_0])
    def test_transcript_vocabulary_without_an_expression_matrix(self, tmp_path: Path, profile: fx.Profile) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, profile)
        expected = xenium(bundle.root).points["transcripts"].compute()
        with h5py.File(bundle.root / "cell_feature_matrix.h5", "r+") as handle:
            del handle["matrix/data"]
        for artifact in ("cells.parquet", "cells.zarr.zip", "cell_boundaries.parquet", "nucleus_boundaries.parquet"):
            (bundle.root / artifact).unlink()

        result = xenium(bundle.root, elements=("transcripts",))

        assert set(result.points) == {"transcripts"}
        assert not result.tables
        assert not result.labels
        assert not result.shapes
        assert not result.images
        pd.testing.assert_frame_equal(result.points["transcripts"].compute(), expected, check_exact=True)

    @pytest.mark.parametrize("profile", [fx.XOA_1_0, fx.XOA_1_9, fx.XOA_3_0], ids=["integer", "hex", "polygon-sets"])
    def test_stripped_deposit_equals_the_full_bundle(self, tmp_path: Path, profile: fx.Profile) -> None:
        stripped = fx.write_xenium_bundle(
            tmp_path / "stripped",
            profile,
            fx.Options(tables="csv_gz", counts=("mtx_archive",), transcripts="csv", cells_store=False, images=False),
        )
        csv_path = stripped.root / "transcripts.csv"
        csv_path.with_suffix(".csv.gz").write_bytes(gzip.compress(csv_path.read_bytes(), mtime=0))
        full = fx.write_xenium_bundle(tmp_path / "full", profile)
        # Hexadecimal nuclei carry their labels only in cells.zarr.zip.
        nuclei = profile.family != "hex_ids"

        with pytest.raises(FileNotFoundError) as caught:
            xenium(stripped.root)
        assert caught.value.filename == str(stripped.root / "cells.zarr.zip")
        result = _read_without_store(stripped.root, nuclei=nuclei)
        reference = _read_without_store(full.root, nuclei=nuclei)
        identifier_type = pd.ArrowDtype(pa.uint64() if profile.family == "integer_ids" else pa.string())
        assert result.shapes["cell_boundaries"].index.dtype == identifier_type
        if nuclei:
            assert result.shapes["nucleus_boundaries"]["cell_id"].dtype == identifier_type

        np.testing.assert_array_equal(
            expression(result.tables["table"]).toarray(), expression(reference.tables["table"]).toarray()
        )
        obs, reference_obs = (
            annotations_frame(result.tables["table"].obs),
            annotations_frame(reference.tables["table"].obs),
        )
        assert set(reference_obs.columns) - set(obs.columns) == set(STORE_COLUMNS)
        pd.testing.assert_frame_equal(obs, reference_obs[obs.columns])
        for name in result.shapes:
            assert result.shapes[name].geometry.geom_equals_exact(reference.shapes[name].geometry, tolerance=0).all()
        pd.testing.assert_frame_equal(
            result.points["transcripts"].compute().reset_index(drop=True),
            reference.points["transcripts"].compute(),
        )

    def test_hex_nuclei_without_the_store_raise(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_1_9, fx.Options(cells_store=False))

        with pytest.raises(ReaderFormatError, match=r"seg_mask_value labels from cells\.zarr\.zip"):
            xenium(
                bundle.root,
                elements=("table", "cell_boundaries", "nucleus_boundaries", "transcripts", "morphology_focus"),
                table_target=None,
            )

    @pytest.mark.parametrize(
        ("profile", "ranger"), [(fx.XOA_3_0, "relabel"), (fx.XOA_1_9, "rename"), (fx.XOA_3_0, "resegment")]
    )
    def test_ranger_outputs_keep_the_bundle_format_version(
        self, tmp_path: Path, profile: fx.Profile, ranger: Literal["relabel", "rename", "resegment"]
    ) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, profile, fx.Options(ranger=ranger))

        result = xenium(bundle.root)

        assert profile.version is not None
        assert json_object(result.attrs, "spatialdata_io")["format_version"] == ".".join(map(str, profile.version))
        ranger_attrs = json_object(result.attrs, "spatialdata_io", "dataset", "source", "experiment", "xenium_ranger")
        assert "command_line" not in ranger_attrs
        assert ranger_attrs["version"] == "xenium-3.1.0.5"

    def test_errors_name_the_detected_format_version(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_4_0)
        cells = pq.read_table(bundle.root / "cells.parquet")
        pq.write_table(cells.drop_columns(["cell_area"]), bundle.root / "cells.parquet")

        with pytest.raises(ReaderFormatError, match=r"missing columns \['cell_area'\]") as caught:
            xenium(bundle.root)

        assert any("cells table" in note for note in caught.value.__notes__)
        assert any("6.0.0" in note for note in caught.value.__notes__)


class TestXeniumPathPolicy:
    """Every discovered artifact follows the dataset root's symlink policy.

    Earlier releases accepted these out-of-root symlinks without a policy.
    """

    def test_out_of_root_symlinks_require_the_relaxed_policy(
        self, tmp_path: Path, link_outside_root: Callable[[Path], Path]
    ) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_4_0)
        expected = xenium(bundle.root)
        for name in (
            "experiment.xenium",
            "cells.parquet",
            "transcripts.parquet",
            "cells.zarr.zip",
            "cell_feature_matrix.h5",
            "gene_panel.json",
        ):
            link_outside_root(bundle.root / name)

        with pytest.raises(ReaderFormatError, match="path_policy='relaxed'"):
            xenium(bundle.root)

        assert_spatial_data_objects_are_identical(xenium(bundle.root, path_policy="relaxed"), expected)

    def test_relaxed_policy_reads_an_annexed_single_file_focus_image(
        self, tmp_path: Path, link_outside_root: Callable[[Path], Path]
    ) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_1_2)
        expected = xenium(bundle.root)
        link_outside_root(bundle.root / "morphology_focus.ome.tif")

        with pytest.raises(ReaderFormatError, match="path_policy='relaxed'"):
            xenium(bundle.root)

        assert_spatial_data_objects_are_identical(xenium(bundle.root, path_policy="relaxed"), expected)

    def test_relaxed_policy_reads_a_linked_focus_directory(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path / "dataset", fx.XOA_4_0)
        expected = xenium(bundle.root)
        focus = bundle.root / "morphology_focus"
        target = focus.rename(tmp_path / "outside_focus")
        focus.symlink_to(target, target_is_directory=True)

        with pytest.raises(ReaderFormatError, match="path_policy='relaxed'"):
            xenium(bundle.root)
        assert_spatial_data_objects_are_identical(xenium(bundle.root, path_policy="relaxed"), expected)

    def test_relaxed_policy_rejects_a_scattered_multi_file_focus_set(
        self, tmp_path: Path, link_outside_root: Callable[[Path], Path]
    ) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_4_0)
        link_outside_root(bundle.root / "morphology_focus" / "ch0000_dapi.ome.tif")

        # tifffile opens the other OME files beside the target, where they do not exist.
        with pytest.raises(RasterFormatError, match="non-file TIFF source"):
            xenium(bundle.root, path_policy="relaxed")


def test_all_requires_a_product_beyond_metadata(tmp_path: Path) -> None:
    (tmp_path / "experiment.xenium").write_text('{"analysis_sw_version":"Xenium-1.0.1","pixel_size":0.2125}')
    with pytest.raises(ReaderFormatError, match="no available elements"):
        xenium(tmp_path, elements="all")


def test_all_available_products(tmp_path: Path) -> None:
    root = tmp_path / "input"
    root.mkdir()
    fx.write_xenium_bundle(root, fx.XOA_1_9)
    expected = xenium(
        root,
        elements=(
            "table",
            "transcripts",
            "cell_labels",
            "nucleus_labels",
            "cell_circles",
            "cell_boundaries",
            "nucleus_boundaries",
            "morphology_focus",
            "morphology_mip",
        ),
    )
    stored = check_all_products("xenium", root, tmp_path / "available.zarr", expected, format_version="3.0.0")
    # The mask archive rounds X and Y gains independently of the morphology pitch.
    sx, sy = fx.MASK_GAIN_XY
    for result in (expected, stored):
        for image in result.images.values():
            check_grid(image, "global", first=(HALF, HALF), spacing=(fx.PIXEL_SIZE, fx.PIXEL_SIZE))
        for labels in result.labels.values():
            check_grid(labels, "global", first=(0.5 / sx, 0.5 / sy), spacing=(1 / sx, 1 / sy))


def test_all_shared_count_axes_and_stripped_export(tmp_path: Path) -> None:
    fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(cells_store=False))
    with pytest.raises(ReaderFormatError, match="cell_labels"):
        xenium(tmp_path, elements="all")
    (tmp_path / "cells.parquet").unlink()
    with Callback(posttask=lambda *_args: pytest.fail("unexpected eager task")):
        result = xenium(tmp_path, elements="all")
    assert set(result.points) == {"transcripts"}
    assert not result.tables
    assert not result.labels
    assert "cell_circles" not in result.shapes
    assert set(result.images) == {"morphology_focus"}
    (tmp_path / "cell_feature_matrix.h5").unlink()
    with pytest.raises(FileNotFoundError) as caught:
        xenium(tmp_path, elements="all")
    assert caught.value.filename == str(tmp_path / "cell_feature_matrix.h5")


def test_all_requires_declared_images_and_respects_event_source(tmp_path: Path) -> None:
    fx.write_xenium_bundle(tmp_path, fx.XOA_1_9, fx.Options(transcripts=None))
    fx.write_explorer(tmp_path)
    with pytest.raises(ReaderFormatError, match="only Explorer"):
        xenium(tmp_path, elements="all")
    (tmp_path / "transcripts.zarr.zip").unlink()
    assert not xenium(tmp_path, elements="all").points
    (tmp_path / "morphology_mip.ome.tif").unlink()
    with pytest.raises(FileNotFoundError) as caught:
        xenium(tmp_path, elements="all")
    assert caught.value.filename == str(tmp_path / "morphology_mip.ome.tif")
    assert xenium(tmp_path, elements=("cell_circles",)).shapes


def test_all_circles_without_counts(tmp_path: Path) -> None:
    fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(counts=(), transcripts=None))
    result = xenium(tmp_path, elements="all")
    assert "cell_circles" in result.shapes
    assert not result.tables
    with pytest.raises(ValueError, match="require the table"):
        xenium(tmp_path, elements="all", analysis=True)


def test_docstring_xenium(tmp_path: Path, run_docstring: RunDocstring) -> None:
    fx.write_xenium_bundle(tmp_path / "outs", fx.XOA_4_0, fx.Options(images=False, transcripts=None))
    run_docstring(xenium)
