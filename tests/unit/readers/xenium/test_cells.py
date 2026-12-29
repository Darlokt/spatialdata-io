"""Read cells.zarr.zip identities, label mappings and summaries, closing the store always."""

from __future__ import annotations

import zipfile
from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest
import zarr
from zarr.storage import LocalStore

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.xenium import _cells
from spatialdata_io.readers.xenium._cells import read_cells_store
from tests.integration.readers.xenium import _fixtures as fx

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from pytest_mock import MockerFixture

type Mutation = Callable[[zarr.Group], object]

CONTEXT = SourceIdentity("xenium", "cells.zarr.zip")


def _assign(key: str, index: int | tuple[int, int], value: float | list[int]) -> Mutation:
    """Return a mutation that assigns ``value`` at ``index`` of the stored array ``key``."""

    def mutate(group: zarr.Group) -> None:
        array = group[key]
        assert isinstance(array, zarr.Array)
        array[index] = value

    return mutate


def _rename_summary_columns(group: zarr.Group) -> None:
    """Keep one name per summary column, none of them a documented name."""
    columns = group["cell_summary"].attrs["column_names"]
    assert isinstance(columns, list)
    group["cell_summary"].attrs["column_names"] = [f"c{index}" for index in range(len(columns))]


def _replace(group: zarr.Group, key: str, values: np.ndarray) -> None:
    """Replace a stored array, keeping its attributes."""
    attrs = dict(group[key].attrs)
    group.create_array(key, data=values, overwrite=True).attrs.update(attrs)


# Each mutation breaks one store invariant of an otherwise valid bundle.
STORE_DEFECTS: dict[str, tuple[fx.Profile, Mutation, str]] = {
    "malformed-set-name": (
        fx.XOA_3_0,
        lambda g: g.attrs.update({"polygon_set_names": [["bad"], "cell"]}),
        "polygon_set_names",
    ),
    "invalid-set-key": (fx.XOA_3_0, lambda g: g.create_group("polygon_sets/x"), "one stored polygon set"),
    "invalid-method": (
        fx.XOA_3_0,
        lambda g: g.attrs.update({"segmentation_methods": [None, 1, 2, 3, 4]}),
        "segmentation_methods",
    ),
    "truncated-methods": (
        fx.XOA_3_0,
        lambda g: _replace(g, "polygon_sets/1/method", np.arange(3)),
        "3 polygon_sets/1/method entries",
    ),
    "transform-size": (fx.XOA_3_0, lambda g: _replace(g, "masks/homogeneous_transform", np.eye(5)), "4x4"),
    "family-structure": (
        fx.XOA_1_9,
        lambda g: g.create_group("polygon_sets"),
        "seg_mask_value/polygon_sets",
    ),
    "set-count": (
        fx.XOA_2_0,
        lambda g: g.attrs.update({"polygon_set_names": ["cell"]}),
        "one stored polygon set per name",
    ),
    "set-names": (
        fx.XOA_2_0,
        lambda g: g.attrs.update({"polygon_set_names": ["nucleus", "nucleus"]}),
        "including 'cell'",
    ),
    "methods": (fx.XOA_2_0, lambda g: g.attrs.update({"segmentation_methods": ["only"]}), "segmentation_methods"),
    "labels": (fx.XOA_1_9, _assign("seg_mask_value", 1, 1), "unique positive uint32 seg_mask_value"),
    "integer-ids": (fx.XOA_1_0, _assign("cell_id", 0, 0), "unique positive uint32 integer cell IDs"),
    "hex-ids": (fx.XOA_1_9, _assign("cell_id", 1, [1, 1]), "repeated decoded cell IDs"),
    "cell-index": (fx.XOA_2_0, _assign("polygon_sets/1/cell_index", 0, 1), "one cell polygon per cell"),
    "summary-columns": (
        fx.XOA_2_0,
        lambda g: g["cell_summary"].attrs.update({"column_names": ["a"]}),
        "one named column per value",
    ),
    "centroids": (fx.XOA_2_0, _assign("cell_summary", (0, 3), np.inf), "finite nucleus centroids"),
    "absent-array": (fx.XOA_2_0, lambda g: g.__delitem__("cell_summary"), "a 'cell_summary' array"),
    "id-dtype": (fx.XOA_1_0, lambda g: _replace(g, "cell_id", np.arange(1.0, 5.0)), "a 1-D 'cell_id' array"),
    "pair-width": (
        fx.XOA_1_9,
        lambda g: _replace(g, "cell_id", np.ones((4, 3), dtype=np.uint32)),
        r"\(N, 2\) uint32 prefix/suffix pairs",
    ),
    "label-count": (
        fx.XOA_1_9,
        lambda g: _replace(g, "seg_mask_value", np.arange(1, 4, dtype=np.uint32)),
        "4 seg_mask_value entries.*3 seg_mask_value entries",
    ),
    "summary-column": (
        fx.XOA_2_0,
        _rename_summary_columns,
        "missing columns",
    ),
}


def _rewrite(path: Path, mutate: Mutation) -> None:
    """Unpack the stored zip, mutate its zarr v2 tree and pack it again."""
    tree = path.with_suffix(".tree")
    with zipfile.ZipFile(path) as archive:
        archive.extractall(tree)
    mutate(zarr.open_group(store=LocalStore(tree), mode="r+", zarr_format=2))
    fx.zip_tree(tree, path)


def _read(bundle: fx.XeniumFixture, pixel_size: float = fx.PIXEL_SIZE) -> _cells.CellStore:
    store = read_cells_store(
        ArtifactFile(bundle.root / "cells.zarr.zip"), bundle.profile.family, pixel_size=pixel_size, context=CONTEXT
    ).cells
    assert store is not None
    return store


class TestReadCellsStore:
    """The cells store yields IDs, mask labels, nuclei and masks consistent per family."""

    def test_unfamiliar_archive_still_requires_matching_identity_layout(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)
        path = bundle.root / "cells.zarr.zip"
        _rewrite(path, lambda g: g.attrs.update({"major_version": 7}))
        with pytest.warns(UserWarning, match="cells.zarr.zip.*7.2"):
            assert _read(bundle).cell_ids.tolist() == list(bundle.cell_ids)
        _rewrite(path, lambda g: g.create_group("seg_mask_value"))
        with (
            pytest.warns(UserWarning, match="cells.zarr.zip.*7.2"),
            pytest.raises(ReaderFormatError, match="seg_mask_value"),
        ):
            _read(bundle)

    def test_integer_family(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_1_0)

        store = _read(bundle)

        assert store.cell_ids.tolist() == [1, 2, 3, 4]
        assert store.cell_ids.dtype == np.uint32
        np.testing.assert_array_equal(store.cell_labels, [1, 2, 3, 4])
        assert store.cell_labels.dtype == np.uint32
        assert store.nucleus_cells is None
        assert store.cell_methods is None
        assert store.nucleus_counts is None

    def test_integer_native_ids_preserve_uint32_maximum(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_1_0)
        _rewrite(bundle.root / "cells.zarr.zip", _assign("cell_id", 3, 2**32 - 1))
        store = _read(bundle)
        assert store.cell_ids.tolist() == [1, 2, 3, 2**32 - 1]
        assert store.cell_ids.dtype == np.uint32
        assert store.cell_labels.tolist() == [1, 2, 3, 2**32 - 1]

    def test_hex_family_decodes_and_maps_seg_mask_value(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_1_9)

        store = _read(bundle)

        assert store.cell_ids.tolist() == list(fx.HEX_IDS)
        np.testing.assert_array_equal(store.cell_labels, [1, 2, 3, 4])
        assert store.nucleus_cells is None

    def test_polygon_sets_map_multiple_and_missing_nuclei(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0)

        store = _read(bundle)

        np.testing.assert_array_equal(store.cell_labels, [1, 2, 3, 4])
        assert store.nucleus_cells is not None
        np.testing.assert_array_equal(store.nucleus_cells, [0, 1, 2, 2])
        assert store.nucleus_cells.dtype == np.int64
        np.testing.assert_array_equal(store.nucleus_counts, [1, 1, 2, 0])
        assert store.cell_methods is not None
        assert store.cell_methods.tolist() == [fx.SEGMENTATION_METHODS[m] for m in fx.CELL_METHODS]
        # Cell 3 has no nucleus: its nucleus centroid is NaN.
        assert store.nucleus_centroids is not None
        assert np.isnan(store.nucleus_centroids[3]).all()
        # Corner-frame centre of mass of both nuclei of cell 2, from their pixels.
        rows, columns = np.nonzero(np.isin(bundle.nucleus_mask, [3, 4]))
        expected = [(columns.mean() + 0.5) * fx.PIXEL_SIZE, (rows.mean() + 0.5) * fx.PIXEL_SIZE]
        np.testing.assert_allclose(store.nucleus_centroids[2], expected, rtol=1e-15)

    @pytest.mark.parametrize("key", ["polygon_sets/1/cell_index", "polygon_sets/1/method", "polygon_sets/0/cell_index"])
    @pytest.mark.parametrize("value", [-1, 2**64 - 1], ids=["negative", "uint64-maximum"])
    def test_rejects_indexes_before_narrowing(self, tmp_path: Path, key: str, value: int) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0)

        def mutate(group: zarr.Group) -> None:
            source = group[key]
            assert isinstance(source, zarr.Array)
            values = np.asarray(source[...], dtype=np.int64 if value < 0 else np.uint64)
            values[0] = value
            del group[key]
            group.create_array(key, data=values)

        _rewrite(bundle.root / "cells.zarr.zip", mutate)
        with pytest.raises(ReaderFormatError):
            _read(bundle)

    @pytest.mark.parametrize(
        ("key", "bound"),
        [
            ("polygon_sets/1/cell_index", len(fx.CELL_METHODS)),
            ("polygon_sets/1/method", len(fx.SEGMENTATION_METHODS)),
            ("polygon_sets/0/cell_index", len(fx.CELL_METHODS)),
        ],
    )
    def test_rejects_index_at_exclusive_bound(self, tmp_path: Path, key: str, bound: int) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0)
        _rewrite(bundle.root / "cells.zarr.zip", _assign(key, 0, bound))

        with pytest.raises(ReaderFormatError):
            _read(bundle)

    def test_reordered_cell_polygon_mapping(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0)

        def mutate(group: zarr.Group) -> None:
            indexes = group["polygon_sets/1/cell_index"]
            methods = group["polygon_sets/1/method"]
            assert isinstance(indexes, zarr.Array)
            assert isinstance(methods, zarr.Array)
            indexes[:] = [2, 0, 3, 1]
            methods[:] = [4, 3, 2, 1]

        _rewrite(bundle.root / "cells.zarr.zip", mutate)

        store = _read(bundle)

        np.testing.assert_array_equal(store.cell_labels, [2, 4, 1, 3])
        assert store.cell_methods is not None
        assert store.cell_methods.tolist() == [fx.SEGMENTATION_METHODS[index] for index in (3, 1, 4, 2)]

    @pytest.mark.parametrize("size", [0, 1])
    def test_empty_and_single_cell_polygon_populations(self, tmp_path: Path, size: int) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0)

        def mutate(group: zarr.Group) -> None:
            for key in (
                "cell_id",
                "cell_summary",
                "polygon_sets/1/cell_index",
                "polygon_sets/1/method",
                "polygon_sets/0/cell_index",
            ):
                source = group[key]
                assert isinstance(source, zarr.Array)
                values = np.asarray(source[:size])
                attributes = dict(source.attrs)
                del group[key]
                target = group.create_array(key, data=values)
                target.attrs.update(attributes)

        _rewrite(bundle.root / "cells.zarr.zip", mutate)

        store = _read(bundle)

        np.testing.assert_array_equal(store.cell_labels, np.arange(1, size + 1, dtype=np.uint32))
        assert store.cell_methods is not None
        assert store.cell_methods.tolist() == list(fx.SEGMENTATION_METHODS[:size])
        assert store.nucleus_cells is not None
        np.testing.assert_array_equal(store.nucleus_cells, np.zeros(size, dtype=np.int64))
        assert store.nucleus_centroids is not None
        assert store.nucleus_centroids.shape == (size, 2)

    @pytest.mark.parametrize("value", [-1.0, 1.5, np.nan, np.inf, float(2**64)])
    def test_rejects_invalid_nucleus_counts(self, tmp_path: Path, value: float) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0)
        _rewrite(bundle.root / "cells.zarr.zip", _assign("cell_summary", (0, 7), value))

        with pytest.raises(ReaderFormatError, match="nucleus_count"):
            _read(bundle)

    def test_nucleus_count_last_representable_float64_below_uint64_bound(self, tmp_path: Path) -> None:
        # Without a nucleus set, only the summary's numerical domain applies.
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(import_kind="transcripts"))
        value = float(np.nextafter(float(2**64), 0))
        _rewrite(bundle.root / "cells.zarr.zip", _assign("cell_summary", (0, 7), value))
        counts = _read(bundle).nucleus_counts
        assert counts is not None
        assert counts.dtype == np.uint64
        assert int(counts[0]) == int(value)

    def test_reordered_z_level_without_nucleus_count(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_1_0)

        def reorder(group: zarr.Group) -> None:
            summary = group["cell_summary"]
            assert isinstance(summary, zarr.Array)
            names = summary.attrs["column_names"]
            assert isinstance(names, list)
            summary.attrs["column_names"] = [names[-1], *names[1:-1], names[0]]
            values = np.asarray(summary[:])
            summary[:] = values[:, [6, 1, 2, 3, 4, 5, 0]]

        _rewrite(bundle.root / "cells.zarr.zip", reorder)
        store = _read(bundle)
        assert store.nucleus_counts is None
        np.testing.assert_array_equal(store.z_level, [0.0, 1.25, 2.5, 3.75])

    def test_optional_z_level_by_name(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_1_0)
        path = tmp_path / "cells.zarr.zip"
        _rewrite(path, _assign("cell_summary", (0, 6), np.inf))
        with pytest.raises(ReaderFormatError, match="z_level"):
            _read(bundle)

        def omit(group: zarr.Group) -> None:
            summary = group["cell_summary"]
            assert isinstance(summary, zarr.Array)
            names = summary.attrs["column_names"]
            assert isinstance(names, list)
            summary.attrs["column_names"] = [name if name != "z_level" else "extra" for name in names]

        _rewrite(path, omit)
        assert _read(bundle).z_level is None

    def test_summary_disagrees_with_native_nucleus_set(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0)
        _rewrite(bundle.root / "cells.zarr.zip", _assign("cell_summary", (0, 7), 2))
        with pytest.raises(ReaderFormatError, match="nucleus_count differing"):
            _read(bundle)

    @pytest.mark.parametrize("defect", ["duplicate-count", "uint64"])
    def test_rejects_summary_schema_before_reading_values(
        self, tmp_path: Path, mocker: MockerFixture, defect: str
    ) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0)

        def mutate(group: zarr.Group) -> None:
            summary = group["cell_summary"]
            assert isinstance(summary, zarr.Array)
            if defect == "duplicate-count":
                names = summary.attrs["column_names"]
                assert isinstance(names, list)
                names = list(names)
                names[0] = "nucleus_count"
                summary.attrs["column_names"] = names
            else:
                values = np.ones(summary.shape, dtype=np.uint64)
                values[0, 7] = 2**53 + 1
                _replace(group, "cell_summary", values)

        _rewrite(bundle.root / "cells.zarr.zip", mutate)
        reads = mocker.spy(zarr.Array, "__getitem__")
        close = mocker.spy(_cells.ZipStore, "close")
        with pytest.raises(ReaderFormatError, match=r"unique nonempty|float64 cell_summary"):
            _read(bundle)
        assert all(call.args[0].path != "cell_summary" for call in reads.call_args_list)
        assert close.call_count >= 1

    def test_transcript_assignment_import_has_no_nuclei_or_labels(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(import_kind="transcripts"))

        store = _read(bundle)

        assert store.nucleus_cells is None

    def test_cells_only_import_keeps_an_empty_nucleus_set(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(import_kind="cells_only"))

        store = _read(bundle)

        assert store.nucleus_cells is not None
        assert store.nucleus_cells.size == 0
        assert store.nucleus_cells.dtype == np.int64

    def test_polygon_set_order_follows_names(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)

        def swap(group: zarr.Group) -> None:
            group.attrs["polygon_set_names"] = ["cell", "nucleus"]
            tree = bundle.root / "cells.zarr.tree" / "polygon_sets"
            (tree / "0").rename(tree / "tmp")
            (tree / "1").rename(tree / "0")
            (tree / "tmp").rename(tree / "1")

        _rewrite(bundle.root / "cells.zarr.zip", swap)
        store = _read(bundle)

        assert store.nucleus_cells is not None
        np.testing.assert_array_equal(store.nucleus_cells, [0, 1, 2, 2])

    def test_mask_transform_cross_checks_pixel_size(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)

        with pytest.raises(ReaderFormatError, match="diag\\(1/pixel_size"):
            _read(bundle, pixel_size=0.2)

    def test_inverse_mask_spacing_must_be_representable(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)
        pixel_size = float(np.finfo(np.float64).max)
        gain = 1 / pixel_size
        matrix = np.diag([gain, gain, 1.0, 1.0])
        _rewrite(bundle.root / "cells.zarr.zip", lambda group: _replace(group, "masks/homogeneous_transform", matrix))
        with pytest.raises(ReaderFormatError, match="finite inverse mask scales"):
            _read(bundle, pixel_size=pixel_size)

    def test_corrupt_zip_reports_the_store(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "cells.zarr.zip")
        path.write_bytes(b"broken")
        with pytest.raises(ReaderFormatError, match=r"readable cells\.zarr\.zip") as error:
            read_cells_store(path, "hex_ids", pixel_size=fx.PIXEL_SIZE, context=CONTEXT)
        assert any(str(path) in note for note in error.value.__notes__)
        assert isinstance(error.value.__cause__, zipfile.BadZipFile)

    def test_polygon_projection_skips_table_payloads(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0)
        path = ArtifactFile(bundle.root / "cells.zarr.zip")

        def remove_annotations(group: zarr.Group) -> None:
            del group["cell_summary"]
            del group["polygon_sets/1/method"]

        _rewrite(path, remove_annotations)
        native = read_cells_store(path, "polygon_sets", pixel_size=fx.PIXEL_SIZE, context=CONTEXT, mode="identities")
        assert native.cells is not None
        assert native.cells.cell_methods is None
        assert native.cells.nucleus_centroids is None
        np.testing.assert_array_equal(native.cells.nucleus_cells, [0, 1, 2, 2])

    @pytest.mark.parametrize(("profile", "mutate", "match"), list(STORE_DEFECTS.values()), ids=list(STORE_DEFECTS))
    def test_rejects_inconsistent_stores(
        self, tmp_path: Path, profile: fx.Profile, mutate: Mutation, match: str
    ) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, profile)
        _rewrite(bundle.root / "cells.zarr.zip", mutate)

        with pytest.raises(ReaderFormatError, match=match):
            _read(bundle)

    def test_rejects_unequal_mask_shapes(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0)

        def shrink(group: zarr.Group) -> None:
            del group["masks/0"]
            group.require_group("masks").create_array("0", data=np.zeros((8, 8), dtype=np.uint32), compressors=None)

        _rewrite(bundle.root / "cells.zarr.zip", shrink)
        with pytest.raises(ReaderFormatError, match="equal nucleus and cell masks"):
            _read(bundle)

    def test_rejects_masks_other_than_uint32(self, tmp_path: Path) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0)

        # 64-bit labels would lose exact IDs in generated label pyramids.
        def widen(group: zarr.Group) -> None:
            source = group["masks/1"]
            assert isinstance(source, zarr.Array)
            mask = np.asarray(source[...], dtype=np.uint64)
            del group["masks/1"]
            group.require_group("masks").create_array("1", data=mask, compressors=None)

        _rewrite(bundle.root / "cells.zarr.zip", widen)
        with pytest.raises(ReaderFormatError, match="2-D uint32 label mask"):
            _read(bundle)

    @pytest.mark.parametrize("fail", [False, True])
    def test_store_closes_on_success_and_failure(self, tmp_path: Path, mocker: MockerFixture, *, fail: bool) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_2_0)
        close = mocker.spy(_cells.ZipStore, "close")
        if fail:
            mocker.patch.object(_cells, "_summary", side_effect=RuntimeError("injected"))
            with pytest.raises(RuntimeError, match="injected"):
                _read(bundle)
        else:
            _read(bundle)

        assert close.call_count >= 1


class TestMaskProjection:
    """Labels alone need mask metadata and family checks, with no eager cell products."""

    @pytest.mark.parametrize("profile", [fx.XOA_1_0, fx.XOA_1_9, fx.XOA_2_0])
    def test_reads_only_transform_values(self, tmp_path: Path, mocker: MockerFixture, profile: fx.Profile) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, profile)
        reads = mocker.spy(zarr.Array, "__getitem__")
        close = mocker.spy(_cells.ZipStore, "close")
        masks = read_cells_store(
            ArtifactFile(bundle.root / "cells.zarr.zip"),
            profile.family,
            pixel_size=fx.PIXEL_SIZE,
            context=CONTEXT,
            mode="masks",
        ).masks
        assert masks is not None
        assert set(masks.sources) == {"cell", "nucleus"}
        np.testing.assert_array_equal(np.reciprocal(masks.spacing_xy), fx.MASK_GAIN_XY)
        assert masks.sources["cell"].shape == fx.SHAPE
        assert masks.sources["cell"].chunks == fx.MASK_CHUNKS
        assert masks.sources["cell"].dtype == np.uint32
        assert masks.sources["cell"].key == "masks/1"
        assert masks.sources["nucleus"].key == "masks/0"
        assert [call.args[0].path for call in reads.call_args_list] == ["masks/homogeneous_transform"]
        assert close.call_count >= 1

    @pytest.mark.parametrize("profile", [fx.XOA_1_0, fx.XOA_1_9, fx.XOA_2_0])
    def test_unrelated_cell_arrays_are_not_required(self, tmp_path: Path, profile: fx.Profile) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, profile)

        def remove(group: zarr.Group) -> None:
            group.attrs["minor_version"] = 17
            del group["cell_id"]
            del group["cell_summary"]
            if profile.family == "polygon_sets":
                for key in ("polygon_sets/0/cell_index", "polygon_sets/1/cell_index", "polygon_sets/1/method"):
                    del group[key]

        path = ArtifactFile(bundle.root / "cells.zarr.zip")
        _rewrite(path, remove)
        masks = read_cells_store(path, profile.family, pixel_size=fx.PIXEL_SIZE, context=CONTEXT, mode="masks").masks
        assert masks is not None
        assert set(masks.sources) == {"cell", "nucleus"}
        with pytest.raises(ReaderFormatError, match="cell_id"):
            _read(bundle)

    @pytest.mark.parametrize("import_kind", ["transcripts", "cells_only"])
    def test_import_mask_eligibility(self, tmp_path: Path, import_kind: Literal["transcripts", "cells_only"]) -> None:
        bundle = fx.write_xenium_bundle(tmp_path, fx.XOA_3_0, fx.Options(import_kind=import_kind))
        masks = read_cells_store(
            ArtifactFile(bundle.root / "cells.zarr.zip"),
            "polygon_sets",
            pixel_size=fx.PIXEL_SIZE,
            context=CONTEXT,
            mode="masks",
        ).masks
        if import_kind == "transcripts":
            assert masks is None
        else:
            assert masks is not None
            assert set(masks.sources) == {"cell", "nucleus"}
