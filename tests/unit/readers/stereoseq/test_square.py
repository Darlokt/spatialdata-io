"""Exact square records, first-occurrence coordinates and bounded reads."""

from __future__ import annotations

from traceback import format_exception_only
from typing import TYPE_CHECKING, Literal

import h5py
import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy.sparse import csr_array, sparray, spmatrix

from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.stereoseq import _schemas, _square
from spatialdata_io.readers.stereoseq._metadata import inspect_square
from spatialdata_io.readers.stereoseq._square import read_square
from tests._assertions import require_csr
from tests.integration.readers.stereoseq._fixtures import write_numeric_gef, write_square_gef

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


class TestReadSquare:
    """Protect the stored-bin numerical and resource contract."""

    @pytest.mark.parametrize("byteorder", ["<", ">"])
    @pytest.mark.parametrize("wide", [False, True])
    def test_byteorder_preserves_exact_aggregation_and_exons(
        self, tmp_path: Path, byteorder: Literal["<", ">"], *, wide: bool
    ) -> None:
        path = write_numeric_gef(tmp_path / "s.gef", kind="square", byteorder=byteorder, wide=wide)
        (result,) = read_square(inspect_square(ArtifactFile(path), (1,)))
        table = result.table
        assert isinstance(table.X, csr_array)
        assert table.X.dtype == np.dtype(np.float64 if wide else np.float32)
        assert_array_equal(table.X.data, [2**53 if wide else 6, 3])
        assert_array_equal(require_csr(table.layers["exon"]).data, [2**53 - 1 if wide else 3, 1])
        assert_array_equal(result.coordinates, [[5, 6], [1, 2]])

    def test_unsupported_modality_fails_before_square_payload_discovery(self, tmp_path: Path) -> None:
        path = ArtifactFile(tmp_path / "protein.gef")
        with h5py.File(path, "w") as handle:
            handle.attrs["omics"] = "Proteomics"
        with pytest.raises(ReaderFormatError, match="omics"):
            read_square(inspect_square(path, (1,)))

    def test_native_transcriptomic_modality(self, tmp_path: Path) -> None:
        path = write_square_gef(tmp_path / "s.gef", bins=(1,))
        with h5py.File(path, "a") as handle:
            handle.attrs["omics"] = np.array([b"Transcriptomics"], dtype="S32")

        (result,) = read_square(inspect_square(ArtifactFile(path), (1,)))
        assert isinstance(result.table.X, csr_array)
        assert_array_equal(result.table.X.data, [6, 3])

    @pytest.mark.parametrize("profile", ["name_only", "id_and_name"])
    def test_exact_order_zero_features_and_exon(
        self, tmp_path: Path, profile: Literal["name_only", "id_and_name"]
    ) -> None:
        path = write_square_gef(tmp_path / "s.gef", profile=profile, overflow=True, empty_feature=True)
        (result,) = read_square(inspect_square(ArtifactFile(path), (50,)))
        table = result.table
        assert isinstance(table.X, sparray)
        assert not isinstance(table.X, spmatrix)
        assert isinstance(table.X, csr_array)
        assert table.X.dtype == np.dtype(np.float32)
        assert table.var_names.tolist() == (
            ["z", "a", "empty"] if profile == "name_only" else ["g_z", "g_a", "g_empty"]
        )
        assert table.obs_names.tolist() == ["0", "1"]
        assert_array_equal(result.coordinates, [[5, 6], [1, 2]])
        assert_array_equal(table.X.data, [300, 3])
        assert_array_equal(table.X.indices, [0, 1])
        assert_array_equal(require_csr(table.layers["exon"]).data, [3, 1])
        assert result.bin_size == 50
        assert result.source.grid.origin == (0, 0)
        assert result.source.grid.resolution == 500
        assert result.source.version == ("gef-2" if profile == "name_only" else "gef-4")

    def test_root_version_applies_to_every_bin(self, tmp_path: Path) -> None:
        path = write_square_gef(tmp_path / "s.gef", bins=(1, 50))
        with h5py.File(path, "a") as handle:
            handle.attrs["version"] = np.array([3], dtype=np.uint32)

        results = read_square(inspect_square(ArtifactFile(path), "all"))
        assert [result.source.version for result in results] == ["gef-3", "gef-3"]

    def test_absent_version_is_unknown(self, tmp_path: Path) -> None:
        path = write_square_gef(tmp_path / "s.gef", bins=(1,))
        with h5py.File(path, "a") as handle:
            del handle.attrs["version"]

        (result,) = read_square(inspect_square(ArtifactFile(path), (1,)))
        assert result.source.version is None

    def test_malformed_version_fails(self, tmp_path: Path) -> None:
        path = write_square_gef(tmp_path / "s.gef", bins=(1,))
        with h5py.File(path, "a") as handle:
            handle.attrs["version"] = np.uint32(0)

        with pytest.raises(ReaderFormatError, match="GEF version"):
            read_square(inspect_square(ArtifactFile(path), (1,)))

    def test_all_stored_bins_numeric_order(self, tmp_path: Path) -> None:
        path = write_square_gef(tmp_path / "s.gef", bins=(50, 1))
        with h5py.File(path, "a") as handle:
            handle["geneExp"].create_group("other")

        results = read_square(inspect_square(ArtifactFile(path), "all"))
        assert [result.bin_size for result in results] == [1, 50]

    def test_unselected_bin_and_absent_exons_are_not_requirements(self, tmp_path: Path) -> None:
        path = write_square_gef(tmp_path / "s.gef", bins=(1, 50))
        with h5py.File(path, "a") as handle:
            del handle["geneExp/bin1/exon"]
            del handle["geneExp/bin50/expression"]

        (result,) = read_square(inspect_square(ArtifactFile(path), (1,)))
        assert "exon" not in result.table.layers
        assert isinstance(result.table.X, csr_array)
        assert_array_equal(result.table.X.data, [6, 3])

    @pytest.mark.parametrize("names", [("bin01",), ()])
    def test_missing_and_ambiguous_bins(self, tmp_path: Path, names: tuple[str, ...]) -> None:
        path = write_square_gef(tmp_path / "s.gef", bins=(1,))
        with h5py.File(path, "a") as handle:
            for name in names:
                handle.copy("geneExp/bin1", f"geneExp/{name}")

        with pytest.raises(ReaderFormatError, match=r"bins|bin names"):
            read_square(inspect_square(ArtifactFile(path), (50,)))

    def test_empty_bin_and_explicit_zeros(self, tmp_path: Path) -> None:
        path = write_square_gef(tmp_path / "s.gef", bins=(1,))
        with h5py.File(path, "a") as handle:
            group = handle["geneExp/bin1"]
            genes = group["gene"][:]
            genes["count"] = 0
            genes["offset"] = 0
            group["gene"][:] = genes
            expression = group["expression"]
            dtype, attrs = expression.dtype, dict(expression.attrs)
            del group["expression"]
            replacement = group.create_dataset("expression", data=np.empty(0, dtype=dtype))
            replacement.attrs.update(attrs)
            del group["exon"]

        (result,) = read_square(inspect_square(ArtifactFile(path), (1,)))
        assert result.table.shape == (0, 2)
        assert isinstance(result.table.X, csr_array)
        assert result.table.X.nnz == 0

        path = write_square_gef(path, bins=(1,))
        with h5py.File(path, "a") as handle:
            expression = handle["geneExp/bin1/expression"][:]
            expression["count"] = 0
            handle["geneExp/bin1/expression"][:] = expression

        (result,) = read_square(inspect_square(ArtifactFile(path), (1,)))
        assert result.table.shape == (2, 2)
        assert isinstance(result.table.X, csr_array)
        assert result.table.X.nnz == 2
        assert isinstance(result.table.X, csr_array)
        assert_array_equal(result.table.X.data, [0, 0])

    @pytest.mark.parametrize(
        ("coordinate_dtype", "coordinates"), [("i4", [-2147483648, 2147483647]), ("u4", [0, 4294967295])]
    )
    def test_coordinate_extremes(self, tmp_path: Path, coordinate_dtype: str, coordinates: list[int]) -> None:
        path = write_square_gef(tmp_path / "s.gef", bins=(1,))
        with h5py.File(path, "a") as handle:
            group = handle["geneExp/bin1"]
            attrs = dict(group["expression"].attrs)
            del group["expression"]
            dataset = group.create_dataset(
                "expression",
                data=np.array(
                    [
                        (coordinates[0], coordinates[1], 1),
                        (coordinates[0], coordinates[1], 2),
                        (coordinates[1], coordinates[0], 3),
                    ],
                    dtype=[("x", coordinate_dtype), ("y", coordinate_dtype), ("count", "u4")],
                ),
            )
            dataset.attrs.update(attrs)

        (result,) = read_square(inspect_square(ArtifactFile(path), (1,)))
        assert result.coordinates.dtype == np.dtype(np.int64)
        assert_array_equal(result.coordinates, [coordinates, coordinates[::-1]])

    def test_mixed_signedness_uses_distinct_coordinate_keys(self, tmp_path: Path) -> None:
        path = write_square_gef(tmp_path / "s.gef", bins=(1,))
        with h5py.File(path, "a") as handle:
            group = handle["geneExp/bin1"]
            attrs = dict(group["expression"].attrs)
            del group["expression"]
            dataset = group.create_dataset(
                "expression",
                data=np.array(
                    [(-1, 4294967295, 1), (-1, 0, 2), (0, 4294967295, 3)],
                    dtype=[("x", "i4"), ("y", "u4"), ("count", "u4")],
                ),
            )
            dataset.attrs.update(attrs)

        (result,) = read_square(inspect_square(ArtifactFile(path), (1,)))
        assert_array_equal(result.coordinates, [[-1, 4294967295], [-1, 0], [0, 4294967295]])
        assert isinstance(result.table.X, csr_array)
        assert_array_equal(result.table.X.data, [1, 2, 3])

    def test_bounded_slices_and_no_densification(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = write_square_gef(tmp_path / "s.gef", bins=(1,))
        mocker.patch.object(_schemas, "EXPRESSION_BUFFER_BYTES", 18)
        mocker.patch.object(csr_array, "toarray", side_effect=AssertionError("densified"))
        getitem = h5py.Dataset.__getitem__
        sizes: list[int] = []

        def tracked(dataset: h5py.Dataset, key: object) -> object:
            if dataset.name.endswith("/expression"):
                assert isinstance(key, slice)
                sizes.append((key.stop - key.start) * dataset.dtype.itemsize)
            return getitem(dataset, key)

        mocker.patch.object(h5py.Dataset, "__getitem__", tracked)

        (result,) = read_square(inspect_square(ArtifactFile(path), (1,)))
        assert sizes == [9, 9, 9]
        assert isinstance(result.table.X, csr_array)
        assert_array_equal(result.table.X.data, [6, 3])

    def test_source_closes_on_schema_failure(self, tmp_path: Path, mocker: MockerFixture) -> None:
        path = write_square_gef(tmp_path / "s.gef", bins=(1,))
        handle = h5py.File(path, "r")
        mocker.patch.object(h5py, "File", return_value=handle)
        mocker.patch.object(_schemas, "feature_schema", side_effect=RuntimeError("injected"))

        with pytest.raises(RuntimeError, match="injected"):
            read_square(inspect_square(ArtifactFile(path), (1,)))
        assert not handle.id.valid

    def test_external_io_error_has_context(self, tmp_path: Path) -> None:
        with pytest.raises(OSError, match="No such file") as caught:
            read_square(inspect_square(ArtifactFile(tmp_path / "missing.gef"), (1,)))
        assert "stereoseq" in caught.value.__notes__[0]


class TestReadSquareAggregation:
    """Compare aggregation and output with independent Python integer totals."""

    @pytest.mark.parametrize("value", [2**53 + 1, 2**53 + 2, 2**54])
    def test_integer_count_limit_error_identifies_source(self, tmp_path: Path, value: int) -> None:
        path = write_square_gef(tmp_path / "s.gef", bins=(1,))
        with h5py.File(path, "a") as handle:
            group = handle["geneExp/bin1"]
            attrs = dict(group["expression"].attrs)
            del group["expression"]
            group["expression"] = np.array(
                [(5, 6, value), (5, 6, 0), (1, 2, 3)], dtype=[("x", "i4"), ("y", "i4"), ("count", "u8")]
            )
            group["expression"].attrs.update(attrs)
        with pytest.raises(ReaderFormatError, match=r"above 2\*\*53") as caught:
            read_square(inspect_square(ArtifactFile(path), (1,)))
        diagnostic = "".join(format_exception_only(caught.value))
        assert str(path) in diagnostic
        assert diagnostic.count("gef-2") == 1

    def test_float64_output_preserves_completed_sum_and_exon_dtype(self, tmp_path: Path) -> None:
        path = write_square_gef(tmp_path / "s.gef", bins=(1,))
        with h5py.File(path, "a") as handle:
            group = handle["geneExp/bin1"]
            attrs = dict(group["expression"].attrs)
            del group["expression"]
            group["expression"] = np.array(
                [(5, 6, 2**24), (5, 6, 1), (1, 2, 3)], dtype=[("x", "i4"), ("y", "i4"), ("count", "u4")]
            )
            group["expression"].attrs.update(attrs)
        (result,) = read_square(inspect_square(ArtifactFile(path), (1,)))
        assert isinstance(result.table.X, csr_array)
        assert result.table.X.dtype == require_csr(result.table.layers["exon"]).dtype == np.dtype(np.float64)
        assert int(result.table.X.data[0]) == 2**24 + 1

    @pytest.mark.parametrize(("dtype", "maximum"), [("u1", 255), ("u2", 65535), ("u4", 4294967295)])
    def test_native_count_widths_promote_before_summation(self, tmp_path: Path, dtype: str, maximum: int) -> None:
        path = write_square_gef(tmp_path / "s.gef", bins=(1,))
        with h5py.File(path, "a") as handle:
            group = handle["geneExp/bin1"]
            attrs = dict(group["expression"].attrs)
            del group["expression"]
            dataset = group.create_dataset(
                "expression",
                data=np.array(
                    [(9, maximum, 6, 5), (9, 1, 6, 5), (9, 3, 2, 1)],
                    dtype=[("unselected", "u2"), ("count", dtype), ("y", "i4"), ("x", "i4")],
                ),
            )
            dataset.attrs.update(attrs)
        (result,) = read_square(inspect_square(ArtifactFile(path), (1,)))
        assert isinstance(result.table.X, csr_array)
        assert int(result.table.X.data[0]) == maximum + 1

    @pytest.mark.parametrize(
        ("first", "second", "error"),
        [
            (2**53 - 1, 1, None),
            (2**53, 1, r"above 2\*\*53"),
            (2**64 - 1, 1, "lossless"),
            (2**64 - 1, 2**64 - 1, "lossless"),
        ],
    )
    def test_exon_limits_are_checked_independently(
        self, tmp_path: Path, first: int, second: int, error: str | None
    ) -> None:
        path = write_square_gef(tmp_path / "s.gef", bins=(1,))
        with h5py.File(path, "a") as handle:
            del handle["geneExp/bin1/exon"]
            handle["geneExp/bin1/exon"] = np.array([first, second, 0], dtype="u8")
        if error is not None:
            with pytest.raises(ReaderFormatError, match=error):
                read_square(inspect_square(ArtifactFile(path), (1,)))
        else:
            (result,) = read_square(inspect_square(ArtifactFile(path), (1,)))
            assert isinstance(result.table.X, csr_array)
            exon = require_csr(result.table.layers["exon"])
            assert result.table.X.dtype == exon.dtype == np.dtype(np.float64)
            assert int(exon.data[0]) == 2**53

    @pytest.mark.parametrize(
        ("values", "error"),
        [
            ([2**53 - 1, 1], None),
            ([2**32, 1], None),
            ([2**53, 1], r"above 2\*\*53"),
            ([2**64 - 4096, 2048], r"above 2\*\*53"),
            ([2**64 - 1, 1], "lossless"),
            ([2**64 - 1, 2**64 - 1], "lossless"),
        ],
    )
    def test_uint64_duplicate_sum_limits(self, tmp_path: Path, values: list[int], error: str | None) -> None:
        path = write_square_gef(tmp_path / "s.gef", bins=(1,))
        with h5py.File(path, "a") as handle:
            group = handle["geneExp/bin1"]
            attrs = dict(group["expression"].attrs)
            del group["expression"]
            dataset = group.create_dataset(
                "expression",
                data=np.array(
                    [(5, 6, values[0]), (5, 6, values[1]), (1, 2, 3)], dtype=[("x", "i4"), ("y", "i4"), ("count", "u8")]
                ),
            )
            dataset.attrs.update(attrs)

        if error is not None:
            with pytest.raises(ReaderFormatError, match=error):
                read_square(inspect_square(ArtifactFile(path), (1,)))
        else:
            (result,) = read_square(inspect_square(ArtifactFile(path), (1,)))
            assert isinstance(result.table.X, csr_array)
            assert int(result.table.X.data[0]) == sum(values)


class TestReadRecords:
    """Retain the source integer domain in one native destination per payload."""

    @pytest.mark.parametrize("byteorder", ["<", ">"])
    @pytest.mark.parametrize("width", [1, 2, 4, 8])
    def test_native_destinations_preserve_unsigned_extremes(self, tmp_path: Path, byteorder: str, width: int) -> None:
        maximum = 2 ** (8 * width) - 1
        count_dtype = f"{byteorder}u{width}"
        with h5py.File(tmp_path / "s.gef", "w") as handle:
            expression = handle.create_dataset(
                "expression",
                data=np.array(
                    [(-(2**31), 2**32 - 1, maximum)],
                    dtype=[("x", ">i4"), ("y", ">u4"), ("count", count_dtype)],
                ),
            )
            exons = handle.create_dataset("exon", data=np.array([maximum], dtype=count_dtype))
            coordinates, counts, exon_counts = _square._read_records(expression, exons)
        assert counts.dtype == np.dtype(f"u{width}")
        assert counts.dtype.isnative
        assert int(counts[0]) == maximum
        assert exon_counts is not None
        assert exon_counts.dtype == counts.dtype
        assert int(exon_counts[0]) == maximum
        assert_array_equal(coordinates, [[-(2**31), 2**32 - 1]])


class TestAggregateCounts:
    """Select safe floating arithmetic before addition, with exact integer fallback."""

    @pytest.mark.parametrize(
        ("values", "source_dtype", "result_dtype"),
        [
            ([200, 100], "u1", "float32"),
            ([2**23, 2**23], "u4", "float32"),
            ([2**52, 2**52], "u8", "float64"),
            ([2**24 - 1, 1], "u4", "float64"),
            ([2**24, 1], "u4", "float64"),
            ([2**24, 1, 1], "u4", "float64"),
            ([2**53, 1, 1], "u8", "uint64"),
            ([2**53 + 1, 1], "u8", "uint64"),
            ([2**64 - 4096, 2048], "u8", "uint64"),
        ],
    )
    def test_exact_sums_and_source_ownership(
        self, tmp_path: Path, values: list[int], source_dtype: str, result_dtype: str
    ) -> None:
        source = np.array(values, dtype=source_dtype)
        rows = np.zeros(len(source), dtype=np.int64)
        indptr = np.array([0, len(source)], dtype=np.int64)
        result = _square._aggregate_counts(source, rows, indptr, 1, ArtifactFile(tmp_path / "s.gef"))
        assert result.dtype == np.dtype(result_dtype)
        assert result.has_canonical_format
        assert result.shape == (1, 1)
        assert int(result.data[0]) == sum(values)
        assert_array_equal(source, np.array(values, dtype=source_dtype))
        assert_array_equal(rows, np.zeros(len(source), dtype=np.int64))
        assert_array_equal(indptr, [0, len(source)])

    @pytest.mark.parametrize("values", [[2**64 - 1, 1], [2**64 - 1, 2**64 - 1]])
    def test_rejects_duplicate_sums_outside_uint64_arithmetic_bound(self, tmp_path: Path, values: list[int]) -> None:
        source = np.array(values, dtype=np.uint64)
        rows = np.zeros(2, dtype=np.int64)
        indptr = np.array([0, 2], dtype=np.int64)
        path = ArtifactFile(tmp_path / "s.gef")

        with pytest.raises(ReaderFormatError, match="uint64 arithmetic") as caught:
            _square._aggregate_counts(source, rows, indptr, 1, path)

        assert caught.value.path == path
        assert_array_equal(source, np.array(values, dtype=np.uint64))

    def test_unrelated_feature_records_do_not_force_float64(self, tmp_path: Path) -> None:
        source = np.full(50, 1_000_000, dtype=np.uint32)
        rows = np.zeros(50, dtype=np.int64)
        indptr = np.arange(0, 51, 2, dtype=np.int64)
        result = _square._aggregate_counts(source, rows, indptr, 1, ArtifactFile(tmp_path / "s.gef"))
        assert result.dtype == np.dtype(np.float32)
        assert result.shape == (1, 25)
        assert_array_equal(result.data, np.full(25, 2_000_000, dtype=np.float32))
