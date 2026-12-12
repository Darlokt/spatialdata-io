"""Projected CosMx metadata, exact alignment, calibration and linkage."""

from __future__ import annotations

import gzip
import re
from typing import TYPE_CHECKING

import numpy as np
import pytest
from scipy import sparse
from spatialdata.models import get_table_keys

from spatialdata_io._positions import POSITIONS_KEY
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
from spatialdata_io.readers.cosmx._counts import Counts, read_counts
from spatialdata_io.readers.cosmx._layout import CsvFile, ProjectedCsv, inspect_metadata
from spatialdata_io.readers.cosmx._tables import (
    align_counts,
    build_table,
    read_metadata,
)

if TYPE_CHECKING:
    from pathlib import Path


_COUNTS = '"fov","cell_ID","B","HLA-A","NegPrb1"\n2,1,0,3,0\n1,0,9,9,9\n1,2,4,0,1\n1,1,0,0,2\n'
_METADATA = (
    "fov,cell_ID,CenterX_local_px,CenterY_local_px,CenterX_global_px,CenterY_global_px,Area,Mean.DAPI,note\n"
    "1,1,2,5,102,15,4,1.5,01\n1,2,6,2,106,12,3,NA,\n2,1,2,5,202,25,5,,x\n"
)


def _cells(tmp_path: Path, text: str, *, compressed: bool = False) -> ProjectedCsv:
    path = tmp_path / ("m.csv.gz" if compressed else "m.csv")
    path.write_bytes(gzip.compress(text.encode(), mtime=0) if compressed else text.encode())
    return inspect_metadata(CsvFile(ArtifactFile(path), compressed=compressed), table=True, points=False)


def _matrix(tmp_path: Path, text: str) -> Counts:
    path = ArtifactFile(tmp_path / "c.csv")
    path.write_text(text)
    return read_counts(CsvFile(path, compressed=False), ("B", "HLA-A", "NegPrb1"), expression=True)


class TestReadMetadata:
    """Keys, centers, rounding bounds, and annotation types are exact."""

    @pytest.mark.parametrize("compressed", [False, True])
    def test_printed_coordinate_precision_is_independent_of_numeric_value(
        self, tmp_path: Path, *, compressed: bool
    ) -> None:
        text = (
            "fov,cell_ID,CenterX_local_px,CenterY_local_px,CenterX_global_px,CenterY_global_px\n"
            "1,1,2.00,5.000,102.0000,15.00000\n"
            "1,2,6.0,2.0,106.00,12.00\n"
        )
        metadata = read_metadata(_cells(tmp_path, text, compressed=compressed))
        np.testing.assert_array_equal(metadata.local, [[2, 5], [6, 2]])
        np.testing.assert_array_equal(metadata.global_, [[102, 15], [106, 12]])
        np.testing.assert_array_equal(metadata.samples[0].local_half, [0.005, 0.05])
        np.testing.assert_array_equal(metadata.samples[0].global_half, [0.00005, 0.005])
        np.testing.assert_array_equal(metadata.samples[1].local_half, [0.0005, 0.05])
        np.testing.assert_array_equal(metadata.samples[1].global_half, [0.000005, 0.005])

    @pytest.mark.parametrize("compressed", [False, True])
    def test_typed_annotations_preserve_rounding_nulls_and_literal_strings(
        self, tmp_path: Path, *, compressed: bool
    ) -> None:
        text = _METADATA.replace("4,1.5,01", "0.10000000000000002,1e-400,NA")
        metadata = read_metadata(_cells(tmp_path, text, compressed=compressed))
        assert str(metadata.obs["Area"].dtype) == "double[pyarrow]"
        assert metadata.obs["Area"].iloc[0] == float("0.10000000000000002")
        assert metadata.obs["Mean.DAPI"].iloc[0] == 0.0
        assert metadata.obs["Mean.DAPI"].isna().tolist() == [False, True, True]
        assert metadata.obs["note"].tolist() == ["NA", "", "x"]

    @pytest.mark.parametrize("token", ["NULL", "nan"])
    def test_numeric_annotations_allow_only_declared_null_spellings(self, tmp_path: Path, token: str) -> None:
        with pytest.raises(ReaderFormatError, match=r"malformed CSV|nonfinite"):
            read_metadata(_cells(tmp_path, _METADATA.replace("4,1.5,01", f"4,{token},01")))

    def test_types_and_samples(self, tmp_path: Path) -> None:
        metadata = read_metadata(_cells(tmp_path, _METADATA))
        assert metadata.keys.get_level_values(0).tolist() == [1, 1, 2]
        assert metadata.keys.get_level_values(1).tolist() == [1, 2, 1]
        np.testing.assert_array_equal(metadata.local, [[2, 5], [6, 2], [2, 5]])
        np.testing.assert_array_equal(metadata.global_, [[102, 15], [106, 12], [202, 25]])
        np.testing.assert_array_equal(metadata.samples[0].local_half, [0.5, 0.5, 0.5])
        for axis, samples in enumerate(metadata.samples):
            assert np.shares_memory(samples.local, metadata.local[:, axis])
            assert np.shares_memory(samples.global_, metadata.global_[:, axis])
            np.testing.assert_array_equal(samples.local, metadata.local[:, axis])
            np.testing.assert_array_equal(samples.global_, metadata.global_[:, axis])
        obs = metadata.obs
        assert obs.columns.tolist() == ["fov", "cell_ID", "Area", "Mean.DAPI", "note"]
        assert obs["Mean.DAPI"].isna().tolist() == [False, True, True]
        assert obs["note"].tolist() == ["01", "", "x"]

    @pytest.mark.parametrize(
        ("replace", "match"),
        [
            (("106,12", "inf,12"), "non-decimal"),
            (("1,2,6,2", "1,1.0,6,2"), "malformed CSV"),
            (("01\n", "01\n9,9,0x1,1,1,1,1,1,\n"), "non-decimal|nonnumeric"),
        ],
    )
    def test_rejects(self, tmp_path: Path, replace: tuple[str, str], match: str) -> None:
        with pytest.raises(ReaderFormatError, match=match):
            read_metadata(_cells(tmp_path, _METADATA.replace(*replace, 1)))

    def test_unusable_column_names_are_sanitized(self, tmp_path: Path) -> None:
        header = "Region,Cell_ID,cell_id,my note,NOTE,cell,Cell,"
        rows = ("A,1,c_x,x,y,c_1_1,u,", "B,2,c_y,x,y,c_1_2,v,", "C,3,c_z,x,y,c_2_1,w,")
        lines = _METADATA.splitlines()
        text = "\n".join([header + lines[0], *(row + line for row, line in zip(rows, lines[1:], strict=True))]) + "\n"
        message = (
            "cosmx: the cell metadata CSV header has column names that a SpatialData table does not accept; using "
            "'Region' -> 'Region_1', 'Cell_ID' -> 'Cell_ID_1', 'cell_id' -> 'cell_id_2', 'my note' -> 'my_note', "
            "'Cell' -> 'Cell_1', 'note' -> 'note_1'. Rename the source columns to choose the names explicitly."
        )
        with pytest.warns(UserWarning, match=re.escape(message)) as caught:
            obs = read_metadata(_cells(tmp_path, text)).obs
        assert [str(warning.message) for warning in caught] == [message]
        assert obs.columns.tolist() == [
            "fov", "cell_ID", "Area", "Mean.DAPI", "Region_1", "Cell_ID_1", "cell_id_2", "my_note", "NOTE", "cell",
            "Cell_1", "note_1",
        ]  # fmt: skip
        assert obs["note_1"].tolist() == ["01", "", "x"]
        assert obs["cell"].tolist() == ["c_1_1", "c_1_2", "c_2_1"]

    def test_truncated_gzip_stream_fails(self, tmp_path: Path) -> None:
        path = _cells(tmp_path, _METADATA, compressed=True)
        path.path.write_bytes(path.path.read_bytes()[:-12])
        with pytest.raises(ReaderFormatError, match="invalid gzip data") as caught:
            read_metadata(path)
        assert caught.value.context == ReaderErrorContext("cosmx", "cell metadata")


class TestBuildTable:
    """Counts follow metadata order by exact keys; the populations must be identical."""

    def test_aligned_linked_table(self, tmp_path: Path) -> None:
        metadata_path = _cells(tmp_path, _METADATA)
        counts = _matrix(tmp_path, _COUNTS)
        metadata = read_metadata(metadata_path)
        expression = align_counts(counts, metadata)
        assert expression is not None
        table = build_table(expression, metadata, counts.features, regions=("first", "second"))
        assert isinstance(table.X, sparse.csr_array)
        np.testing.assert_array_equal(table.X.toarray(), [[0, 0, 2], [4, 0, 1], [0, 3, 0]])
        assert table.obs_names.tolist() == ["0", "1", "2"]
        assert table.var_names.tolist() == ["B", "HLA-A", "NegPrb1"]
        assert table.obs["region"].tolist() == ["first", "first", "second"]
        np.testing.assert_array_equal(table.obsm["spatial_pixels"], [[2, 5], [6, 2], [2, 5]])
        np.testing.assert_array_equal(table.obsm["spatial_global_pixels"], [[102, 15], [106, 12], [202, 25]])
        assert "spatial" not in table.obsm
        assert table.obs["spatial_pixel_frame"].tolist() == ["fov_1_pixels", "fov_1_pixels", "fov_2_pixels"]
        assert table.obs["spatial_pixel_frame"].cat.categories.tolist() == ["fov_1_pixels", "fov_2_pixels"]
        assert table.uns[POSITIONS_KEY] == {
            "schema_version": 1,
            "coordinates": {
                "spatial_pixels": {
                    "axes": ["x", "y"], "units": "pixel", "position": "cell center", "frame_key": "spatial_pixel_frame"
                },
                "spatial_global_pixels": {
                    "axes": ["x", "y"], "units": "pixel", "position": "cell center", "frame": "global_pixels"
                },
            },
        }  # fmt: skip
        assert get_table_keys(table) == (["first", "second"], "region", "cell_ID")

    def test_calibration_preserves_sparse_and_native_buffers(self, tmp_path: Path) -> None:
        metadata_path = _cells(tmp_path, _METADATA)
        source = "fov,cell_ID,B,HLA-A,NegPrb1\n1,1,0,0,2\n1,2,4,0,1\n2,1,0,3,0\n"
        counts = _matrix(tmp_path, source)
        metadata = read_metadata(metadata_path)
        expression = align_counts(counts, metadata)
        assert expression is not None
        table = build_table(expression, metadata, counts.features, regions=(), pixel_size_um=0.5)
        assert isinstance(table.X, sparse.csr_array)
        assert counts.expression is not None
        assert np.shares_memory(table.X.data, counts.expression.data)
        assert "region" not in table.obs
        assert "spatialdata_attrs" not in table.uns
        assert table.obsm["spatial_pixels"] is metadata.local
        assert table.obsm["spatial_global_pixels"] is metadata.global_
        assert not np.shares_memory(table.obsm["spatial"], metadata.global_)
        np.testing.assert_array_equal(table.obsm["spatial"], metadata.global_ * 0.5)
        assert table.uns[POSITIONS_KEY]["coordinates"]["spatial"] == {
            "axes": ["x", "y"],
            "units": "micrometer",
            "position": "cell center",
            "frame": "global",
            "calibration": {
                "global": "Caller-declared 0.5 micrometres per validated global pixel; no stage registration."
            },
        }

    def test_population_mismatch_fails_instead_of_intersecting(self, tmp_path: Path) -> None:
        metadata_path = _cells(tmp_path, _METADATA)
        counts = _matrix(tmp_path, _COUNTS.replace("2,1,0,3,0\n", "2,7,0,3,0\n"))
        with pytest.raises(ReaderFormatError, match="identical positive count and metadata populations"):
            align_counts(counts, read_metadata(metadata_path))

    def test_zero_and_signed_nonzero_subnormal_products_are_preserved(self, tmp_path: Path) -> None:
        metadata_path = _cells(tmp_path, _METADATA)
        metadata = read_metadata(metadata_path)
        metadata.global_[:] = [[0, -0.0], [1, -1], [2, -2]]
        counts = _matrix(tmp_path, _COUNTS)
        expression = align_counts(counts, metadata)
        assert expression is not None
        table = build_table(expression, metadata, counts.features, regions=(), pixel_size_um=5e-324)
        physical = table.obsm["spatial"]
        assert isinstance(physical, np.ndarray)
        np.testing.assert_array_equal(physical, [[0, -0.0], [5e-324, -5e-324], [1e-323, -1e-323]])
        np.testing.assert_array_equal(np.signbit(physical), np.signbit(metadata.global_))
