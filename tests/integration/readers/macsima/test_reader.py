"""Public MACSima workflows for v0 and v1 exports in both folder layouts."""

from __future__ import annotations

import os
import shutil
from dataclasses import replace
from typing import TYPE_CHECKING

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import tifffile
from dask.callbacks import Callback
from spatialdata import read_zarr
from spatialdata.models import get_channel_names
from spatialdata.testing import assert_spatial_data_objects_are_identical
from spatialdata.transformations import Scale, get_transformation
from xarray import DataTree

from spatialdata_io._cli.commands.macsima import macsima_command
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers.macsima import macsima
from tests.integration.readers.macsima._fixtures import (
    V0_CHANNELS,
    V1_CHANNELS,
    ChannelSpec,
    SchemaVersion,
    full_resolution,
    write_channel,
    write_stack,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from click.testing import CliRunner
    from spatialdata import SpatialData
    from xarray import DataArray

    from spatialdata_io.readers.macsima._layout import ParsingStyle


def _image(result: SpatialData, name: str) -> DataArray:
    return full_resolution(result.images[name])


def _frames(result: SpatialData, name: str) -> dict[str, object]:
    frames = get_transformation(result.images[name], get_all=True)
    assert isinstance(frames, dict)
    return dict(frames)


class TestMacsima:
    """Discover, inspect, plan and assemble complete MACSima exports."""

    def test_equivalent_pixel_sizes_in_different_units_share_one_scale(self, tmp_path: Path) -> None:
        write_channel(tmp_path, V1_CHANNELS[0], version=1, index=0, physical_size=("0.10003", "µm"))
        write_channel(tmp_path, V1_CHANNELS[1], version=1, index=1, physical_size=("100.03", "nm"))

        result = macsima(tmp_path)

        image = _image(result, f"{tmp_path.name}_image")
        assert image.coords["c"].to_numpy().tolist() == ["CD3", "DAPI"]
        assert get_transformation(image, "global") == Scale([0.10003, 0.10003], axes=("x", "y"))

    @pytest.mark.parametrize(
        ("channels", "version", "software", "wire"),
        [(V0_CHANNELS, 0, "v0.15.3", None), (V1_CHANNELS, 1, "1.1.1", "v1.1")],
    )
    def test_single_folder_per_schema_version(
        self, tmp_path: Path, channels: tuple[ChannelSpec, ...], version: SchemaVersion, software: str, wire: str | None
    ) -> None:
        pixels = write_stack(tmp_path / "run", channels, version=version)
        executed: list[object] = []

        with Callback(posttask=lambda *args: executed.append(args)):
            result = macsima(tmp_path / "run")

        assert not executed
        assert list(result.images) == ["run_image"]
        assert list(result.tables) == ["run_table"]
        assert result.coordinate_systems == ["global"]
        image = _image(result, "run_image")
        assert image.dims == ("c", "y", "x")
        assert image.data.chunks == ((1,) * len(channels), (12,), (15,))
        # Both fixtures list their channels in cycle-then-name order.
        np.testing.assert_array_equal(image.data.compute(), np.stack(pixels))
        assert result.attrs["spatialdata_io_reader"] == "macsima"
        assert result.attrs.get("spatialdata_io_format_version") == wire
        assert result.attrs["macsima"] == {
            "stacks": {"run": {"software_versions": [software], "format_versions": [wire] if wire else []}}
        }

    @pytest.mark.parametrize(
        ("later_format", "software"), [("v1.1", "MACS iQ View Next 9.2"), ("v9.2", "MACS iQ View Next 9.2"), ("", "")]
    )
    def test_accepts_unknown_software_release_and_tracks_declared_versions(
        self, tmp_path: Path, later_format: str, software: str
    ) -> None:
        root = tmp_path / "run"
        later = replace(V1_CHANNELS[1], software_version=software, extra_annotations={"MetadataVersion": later_format})
        pixels = write_stack(root, (V1_CHANNELS[0], later), version=1)

        result = macsima(root)

        np.testing.assert_array_equal(_image(result, "run_image").data.compute(), np.stack(pixels))
        assert result.tables["run_table"].var_names.tolist() == ["CD3", "DAPI"]
        common = "v1.1" if later_format == "v1.1" else None
        assert result.attrs.get("spatialdata_io_format_version") == common
        assert result.attrs["macsima"] == {
            "stacks": {
                "run": {
                    "software_versions": sorted({"1.1.1", software} - {""}),
                    "format_versions": sorted({"v1.1", later_format} - {""}),
                }
            }
        }

    def test_rejects_mixed_acquisition_profiles_only_within_the_selected_stack(self, tmp_path: Path) -> None:
        root = tmp_path / "run"
        write_channel(root, V1_CHANNELS[0], version=1, index=0, stored_name="scan.tif")
        legacy = replace(V0_CHANNELS[0], cycle=2, well="D01", software_version="1.1.1")
        write_channel(root, legacy, version=0, index=1, stored_name="mics.tif")

        with pytest.raises(ReaderFormatError, match="one acquisition annotation profile per stack"):
            macsima(root)
        result = macsima(root, exclude_cycles=(2,))
        assert result.tables["run_table"].var_names.tolist() == ["CD3"]
        assert result.attrs["spatialdata_io_format_version"] == "v1.1"

    @pytest.mark.parametrize("version", [0, 1])
    @pytest.mark.parametrize("failure", ["calibration", "exposure"])
    def test_invalid_derived_metadata_fails_without_pixel_tasks(
        self, tmp_path: Path, version: SchemaVersion, failure: str
    ) -> None:
        channel = ChannelSpec("CD3", 1, "APC", exposure_ms="-1" if failure == "exposure" else "1")
        write_stack(
            tmp_path / "run",
            (channel,),
            version=version,
            physical_size=("5e-324", "nm") if failure == "calibration" else ("0.17", "µm"),
        )
        executed: list[object] = []
        with Callback(posttask=lambda *args: executed.append(args)), pytest.raises(ReaderFormatError):
            macsima(tmp_path / "run")
        assert not executed

    def test_multiple_folders_keep_provenance_and_separate_frames(self, tmp_path: Path) -> None:
        nuclei = tuple(ChannelSpec("DAPI", cycle, "DAPI") for cycle in (1, 2, 3))
        write_stack(tmp_path / "root" / "first run", V0_CHANNELS, version=0)
        write_stack(tmp_path / "root" / "second", nuclei, version=1, physical_size=("340", "nm"))

        with pytest.warns(UserWarning, match="using 'first_run'"):
            result = macsima(tmp_path / "root", parsing_style="processed_multiple_folders")

        assert list(result.images) == ["first_run_image", "second_image", "second_nuclei_image"]
        assert list(result.tables) == ["first_run_table", "second_table", "second_nuclei_table"]
        assert sorted(result.coordinate_systems) == ["first_run", "second"]
        # Every stack frame is in micrometres; the nuclei stack shares its parent's frame.
        for name, frame, size in [
            ("first_run_image", "first_run", 0.17),
            ("second_image", "second", 0.34),
            ("second_nuclei_image", "second", 0.34),
        ]:
            frames = _frames(result, name)
            assert list(frames) == [frame]
            scale = frames[frame]
            assert isinstance(scale, Scale)
            np.testing.assert_array_equal(scale.scale, [size, size])
        assert result.attrs["spatialdata_io_reader"] == "macsima"
        assert "spatialdata_io_format_version" not in result.attrs
        assert result.attrs["macsima"] == {
            "stacks": {
                "first_run": {"software_versions": ["v0.15.3"], "format_versions": []},
                "second": {"software_versions": ["1.1.1"], "format_versions": ["v1.1"]},
            }
        }

    def test_warnings_name_the_reader_at_the_callers_line(self, tmp_path: Path) -> None:
        channels = (ChannelSpec("CD3", 1, "APC", shape=(4, 5)), ChannelSpec("CD4", 2, "PE", shape=(3, 6)))
        write_stack(tmp_path / "run", channels, version=1)
        tifffile.imwrite(tmp_path / "run" / "preview.tif", np.zeros((3, 3), dtype=np.uint16), metadata=None)
        (tmp_path / "empty").mkdir()

        with pytest.warns(UserWarning, match="macsima") as caught:
            macsima(tmp_path, parsing_style="processed_multiple_folders")

        assert [str(warning.message) for warning in caught] == [
            f"macsima: no TIFF files found in {str(tmp_path / 'empty')!r}; skipping this folder.",
            "macsima: skipping TIFF files without OME metadata in stack 'run': ['preview.tif'].",
            "macsima: zero-padding the channels of stack 'run' to the common canvas (4, 6).",
        ]
        assert {warning.filename for warning in caught} == {__file__}

    def test_excluded_folder_is_omitted(self, tmp_path: Path) -> None:
        write_stack(tmp_path / "keep", V1_CHANNELS[:1], version=1)
        write_stack(tmp_path / "keep_old", V1_CHANNELS[:1], version=1)

        result = macsima(tmp_path, parsing_style="processed_multiple_folders", exclude_folder_names=["keep_old"])

        assert list(result.images) == ["keep_image"]
        assert result.coordinate_systems == ["global"]

    def test_nuclei_stack_shares_channel_names(self, tmp_path: Path) -> None:
        channels = (
            ChannelSpec("CD3", 1, "APC"),
            *(ChannelSpec("DAPI", cycle, "DAPI") for cycle in (1, 3, 5)),
            ChannelSpec("DAPI", 15, "DAPI", scan="B"),
        )
        write_stack(tmp_path / "run", channels, version=1)

        result = macsima(tmp_path / "run")

        assert get_channel_names(result.images["run_image"]) == ["CD3", "DAPI (1)", "DAPI (3)", "DAPI_background"]
        assert get_channel_names(result.images["run_nuclei_image"]) == ["DAPI (1)", "DAPI (2)", "DAPI (3)"]
        assert result.tables["run_nuclei_table"].var["cycle"].tolist() == [1, 3, 5]
        # The name column keeps the marker; var_names hold the numbered channel names.
        assert result.tables["run_table"].var["name"].tolist() == ["CD3", "DAPI", "DAPI", "DAPI_background"]
        assert sorted(result.coordinate_systems) == ["global"]

    def test_equal_shapes_are_aligned_by_pixel_positions(self, tmp_path: Path) -> None:
        channels = (
            ChannelSpec("CD3", 1, "APC", shape=(4, 5), offset=(0, 0)),
            ChannelSpec("CD4", 2, "PE", shape=(4, 5), offset=(1, 2)),
        )
        pixels = write_stack(tmp_path / "run", channels, version=1)

        with pytest.warns(UserWarning, match=r"common canvas \(5, 7\)"):
            result = macsima(tmp_path / "run")

        expected = np.zeros((2, 5, 7), dtype=np.uint16)
        expected[0, :4, :5] = pixels[0]
        expected[1, 1:, 2:] = pixels[1]
        np.testing.assert_array_equal(_image(result, "run_image").data.compute(), expected)

    def test_single_stack_is_global_micrometers(self, tmp_path: Path) -> None:
        write_stack(tmp_path / "run", V1_CHANNELS[:2], version=1, physical_size=("170", "nm"))
        result = macsima(tmp_path / "run")
        assert list(_frames(result, "run_image")) == ["global"]
        scale = _frames(result, "run_image")["global"]
        assert isinstance(scale, Scale)
        np.testing.assert_array_equal(scale.scale, [0.17, 0.17])

    def test_pyramid_and_chunks(self, tmp_path: Path) -> None:
        write_stack(tmp_path / "run", (ChannelSpec("CD3", 1, "APC", shape=(16, 20)),), version=1)

        result = macsima(tmp_path / "run", scale_factors=(2,), chunks=(1, 8, 8))

        element = result.images["run_image"]
        assert isinstance(element, DataTree)
        assert list(element.children) == ["scale0", "scale1"]
        assert _image(result, "run_image").data.chunks == ((1,), (8, 8), (8, 8, 4))

    def test_renamed_release_files_are_read_by_their_own_uuid(self, tmp_path: Path) -> None:
        pixels = write_channel(tmp_path / "run", V1_CHANNELS[0], version=1, index=0, stored_name="OMAP_CD3.ome.tif")

        result = macsima(tmp_path / "run")

        np.testing.assert_array_equal(_image(result, "run_image").data.compute(), pixels[np.newaxis])

    def test_skips_tiffs_without_ome_metadata(self, tmp_path: Path) -> None:
        write_stack(tmp_path / "run", V1_CHANNELS[:1], version=1)
        tifffile.imwrite(tmp_path / "run" / "preview.tif", np.zeros((3, 3), dtype=np.uint16), metadata=None)

        with pytest.warns(UserWarning, match=r"without OME metadata in stack 'run': \['preview.tif'\]"):
            result = macsima(tmp_path / "run")

        assert get_channel_names(result.images["run_image"]) == ["CD3"]

    @pytest.mark.parametrize("storage", ["h5ad", "zarr"])
    @pytest.mark.parametrize("version", [0, 1])
    def test_uint64_metadata_and_missing_roi_survive_storage(
        self, tmp_path: Path, storage: str, version: SchemaVersion
    ) -> None:
        values = [0, 2**53 + 1, 2**63 - 1, 2**63, 2**64 - 1]
        roi_key = "ROI ID" if version == 0 else "RoiId"
        channels = tuple(
            ChannelSpec(
                f"marker_{index}",
                value,
                "APC",
                roi=2**64 - 1,
                extra_annotations={roi_key: ""} if index == len(values) - 1 else {},
            )
            for index, value in enumerate(values)
        )
        pixels = write_stack(tmp_path / "run", channels, version=version)
        executed: list[object] = []
        with Callback(posttask=lambda *args: executed.append(args)):
            result = macsima(tmp_path / "run", include_cycle_in_channel_names=True)
        assert not executed
        table = result.tables["run_table"]
        if storage == "h5ad":
            table.write_h5ad(tmp_path / "out.h5ad", convert_strings_to_categoricals=False)
            restored = ad.read_h5ad(tmp_path / "out.h5ad")
        else:
            result.write(tmp_path / "out.zarr")
            restored = read_zarr(tmp_path / "out.zarr").tables["run_table"]

        for actual in (table, restored):
            assert actual.X is None
            assert actual.shape == (0, len(values))
            assert str(actual.var["cycle"].dtype) == "uint64"
            assert actual.var["cycle"].tolist() == values
            assert str(actual.var["ROI"].dtype) == "UInt64"
            assert actual.var["ROI"].iloc[:-1].tolist() == [2**64 - 1] * (len(values) - 1)
            assert pd.isna(actual.var["ROI"].iloc[-1])
            assert actual.var_names.tolist() == [f"R{value} marker_{index}" for index, value in enumerate(values)]
        np.testing.assert_array_equal(_image(result, "run_image").data.compute(), np.stack(pixels))

    @pytest.mark.skipif(
        not hasattr(os, "geteuid") or os.geteuid() == 0, reason="directory permissions do not restrict root"
    )
    @pytest.mark.parametrize("parsing_style", ["processed_single_folder", "processed_multiple_folders"])
    def test_unreadable_hidden_folder_is_not_entered(self, tmp_path: Path, parsing_style: ParsingStyle) -> None:
        stack = tmp_path / "root" / "run"
        pixels = write_stack(stack, V1_CHANNELS[:2], version=1)
        cache = stack / ".cache"
        cache.mkdir()
        cache.chmod(0o000)
        try:
            result = macsima(
                stack.parent if parsing_style == "processed_multiple_folders" else stack, parsing_style=parsing_style
            )
        finally:
            cache.chmod(0o755)

        np.testing.assert_array_equal(_image(result, "run_image").data.compute(), np.stack(pixels))

    @pytest.mark.parametrize("storage", ["h5ad", "zarr"])
    def test_writes_and_restores_the_table(self, tmp_path: Path, storage: str) -> None:
        write_stack(tmp_path / "run", V1_CHANNELS, version=1)
        result = macsima(tmp_path / "run")

        table = result.tables["run_table"]
        if storage == "h5ad":
            table.write_h5ad(tmp_path / "out.h5ad", convert_strings_to_categoricals=False)
            restored = ad.read_h5ad(tmp_path / "out.h5ad")
        else:
            result.write(tmp_path / "out.zarr")
            restored = read_zarr(tmp_path / "out.zarr").tables["run_table"]

        for actual in (table, restored):
            assert actual.shape == (0, len(V1_CHANNELS))
            assert actual.X is None
            assert not actual.obsm
            assert not actual.layers
            assert actual.raw is None
            assert not actual.uns
        original_var, restored_var = table.var, restored.var
        assert isinstance(original_var, pd.DataFrame)
        assert isinstance(restored_var, pd.DataFrame)
        pd.testing.assert_frame_equal(restored_var, original_var, check_index_type=False)
        if storage == "zarr":
            np.testing.assert_array_equal(
                _image(read_zarr(tmp_path / "out.zarr"), "run_image").data.compute(),
                _image(result, "run_image").data.compute(),
            )

    @pytest.mark.cli
    def test_cli_writes_a_store(self, tmp_path: Path, runner: CliRunner) -> None:
        write_stack(tmp_path / "run", V0_CHANNELS, version=0)

        outcome = runner.invoke(
            macsima_command,
            ["--input", str(tmp_path / "run"), "--output", str(tmp_path / "out.zarr"), "--scale-factors", "2"],
        )

        assert outcome.exit_code == 0, outcome.output
        assert list(read_zarr(tmp_path / "out.zarr").images) == ["run_image"]

    def test_pixels_require_source_files_after_construction(self, tmp_path: Path) -> None:
        write_stack(tmp_path / "run", V1_CHANNELS[:1], version=1)
        result = macsima(tmp_path / "run")
        shutil.rmtree(tmp_path / "run")

        with pytest.raises(FileNotFoundError):
            _image(result, "run_image").data.compute()


class TestMacsimaRejects:
    """Scientifically inconsistent or ambiguous inputs fail before pixel work."""

    @pytest.mark.parametrize(
        "channel",
        [
            pytest.param(replace(V1_CHANNELS[0], cycle=2**64), id="cycle"),
            pytest.param(replace(V1_CHANNELS[0], roi=2**64), id="roi"),
        ],
    )
    def test_integer_metadata_above_uint64_fails_with_artifact_context(
        self, tmp_path: Path, channel: ChannelSpec
    ) -> None:
        source = tmp_path / "run" / "channel.tif"
        write_channel(source.parent, channel, version=1, index=0, stored_name=source.name)
        executed: list[object] = []

        with Callback(posttask=lambda *args: executed.append(args)), pytest.raises(ReaderFormatError) as caught:
            macsima(source.parent)

        assert not executed
        assert caught.value.context.reader == "macsima"
        assert caught.value.context.artifact == "channel image"
        assert caught.value.context.detected_version == "v1.1"
        assert caught.value.path == source
        assert str(2**64) in caught.value.found

    def test_stacks_mixing_wells(self, tmp_path: Path) -> None:
        write_stack(tmp_path / "run" / "a", V1_CHANNELS[:2], version=1)
        other_well = tuple(replace(spec, well="D02") for spec in V1_CHANNELS[2:])
        write_stack(tmp_path / "run" / "b", other_well, version=1, first_index=10)

        with pytest.raises(ReaderFormatError, match="one well per stack"):
            macsima(tmp_path / "run")

    @pytest.mark.parametrize(
        ("nuclei_folder", "other_folder", "duplicate_name"),
        [
            pytest.param("a", "a_nuclei", "a_nuclei_image", id="exact-lower"),
            pytest.param("A", "A_nuclei", "A_nuclei_image", id="exact-upper"),
            pytest.param("a", "A_nuclei", "a_nuclei_image", id="casefold-parent-last"),
            pytest.param("A", "a_nuclei", "a_nuclei_image", id="casefold-parent-first"),
        ],
    )
    def test_generated_element_names_that_collide(
        self, tmp_path: Path, nuclei_folder: str, other_folder: str, duplicate_name: str
    ) -> None:
        nuclei = tuple(ChannelSpec("DAPI", cycle, "DAPI") for cycle in (1, 2, 3))
        write_stack(tmp_path / nuclei_folder, nuclei, version=1)
        write_stack(tmp_path / other_folder, V1_CHANNELS[:1], version=1)

        with pytest.raises(
            ReaderFormatError, match=f"generated element names .*'{duplicate_name}'.* collide ignoring case"
        ):
            macsima(tmp_path, parsing_style="processed_multiple_folders")

    def test_dangling_channel_symlink_fails_instead_of_dropping_the_channel(self, tmp_path: Path) -> None:
        write_stack(tmp_path / "run", V1_CHANNELS[:2], version=1)
        link = tmp_path / "run" / "C-002_CD279.tif"
        link.symlink_to(tmp_path / "annex" / "missing")

        with pytest.raises(FileNotFoundError, match="dangling symlink") as caught:
            macsima(tmp_path / "run")
        assert caught.value.filename == str(link)

    def test_folder_without_ome_channels(self, tmp_path: Path) -> None:
        (tmp_path / "run").mkdir()
        tifffile.imwrite(tmp_path / "run" / "preview.tif", np.zeros((3, 3), dtype=np.uint16), metadata=None)

        with (
            pytest.warns(UserWarning, match="without OME metadata"),
            pytest.raises(ReaderFormatError, match="without OME-TIFF channels"),
        ):
            macsima(tmp_path / "run")

    def test_folder_exclusion_in_single_folder_mode(self, tmp_path: Path) -> None:
        write_stack(tmp_path / "run", V1_CHANNELS[:1], version=1)

        with pytest.raises(ValueError, match="requires parsing_style='processed_multiple_folders'"):
            macsima(tmp_path / "run", exclude_folder_names=["x"])

    def test_options_are_validated_before_discovery(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="scale_factors"):
            macsima(tmp_path / "missing", scale_factors=(1,))
        with pytest.raises(TypeError, match="include_transformations"):
            macsima(tmp_path / "missing", include_transformations=False)  # pyrefly: ignore[unexpected-keyword] - Invalid runtime input.

    def test_options_are_validated_in_signature_order(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="parsing_style must be one of"):
            macsima(
                tmp_path / "missing",
                parsing_style="raw",  # pyrefly: ignore[bad-argument-type] - Invalid runtime input.
                exclude_cycles=(-1,),
                scale_factors=(1,),
                path_policy="loose",  # pyrefly: ignore[bad-argument-type] - Invalid runtime input.
            )
        with pytest.raises(ValueError, match="exclude_cycles"):
            macsima(
                tmp_path / "missing",
                exclude_cycles=(-1,),
                scale_factors=(1,),
                path_policy="loose",  # pyrefly: ignore[bad-argument-type] - Invalid runtime input.
            )
        with pytest.raises(ValueError, match="scale_factors"):
            macsima(
                tmp_path / "missing",
                scale_factors=(1,),
                path_policy="loose",  # pyrefly: ignore[bad-argument-type] - Invalid runtime input.
            )
        with pytest.raises(ValueError, match="path_policy must be 'strict' or 'relaxed'"):
            macsima(tmp_path / "missing", path_policy="loose")  # pyrefly: ignore[bad-argument-type] - Invalid runtime input.

    def test_removed_raw_style(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="parsing_style must be one of"):
            macsima(tmp_path, parsing_style="raw")  # pyrefly: ignore[bad-argument-type] - Removed legacy value.


class TestMacsimaPathPolicy:
    """Discovered folders and channel files follow the dataset root's symlink policy."""

    def test_in_root_links_keep_tied_channels_in_discovered_order(self, tmp_path: Path) -> None:
        first = ChannelSpec("CD3", 1, "APC", file_name="a.tif")
        second = ChannelSpec("CD3", 1, "PE", file_name="b.tif")
        pixels = np.stack(
            [
                write_channel(tmp_path, first, version=1, index=0, physical_size=("0.10003", "µm")),
                write_channel(tmp_path, second, version=1, index=1, physical_size=("100.03", "nm")),
            ]
        )
        expected = macsima(tmp_path)
        payloads = tmp_path / ".payloads"
        payloads.mkdir()
        for logical, target in (("a.tif", "z"), ("b.tif", "a")):
            source = tmp_path / logical
            source.symlink_to(source.rename(payloads / target))

        for policy in ("relaxed", "strict"):
            result = macsima(tmp_path, path_policy=policy)
            image = _image(result, f"{tmp_path.name}_image")
            transformation = get_transformation(image, "global")
            assert isinstance(transformation, Scale)
            np.testing.assert_array_equal(transformation.scale, [0.10003, 0.10003])
            assert image.coords["c"].to_numpy().tolist() == ["CD3 (1)", "CD3 (2)"]
            np.testing.assert_array_equal(image.data.compute(), pixels)
            assert_spatial_data_objects_are_identical(result, expected)

    def test_out_of_root_symlinks_require_the_relaxed_policy(
        self, tmp_path: Path, link_outside_root: Callable[[Path], Path]
    ) -> None:
        root = tmp_path / "root"
        write_stack(root / "first", V1_CHANNELS, version=1)
        write_stack(root / "second", V0_CHANNELS, version=0)
        expected = macsima(root, parsing_style="processed_multiple_folders")
        for channel in sorted((root / "first").glob("*.tif*")):
            link_outside_root(channel)

        with pytest.raises(ReaderFormatError, match="path_policy='relaxed'"):
            macsima(root, parsing_style="processed_multiple_folders")

        relaxed = macsima(root, parsing_style="processed_multiple_folders", path_policy="relaxed")
        assert_spatial_data_objects_are_identical(relaxed, expected)
