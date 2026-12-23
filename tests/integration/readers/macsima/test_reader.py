"""Public MACSima selections, calibrated native pixels and persisted stores."""

from __future__ import annotations

import re
import shutil
import struct
from typing import TYPE_CHECKING
from uuid import UUID

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from spatialdata import read_zarr
from spatialdata.models import get_channel_names

from spatialdata_io import macsima
from spatialdata_io._cli import cli
from spatialdata_io.readers._utils.errors import ReaderFormatError
from tests._assertions import json_object, json_records
from tests.integration._coordinates import before_and_after, check_grid, check_pixels
from tests.integration._elements import check_all_products
from tests.integration.readers.macsima._fixtures import (
    MICS_CHANNELS,
    SCAN_CHANNELS,
    ChannelSpec,
    channel_pixels,
    full_resolution,
    scan_xml,
    write_channel,
    write_stack,
    write_xml,
)

if TYPE_CHECKING:
    from pathlib import Path

    from click.testing import CliRunner
    from pytest_mock import MockerFixture
    from spatialdata import SpatialData

    from tests.integration._docstrings import RunDocstring
    from tests.integration.readers.macsima._fixtures import Profile


def _landmark(result: SpatialData, key: str, frame: str = "global") -> None:
    check_grid(result.images[key], frame, first=(0.085, 0.085), spacing=(0.17, 0.17))


@pytest.mark.parametrize("profile", ["MICS", "ScanType"])
def test_profile_defaults(tmp_path: Path, profile: Profile) -> None:
    mics = profile == "MICS"
    pixels = write_stack(tmp_path, MICS_CHANNELS if mics else SCAN_CHANNELS, profile=profile)
    result = macsima(tmp_path)
    assert list(result.images) == ["fullres_image"]
    assert list(result.tables) == ["channel_table"]
    image = full_resolution(result.images["fullres_image"])
    assert image.dims == ("c", "y", "x")
    assert image.dtype == np.dtype(np.uint16)
    labels = ["CD15", "DAPI", "Bcl 2", "CD1c"] if mics else ["CD3", "DAPI", "CD279", "CD66b", "DAPI_background"]
    assert get_channel_names(image) == labels
    np.testing.assert_array_equal(image.data.compute(), np.stack(pixels))
    _landmark(result, "fullres_image")
    table = result.tables["channel_table"]
    assert table.X is None
    assert table.n_obs == 0
    assert "spatialdata_attrs" not in table.uns
    assert table.var_names.tolist() == labels
    assert table.var["cycle"].tolist() == ([1, 1, 2, 2] if mics else [1, 1, 2, 4, 15])
    assert table.var["exposure_ms"].tolist() == ([2304, 40, 96, 144] if mics else [1212.52, 51, 322.12, 856.68, 51])
    assert table.var["fluorophore"].tolist() == (
        ["APC", "DAPI", "FITC", "PE"] if mics else ["APC", "DAPI", "PE", "FITC", "DAPI"]
    )
    assert table.var["clone"].isna().tolist() == (
        [False, True, False, False] if mics else [False, True, False, False, True]
    )
    assert table.var["well"].tolist() == (["C-1"] * 4 if mics else ["D01"] * 5)
    assert table.var["roi_id"].tolist() == [1] * len(labels)
    assert json_object(result.attrs, "spatialdata_io").get("format_version") == (None if mics else "v1.1")


def test_nuclear_subset_keeps_all_stains_and_registered_grid(tmp_path: Path) -> None:
    root = tmp_path / "run"
    specs = [
        ChannelSpec("DAPI", 3, "DAPI", file_name="a.tif"),
        ChannelSpec("CD3", 1, "APC", file_name="z.tif", extra_annotations={"MetadataVersion": " v2 "}),
        ChannelSpec("DAPI", 1, "DAPI"),
        ChannelSpec("DAPI", 2, "DAPI", scan="B"),
        ChannelSpec("DAPI", 2, "DAPI"),
        ChannelSpec("DAPI", 4, "DAPI", scan="AF"),
        ChannelSpec("CD3", 1, "PE", file_name="b.tif"),
    ]
    pixels = write_stack(root, specs)
    result = macsima(root, elements=("nuclei_channel_table", "nuclei_image", "channel_table", "fullres_image"))
    primary = macsima(root)
    expected = ["CD3 (1)", "CD3 (2)", "DAPI (1)", "DAPI (2)", "DAPI_background", "DAPI (3)", "DAPI (4)"]
    for current in (result, primary):
        assert "format_version" not in json_object(current.attrs, "spatialdata_io")
        assert json_object(current.attrs, "macsima", "regions", "region_001")["format_versions"] == ["v1.1", "v2"]
        image = current.images["fullres_image"]
        assert get_channel_names(image) == expected
        np.testing.assert_array_equal(
            full_resolution(image).data.compute(), np.stack([pixels[i] for i in [6, 1, 2, 4, 3, 0, 5]])
        )
        assert current.tables["channel_table"].var_names.tolist() == expected
    var = result.tables["channel_table"].var
    assert isinstance(var, pd.DataFrame)
    expected_var = primary.tables["channel_table"].var
    assert isinstance(expected_var, pd.DataFrame)
    pd.testing.assert_frame_equal(var, expected_var)
    assert var["image_type"].tolist() == ["stain"] * 4 + ["bleach", "stain", "autofluorescence"]
    nuclear = result.tables["nuclei_channel_table"].var
    assert isinstance(nuclear, pd.DataFrame)
    pd.testing.assert_frame_equal(nuclear, var.iloc[[2, 3, 5]])
    nuclear.loc["DAPI (1)", "marker"] = "changed"
    assert var.loc["DAPI (1)", "marker"] == "DAPI"
    alone = macsima(root, elements=["nuclei_image"])
    assert json_object(alone.attrs, "spatialdata_io")["format_version"] == "v1.1"
    assert not alone.tables
    assert list(alone.images) == ["nuclei_image"]
    for chosen in (result, alone):
        assert get_channel_names(chosen.images["nuclei_image"]) == ["DAPI (1)", "DAPI (2)", "DAPI (3)"]
        np.testing.assert_array_equal(
            full_resolution(chosen.images["nuclei_image"]).data.compute(), np.stack([pixels[2], pixels[4], pixels[0]])
        )
        _landmark(chosen, "nuclei_image")
    filtered = macsima(root, elements=["nuclei_image", "fullres_image"], cycles=[1])
    filtered.write(tmp_path / "filtered.zarr")
    shutil.rmtree(root)
    reopened = read_zarr(tmp_path / "filtered.zarr")
    assert "format_version" not in json_object(reopened.attrs, "spatialdata_io")
    assert json_object(reopened.attrs, "macsima", "regions", "region_001")["format_versions"] == ["v1.1", "v2"]
    _landmark(reopened, "nuclei_image")
    np.testing.assert_array_equal(full_resolution(reopened.images["nuclei_image"]).data.compute(), pixels[2][None])


@pytest.mark.parametrize(("profile", "code"), [("MICS", "NewType"), ("ScanType", "stain")])
def test_unknown_acquisitions_keep_vendor_text(tmp_path: Path, profile: Profile, code: str) -> None:
    key = "MICS cycle type" if profile == "MICS" else "ScanType"
    pixels = write_stack(
        tmp_path,
        [
            ChannelSpec("DAPI", 0, "DAPI", extra_annotations={key: code}),
            ChannelSpec("DAPI", 1, "DAPI", extra_annotations={key: "AF"}),
        ],
        profile=profile,
    )
    with pytest.warns(UserWarning, match=f"unknown image type '{code}'") as warnings:
        result = macsima(tmp_path, elements="all")
    assert str(tmp_path) in str(warnings[0].message)
    if profile == "ScanType":
        assert "v1.1" in str(warnings[0].message)
    assert list(result.images) == ["fullres_image"]
    assert list(result.tables) == ["channel_table"]
    assert result.tables["channel_table"].var["image_type"].tolist() == [code, "autofluorescence"]
    np.testing.assert_array_equal(full_resolution(result.images["fullres_image"]).data.compute(), np.stack(pixels))
    assert macsima(tmp_path, cycles=[1]).tables["channel_table"].var_names.tolist() == ["DAPI"]


@pytest.mark.cli
def test_padded_products_round_trip(tmp_path: Path, runner: CliRunner) -> None:
    root = tmp_path / "run"
    output = tmp_path / "run.zarr"
    planes = write_stack(
        root,
        [
            ChannelSpec("DAPI", 2, "DAPI", shape=(9, 12), offset=(3, -4)),
            ChannelSpec("DAPI", 1, "PE", shape=(10, 14), offset=(-2, -1), extra_annotations={"ScanType": "NewType"}),
        ],
    )
    # The cycle 2 stain starts five rows lower when cycle 1 participates in the bounding box.
    for cycles, row, y_um in (([2], 2, 0.425), ([1, 2], 7, 1.275)):
        selected = macsima(root, elements=("fullres_image",), cycles=cycles)
        for data in before_and_after(selected, tmp_path / f"cycles-{len(cycles)}.zarr"):
            _landmark(data, "fullres_image")
            image = full_resolution(data.images["fullres_image"])
            assert image.data[-1, row, 4].compute() == planes[0][2, 4]
            check_pixels(image, "global", [[4, row]], [[0.765, y_um]])
    with pytest.warns(UserWarning, match="zero-padding|NewType") as warnings:
        invoked = runner.invoke(cli, ["macsima", "-i", str(root), "-o", str(output), "--elements", "all"])
    assert invoked.exit_code == 0, invoked.output
    assert any("zero-padding" in str(w.message) for w in warnings)
    assert any("NewType" in str(w.message) for w in warnings)
    shutil.rmtree(root)
    restored = read_zarr(output)
    expected = np.zeros((2, 14, 17), dtype=np.uint16)
    expected[0, :10, 3:] = planes[1]
    expected[1, 5:, :12] = planes[0]
    products = json_object(restored.attrs, "macsima", "regions", "region_001", "products")
    for key, pixels in (("fullres_image", expected), ("nuclei_image", expected[1:])):
        _landmark(restored, key)
        np.testing.assert_array_equal(full_resolution(restored.images[key]).data.compute(), pixels, strict=True)
    full = json_records(json_object(products, "fullres_image")["channels"])
    assert [c["padding_yx"] for c in full] == [[[0, 4], [3, 0]], [[5, 0], [0, 5]]]
    assert full[0]["unrecognized_image_type"] == "NewType"
    assert json_object(products, "nuclei_image")["channels"] == [full[1]]
    assert "padding_yx" not in json_records(json_object(products, "channel_table")["channels"])[0]
    assert restored.tables["channel_table"].var["image_type"].tolist() == ["NewType", "stain"]
    assert restored.tables["nuclei_channel_table"].var_names.tolist() == ["DAPI (2)"]


def test_table_only_has_no_image_graph(tmp_path: Path, mocker: MockerFixture) -> None:
    write_xml(tmp_path / "0.tif", _without_spacing(scan_xml()))
    read = mocker.patch("spatialdata_io.readers.macsima._images.read_tiff")
    result = macsima(tmp_path, elements=["nuclei_channel_table"], nuclei_marker="CD3")
    assert list(result.tables) == ["nuclei_channel_table"]
    assert not result.images
    assert not result.coordinate_systems
    assert result.tables["nuclei_channel_table"].var_names.tolist() == ["CD3"]
    read.assert_not_called()


def _without_spacing(xml: str) -> str:
    return re.sub(r' PhysicalSize[XY](?:Unit)?="[^"]+"', "", xml)


def test_crossed_image_and_table_dependencies(tmp_path: Path) -> None:
    root = tmp_path / "run"
    root.mkdir()
    xml = re.sub(r' UUID="[^"]+"', "", _without_spacing(scan_xml()))
    write_xml(root / "0.tif", re.sub(r"<TiffData .*?</TiffData>", "<TiffData/>", xml))
    write_xml(root / "1.tif", scan_xml(1), 1)
    write_xml(root / "2.tif", scan_xml(2).replace("v1.1", "v2").replace("322.12", "invalid"), 2)
    result = macsima(root, elements=["channel_table", "nuclei_image"], cycles=[1])
    with pytest.raises(ReaderFormatError, match="physical pixel"):
        macsima(root, cycles=[1])
    result.write(tmp_path / "out.zarr")
    shutil.rmtree(root)
    restored = read_zarr(tmp_path / "out.zarr")
    assert list(restored.images) == ["nuclei_image"]
    assert list(restored.tables) == ["channel_table"]
    np.testing.assert_array_equal(
        full_resolution(restored.images["nuclei_image"]).data.compute(), channel_pixels(SCAN_CHANNELS[1], 1)[None]
    )
    assert restored.tables["channel_table"].var_names.tolist() == ["CD3", "DAPI"]
    assert json_object(restored.attrs, "spatialdata_io")["format_version"] == "v1.1"
    metadata = json_object(restored.attrs, "macsima", "regions", "region_001")
    assert metadata["format_versions"] == ["v1.1"]
    assert metadata["frame"] == "global"
    assert metadata["unit"] == "µm"
    dapi = {"name": "DAPI", "file_uuid": f"urn:uuid:{UUID(int=2)}"}
    assert metadata["products"] == {
        "channel_table": {"channels": [{"name": "CD3", "file_uuid": None}, dapi]},
        "nuclei_image": {"channels": [dapi]},
    }


def test_image_only_defers_pixels_and_ignores_exposure(tmp_path: Path) -> None:
    path = tmp_path / "0.tif"
    write_xml(path, scan_xml().replace("1212.52", "invalid"))
    with pytest.raises(ReaderFormatError, match="exposure"):
        macsima(tmp_path)
    image = macsima(tmp_path, elements=["fullres_image"])
    assert not image.tables
    assert list(image.images) == ["fullres_image"]
    path.unlink()
    with pytest.raises(FileNotFoundError) as caught:
        full_resolution(image.images["fullres_image"]).data.compute()
    assert caught.value.filename == str(path)
    assert any("macsima" in note and "v1.1" in note for note in caught.value.__notes__)


def test_independent_regions_and_releases(tmp_path: Path) -> None:
    write_stack(tmp_path / "a", MICS_CHANNELS[:1], profile="MICS")
    write_channel(
        tmp_path / "b",
        ChannelSpec("CD3", 1, "APC", software_version="v8.2", extra_annotations={"MetadataVersion": "v4"}),
        index=1,
    )
    regions = ["b", "a"]
    result = macsima(tmp_path, layout="multiple_regions", regions=regions)
    assert regions == ["b", "a"]
    assert set(result.coordinate_systems) == {"region_001", "region_002"}
    for data in before_and_after(result, tmp_path / "regions.zarr"):
        for frame in ("region_001", "region_002"):
            _landmark(data, f"{frame}_fullres_image", frame)
    assert "format_version" not in json_object(result.attrs, "spatialdata_io")
    assert json_object(result.attrs, "macsima", "regions", "region_001")["format_versions"] == []
    second = json_object(result.attrs, "macsima", "regions", "region_002")
    assert second["software_versions"] == ["v8.2"]
    assert second["format_versions"] == ["v4"]
    with pytest.raises(ReaderFormatError, match="profile"):
        macsima(tmp_path)


def test_wide_ids_and_missing_values_survive_writing(tmp_path: Path) -> None:
    values = [0, 2**53 + 1, 2**63 - 1, 2**63, 2**64 - 1]
    specs = [
        ChannelSpec("CD3", cycle, "APC", roi=2**64 - 1, extra_annotations={"RoiId": ""} if i == 0 else {})
        for i, cycle in enumerate(values)
    ]
    write_stack(tmp_path / "run", specs)
    result = macsima(tmp_path / "run", channel_names="cycle_marker")
    table = result.tables["channel_table"]
    table.write_h5ad(tmp_path / "out.h5ad", convert_strings_to_categoricals=False)
    restored = ad.read_h5ad(tmp_path / "out.h5ad")
    assert isinstance(table.var, pd.DataFrame)
    expected_var = restored.var
    assert isinstance(expected_var, pd.DataFrame)
    pd.testing.assert_frame_equal(table.var, expected_var)
    result.write(tmp_path / "out.zarr")
    for actual in (table, restored, read_zarr(tmp_path / "out.zarr").tables["channel_table"]):
        assert actual.X is None
        assert actual.shape == (0, len(values))
        assert actual.var_names.tolist() == [f"R{n} CD3" for n in values]
        assert actual.var["cycle"].tolist() == values
        assert str(actual.var["roi_id"].dtype) == "UInt64"
        assert pd.isna(actual.var["roi_id"].iloc[0])
        assert actual.var["roi_id"].iloc[1:].tolist() == [2**64 - 1] * 4


@pytest.mark.cli
def test_staged_selection_matches_python(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runner: CliRunner) -> None:
    root = tmp_path / "source"
    (root / "A").mkdir(parents=True)
    (root / "A" / "broken.tif").write_bytes(b"broken")
    pixels = write_stack(root / "B", [SCAN_CHANNELS[0], SCAN_CHANNELS[1], SCAN_CHANNELS[-1]])
    task = tmp_path / "task"
    task.mkdir()
    (task / "experiment").symlink_to(root, target_is_directory=True)
    monkeypatch.chdir(task)
    result = macsima(
        "experiment",
        elements=("fullres_image", "channel_table"),
        layout="multiple_regions",
        regions=("B",),
        cycles=(1,),
        channel_names="cycle_marker",
        scale_factors=(),
    )
    args = [
        "macsima",
        "-i",
        "experiment",
        "-o",
        "selected.zarr",
        "--elements",
        "fullres_image",
        "--elements",
        "channel_table",
        "--layout",
        "multiple_regions",
        "--regions",
        "B",
        "--cycles",
        "1",
        "--channel-names",
        "cycle_marker",
        "--scale-factors",
        "none",
    ]
    invoked = runner.invoke(cli, args)
    assert invoked.exit_code == 0, invoked.output
    key = "region_002_fullres_image"
    table_key = "region_002_channel_table"
    expected = full_resolution(result.images[key]).data.compute()
    np.testing.assert_array_equal(expected, np.stack(pixels[:2]))
    shutil.rmtree(root)
    restored = read_zarr(task / "selected.zarr")
    assert restored.attrs["macsima"] == result.attrs["macsima"]
    assert list(restored.images) == [key]
    assert list(restored.tables) == [table_key]
    assert restored.coordinate_systems == ["region_002"]
    _landmark(restored, key, "region_002")
    assert get_channel_names(restored.images[key]) == ["R1 CD3", "R1 DAPI"]
    np.testing.assert_array_equal(full_resolution(restored.images[key]).data.compute(), expected)
    table = restored.tables[table_key]
    assert table.var_names.tolist() == ["R1 CD3", "R1 DAPI"]
    assert table.var["exposure_ms"].tolist() == [1212.52, 51]
    assert "spatialdata_attrs" not in table.uns
    assert isinstance(table.var, pd.DataFrame)
    expected_var = result.tables[table_key].var
    assert isinstance(expected_var, pd.DataFrame)
    pd.testing.assert_frame_equal(table.var, expected_var, check_dtype=False, check_categorical=False)


@pytest.mark.cli
def test_table_only_conversion(tmp_path: Path, runner: CliRunner) -> None:
    write_xml(tmp_path / "0.tif", _without_spacing(scan_xml()))
    output = tmp_path / "table.zarr"
    invoked = runner.invoke(cli, ["macsima", "-i", str(tmp_path), "-o", str(output), "--elements", "channel_table"])
    assert invoked.exit_code == 0, invoked.output
    result = read_zarr(output)
    assert not result.images
    assert not result.coordinate_systems
    assert list(result.tables) == ["channel_table"]
    assert result.tables["channel_table"].var_names.tolist() == ["CD3"]
    region = json_object(result.attrs, "macsima", "regions", "region_001")
    assert "frame" not in region
    assert "unit" not in region
    assert list(json_object(region, "products")) == ["channel_table"]


@pytest.mark.cli
@pytest.mark.parametrize(
    ("args", "diagnostic"),
    [
        (["--cycles", "22"], "cycles"),
        (["--elements", "nuclei_image"], "nuclei_marker"),
        (["--elements", "channel_table", "--elements", "channel_table"], "distinct"),
    ],
)
def test_command_rejects_missing_or_duplicate_products(
    tmp_path: Path, runner: CliRunner, args: list[str], diagnostic: str
) -> None:
    write_stack(tmp_path, SCAN_CHANNELS[:1])
    destination = tmp_path / "out.zarr"
    invoked = runner.invoke(cli, ["macsima", "-i", str(tmp_path), "-o", str(destination), *args])
    assert invoked.exit_code != 0
    assert not destination.exists()
    assert diagnostic in invoked.output + str(invoked.exception)


def test_all_available_products(tmp_path: Path) -> None:
    root = tmp_path / "input"
    root.mkdir()
    write_stack(root, SCAN_CHANNELS)
    expected = macsima(root, elements=("fullres_image", "channel_table", "nuclei_image", "nuclei_channel_table"))
    check_all_products("macsima", root, tmp_path / "available.zarr", expected, format_version="v1.1")


def test_all_only_selects_available_nuclear_stains(tmp_path: Path) -> None:
    write_stack(tmp_path, SCAN_CHANNELS)
    result = macsima(tmp_path, elements="all", cycles=(2,))
    assert list(result.images) == ["fullres_image"]
    assert list(result.tables) == ["channel_table"]
    with pytest.raises(ValueError, match="nuclei_marker"):
        macsima(tmp_path, elements="all", cycles=(2,), nuclei_marker="DAPI")


def test_docstring_macsima(tmp_path: Path, run_docstring: RunDocstring) -> None:
    for folder in ("A", "B"):
        write_stack(tmp_path / "experiment" / folder, SCAN_CHANNELS)
    run_docstring(macsima)


def test_truncated_tiff_has_reader_context(tmp_path: Path) -> None:
    write_stack(tmp_path, [SCAN_CHANNELS[0]])
    path = tmp_path / "truncated.tif"
    path.write_bytes(b"II*\x00")
    with pytest.raises(struct.error) as error:
        macsima(tmp_path)
    assert any("macsima" in note and str(path) in note for note in error.value.__notes__)


def test_full_image_and_nuclear_table_read_only_required_annotations(tmp_path: Path) -> None:
    write_xml(tmp_path / "0.tif", scan_xml().replace("1212.52", "invalid").replace("v1.1", "v2"))
    write_xml(tmp_path / "1.tif", scan_xml(1), 1)
    result = macsima(tmp_path, elements=("nuclei_channel_table", "fullres_image"))
    assert get_channel_names(result.images["fullres_image"]) == ["CD3", "DAPI"]
    assert result.tables["nuclei_channel_table"].var_names.tolist() == ["DAPI"]
    assert "format_version" not in json_object(result.attrs, "spatialdata_io")
    region = json_object(result.attrs, "macsima", "regions", "region_001")
    assert region["format_versions"] == ["v1.1", "v2"]
    assert list(json_object(region, "products")) == ["fullres_image", "nuclei_channel_table"]


def test_all_resolves_nuclear_products_per_region(tmp_path: Path) -> None:
    write_stack(tmp_path / "A", SCAN_CHANNELS[:1])
    write_stack(tmp_path / "B", SCAN_CHANNELS[:2])
    result = macsima(tmp_path, elements="all", layout="multiple_regions")
    assert list(result.images) == ["region_001_fullres_image", "region_002_fullres_image", "region_002_nuclei_image"]
    assert list(result.tables) == [
        "region_001_channel_table",
        "region_002_channel_table",
        "region_002_nuclei_channel_table",
    ]
    with pytest.raises(ValueError, match="nuclei_marker"):
        macsima(tmp_path, elements="all", layout="multiple_regions", nuclei_marker="DAPI")
