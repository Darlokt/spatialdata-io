"""Public MACSima selections, calibrated native pixels and persisted stores."""

from __future__ import annotations

import json
import re
import shutil
import struct
from typing import TYPE_CHECKING
from uuid import UUID

import numpy as np
import pytest
from dask.callbacks import Callback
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
    channel_ome_xml,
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
    from spatialdata import SpatialData

    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from tests.integration._docstrings import RunDocstring
    from tests.integration.readers.macsima._fixtures import Profile


def _landmark(result: SpatialData, key: str, frame: str = "global") -> None:
    check_grid(result.images[key], frame, first=(0.085, 0.085), spacing=(0.17, 0.17))


def _channels(result: SpatialData, key: str = "fullres_image") -> list[dict[str, JsonValue]]:
    image = json_object(result.attrs, "spatialdata_io", "elements", key)
    return json_records(image["channels"])


@pytest.mark.cli
@pytest.mark.parametrize("profile", ["MICS", "ScanType"])
def test_profile_defaults(tmp_path: Path, profile: Profile, runner: CliRunner) -> None:
    mics = profile == "MICS"
    root = tmp_path / "run"
    pixels = write_stack(root, MICS_CHANNELS if mics else SCAN_CHANNELS, profile=profile)
    result = macsima(root)
    assert list(result.images) == ["fullres_image"]
    assert not result.tables
    assert "macsima" not in result.attrs
    image = full_resolution(result.images["fullres_image"])
    assert image.dims == ("c", "y", "x")
    assert image.dtype == np.dtype(np.uint16)
    labels = ["CD15", "DAPI", "Bcl 2", "CD1c"] if mics else ["CD3", "DAPI", "CD279", "CD66b", "DAPI_background"]
    assert get_channel_names(image) == labels
    np.testing.assert_array_equal(image.data.compute(), np.stack(pixels))
    _landmark(result, "fullres_image")
    metadata = json_object(result.attrs, "spatialdata_io")
    assert metadata.get("format_version") == (None if mics else "v1.1")
    assert metadata["acquisitions"] == {
        "region_001": {
            "frame": "global",
            "units": "micrometer",
            "spacing_xy_um": [0.17, 0.17],
            "source": {
                "folder": "run",
                "profile": "MICS cycle type" if mics else "ScanType",
                "well": "C-1" if mics else "D01",
                "roi_id": "1",
            },
        },
    }
    assert json_object(metadata, "elements", "fullres_image")["acquisition_id"] == "region_001"
    channels = _channels(result)
    assert [c["name"] for c in channels] == labels
    assert channels[0] == {
        "name": labels[0],
        "marker": labels[0],
        "image_type": "stain",
        "fluorophore": "APC",
        "clone": "VIMC6" if mics else "REA1151",
        "exposure_ms": 2304.0 if mics else 1212.52,
        "source": {
            "cycle": "1",
            "scan": "AntigenCycle" if mics else "S",
            "file_uuid": f"urn:uuid:{UUID(int=1)}",
            "software": "v0.15.3" if mics else "1.1.1",
            "metadata_version": None if mics else "v1.1",
            "preprocessor": None,
            "preprocessor_version": None,
            "position_yx_px": None,
        },
    }
    output = tmp_path / "default.zarr"
    invoked = runner.invoke(cli, ["macsima", "-i", str(root), "-o", str(output)])
    assert invoked.exit_code == 0, invoked.output
    restored = read_zarr(output)
    assert restored.attrs == result.attrs
    assert not restored.tables
    assert list(restored.images) == ["fullres_image"]
    assert get_channel_names(restored.images["fullres_image"]) == labels


def test_nuclear_subset_keeps_all_matching_stains_and_registered_grid(tmp_path: Path) -> None:
    root = tmp_path / "run"
    specs = [
        ChannelSpec("DAPI", 3, "DAPI", file_name="a.tif"),
        ChannelSpec("CD3", 1, "APC", file_name="z.tif", extra_annotations={"MetadataVersion": " v1.2 "}),
        ChannelSpec("DAPI", 1, "DAPI"),
        ChannelSpec("DAPI", 2, "DAPI", scan="B"),
        ChannelSpec("DAPI", 2, "DAPI"),
        ChannelSpec("DAPI", 4, "DAPI", scan="AF"),
        ChannelSpec("CD3", 1, "PE", file_name="b.tif"),
    ]
    pixels = write_stack(root, specs)
    executed: list[object] = []
    with Callback(posttask=lambda *args: executed.append(args)):
        result = macsima(root, elements=("nuclei_image", "fullres_image"))
    assert not executed
    primary = macsima(root)
    expected = ["CD3 (1)", "CD3 (2)", "DAPI (1)", "DAPI (2)", "DAPI_background", "DAPI (3)", "DAPI (4)"]
    for current in (result, primary):
        assert "format_version" not in json_object(current.attrs, "spatialdata_io")
        assert not current.tables
        image = current.images["fullres_image"]
        assert get_channel_names(image) == expected
        np.testing.assert_array_equal(
            full_resolution(image).data.compute(), np.stack([pixels[i] for i in [6, 1, 2, 4, 3, 0, 5]])
        )
    full = _channels(result)
    assert full == _channels(primary)
    assert [c["name"] for c in full] == expected
    assert [c["marker"] for c in full] == ["CD3", "CD3"] + ["DAPI"] * 5
    assert [c["image_type"] for c in full] == ["stain"] * 4 + ["bleach", "stain", "autofluorescence"]
    assert [json_object(c, "source")["file_uuid"] for c in full] == [
        f"urn:uuid:{UUID(int=i)}" for i in [7, 2, 3, 5, 4, 1, 6]
    ]
    nuclear = _channels(result, "nuclei_image")
    assert nuclear == [full[i] for i in (2, 3, 5)]
    json_object(nuclear[0], "source")["cycle"] = "changed"
    assert json_object(full[2], "source")["cycle"] == "1"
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
    assert [json_object(c, "source")["metadata_version"] for c in _channels(reopened)] == ["v1.1", "v1.2", "v1.1"]
    _landmark(reopened, "nuclei_image")
    np.testing.assert_array_equal(full_resolution(reopened.images["nuclei_image"]).data.compute(), pixels[2][None])


@pytest.mark.parametrize(("profile", "code"), [("MICS", "NewType"), ("ScanType", "stain")])
def test_unknown_scan_codes_keep_vendor_text(tmp_path: Path, profile: Profile, code: str) -> None:
    key = "MICS cycle type" if profile == "MICS" else "ScanType"
    pixels = write_stack(
        tmp_path,
        [
            ChannelSpec("DAPI", 0, "DAPI", extra_annotations={key: code}),
            ChannelSpec("DAPI", 1, "DAPI", extra_annotations={key: "AF"}),
        ],
        profile=profile,
    )
    with pytest.warns(UserWarning, match=f"unknown scan code '{code}'") as warnings:
        result = macsima(tmp_path, elements="all")
    assert str(tmp_path) in str(warnings[0].message)
    if profile == "ScanType":
        assert "v1.1" in str(warnings[0].message)
    assert list(result.images) == ["fullres_image"]
    unknown, af = _channels(result)
    assert unknown["image_type"] is None
    assert json_object(unknown, "source")["scan"] == code
    assert af["image_type"] == "autofluorescence"
    np.testing.assert_array_equal(full_resolution(result.images["fullres_image"]).data.compute(), np.stack(pixels))
    assert get_channel_names(macsima(tmp_path, cycles=[1]).images["fullres_image"]) == ["DAPI"]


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
    # The same stain starts five rows lower when the first cycle participates in the grid.
    with pytest.warns(UserWarning, match="NewType"):
        alone = macsima(root, elements=("nuclei_image",))
    for data in before_and_after(alone, tmp_path / "alone.zarr"):
        _landmark(data, "nuclei_image")
        image = full_resolution(data.images["nuclei_image"])
        assert image.data[0, 2, 4].compute() == planes[0][2, 4]
        check_pixels(image, "global", [[4, 2]], [[0.765, 0.425]])
        (stain,) = _channels(data, "nuclei_image")
        assert "padding_yx" not in stain
        assert json_object(stain, "source")["position_yx_px"] == [3, -4]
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
    assert not restored.tables
    for key, pixels in (("fullres_image", expected), ("nuclei_image", expected[1:])):
        _landmark(restored, key)
        np.testing.assert_array_equal(full_resolution(restored.images[key]).data.compute(), pixels, strict=True)
    check_pixels(full_resolution(restored.images["nuclei_image"]), "global", [[4, 7]], [[0.765, 1.275]])
    full = _channels(restored)
    assert [c["padding_yx"] for c in full] == [[[0, 4], [3, 0]], [[5, 0], [0, 5]]]
    assert [json_object(c, "source")["position_yx_px"] for c in full] == [[-2, -1], [3, -4]]
    assert full[0]["image_type"] is None
    assert json_object(full[0], "source")["scan"] == "NewType"
    assert _channels(restored, "nuclei_image") == [full[1]]


def test_only_emitted_planes_require_spacing(tmp_path: Path) -> None:
    xml = re.sub(r' PhysicalSize[XY](?:Unit)?="[^"]+"', "", scan_xml())
    write_xml(tmp_path / "0.tif", xml)
    write_xml(tmp_path / "1.tif", scan_xml(1), 1)
    with pytest.raises(ReaderFormatError, match="physical pixel"):
        macsima(tmp_path)
    result = macsima(tmp_path, elements=["nuclei_image"])
    _landmark(result, "nuclei_image")
    np.testing.assert_array_equal(
        full_resolution(result.images["nuclei_image"]).data.compute(), channel_pixels(SCAN_CHANNELS[1], 1)[None]
    )


@pytest.mark.parametrize(
    ("old", "new", "field"),
    [("1212.52", "invalid", "exposure"), ('K="Clone">REA1151', 'K="Clone">other', "Clone")],
)
def test_only_emitted_planes_require_valid_channel_annotations(tmp_path: Path, old: str, new: str, field: str) -> None:
    write_xml(tmp_path / "0.tif", scan_xml().replace(old, new, 1).replace("v1.1", "v2"))
    write_xml(tmp_path / "1.tif", scan_xml(1), 1)
    with pytest.raises(ReaderFormatError, match=field) as error:
        macsima(tmp_path, elements=["fullres_image"])
    assert any("0.tif" in note and "v2" in note for note in error.value.__notes__)
    result = macsima(tmp_path, elements=["nuclei_image"])
    assert json_object(result.attrs, "spatialdata_io")["format_version"] == "v1.1"
    assert get_channel_names(result.images["nuclei_image"]) == ["DAPI"]


def test_deferred_pixel_error(tmp_path: Path) -> None:
    path = tmp_path / "0.tif"
    write_xml(path, scan_xml())
    image = macsima(tmp_path)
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
    with pytest.warns(UserWarning, match=r"unfamiliar.*v4"):
        result = macsima(tmp_path, layout="multiple_regions", regions=regions)
    assert regions == ["b", "a"]
    assert set(result.coordinate_systems) == {"region_001", "region_002"}
    for data in before_and_after(result, tmp_path / "regions.zarr"):
        metadata = json_object(data.attrs, "spatialdata_io")
        assert "format_version" not in metadata
        for frame, folder in (("region_001", "a"), ("region_002", "b")):
            key = f"{frame}_fullres_image"
            _landmark(data, key, frame)
            assert json_object(metadata, "elements", key)["acquisition_id"] == frame
            acquisition = json_object(metadata, "acquisitions", frame)
            assert acquisition["frame"] == frame
            assert json_object(acquisition, "source")["folder"] == folder
        second = json_object(_channels(data, "region_002_fullres_image")[0], "source")
        assert second["software"] == "v8.2"
        assert second["metadata_version"] == "v4"
    with pytest.raises(ReaderFormatError, match="profile"):
        macsima(tmp_path)


def test_processing_pairs_and_missing_declarations(tmp_path: Path) -> None:
    root = tmp_path / "run"
    first = ChannelSpec(
        "CD3",
        1,
        "APC",
        well="",
        exposure_ms="0",
        software_version="v8",
        extra_annotations={"RoiId": "", "Preprocessor": "Z", "PreprocessorVersion": "1"},
    )
    second = ChannelSpec(
        "DAPI",
        2,
        "",
        exposure_ms="",
        software_version="v1",
        offset=(0, 0),
        roi=0,
        extra_annotations={"MetadataVersion": "", "Preprocessor": "A", "PreprocessorVersion": "9"},
    )
    write_channel(root, first, index=0)
    # Inspect the complete declarations first, opposite to the final channel order.
    xml = channel_ome_xml(second, file_name="0.tif", index=1)
    xml = re.sub(r' UUID="[^"]+"', "", xml)
    write_xml(root / "0.tif", re.sub(r"<TiffData .*?</TiffData>", "<TiffData/>", xml), 1)
    with pytest.warns(UserWarning, match="missing plane positions"):
        result = macsima(root)
    for data in before_and_after(result, tmp_path / "metadata.zarr"):
        metadata = json_object(data.attrs, "spatialdata_io")
        assert "format_version" not in metadata
        region = json_object(metadata, "acquisitions", "region_001", "source")
        assert region == {"folder": "run", "profile": "ScanType"}
        cd3, dapi = _channels(data)
        assert cd3["exposure_ms"] == 0.0
        assert dapi["exposure_ms"] is None
        assert dapi["fluorophore"] is None
        assert dapi["clone"] is None
        assert json_object(cd3, "source") == {
            "cycle": "1",
            "scan": "S",
            "file_uuid": f"urn:uuid:{UUID(int=1)}",
            "software": "v8",
            "metadata_version": "v1.1",
            "preprocessor": "Z",
            "preprocessor_version": "1",
            "position_yx_px": None,
            "well": None,
            "roi_id": None,
        }
        assert json_object(dapi, "source") == {
            "cycle": "2",
            "scan": "S",
            "file_uuid": None,
            "software": "v1",
            "metadata_version": None,
            "preprocessor": "A",
            "preprocessor_version": "9",
            "position_yx_px": [0, 0],
            "well": "D01",
            "roi_id": "0",
        }
    filtered = macsima(root, cycles=[2], elements=["nuclei_image"])
    assert _channels(filtered, "nuclei_image") == [_channels(result)[1]]
    assert json_object(filtered.attrs, "spatialdata_io", "acquisitions", "region_001", "source") == {
        "folder": "run",
        "profile": "ScanType",
    }


def test_wide_ids_and_missing_values_survive_writing(tmp_path: Path) -> None:
    values = [0, 2**53 + 1, 2**63 - 1, 2**63, 2**64 - 1]
    root = tmp_path / "run"
    for folder, roi in (("A", 0), ("B", 2**53 + 1), ("C", 2**64 - 1)):
        specs = [
            ChannelSpec("CD3", cycle, "APC", roi=roi, extra_annotations={"Cycle": f"00{cycle}"})
            for cycle in reversed(values)
        ]
        write_stack(root / folder, specs)
    result = macsima(root, layout="multiple_regions", channel_names="cycle_marker", cycles=values)
    for data in before_and_after(result, tmp_path / "out.zarr"):
        # Simulate a JSON consumer whose only numeric type is binary64.
        metadata = json.loads(json.dumps(data.attrs["spatialdata_io"], allow_nan=False), parse_int=float)
        for frame, roi_id in (
            ("region_001", "0"),
            ("region_002", "9007199254740993"),
            ("region_003", "18446744073709551615"),
        ):
            assert metadata["acquisitions"][frame]["source"]["roi_id"] == roi_id
            key = f"{frame}_fullres_image"
            channels = metadata["elements"][key]["channels"]
            assert [c["source"]["cycle"] for c in channels] == [str(n) for n in values]
            assert get_channel_names(data.images[key]) == [f"R{n} CD3" for n in values]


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
        elements=("fullres_image",),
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
    expected = full_resolution(result.images[key]).data.compute()
    np.testing.assert_array_equal(expected, np.stack(pixels[:2]))
    shutil.rmtree(root)
    restored = read_zarr(task / "selected.zarr")
    assert restored.attrs == result.attrs
    assert list(restored.images) == [key]
    assert not restored.tables
    assert restored.coordinate_systems == ["region_002"]
    _landmark(restored, key, "region_002")
    assert get_channel_names(restored.images[key]) == ["R1 CD3", "R1 DAPI"]
    np.testing.assert_array_equal(full_resolution(restored.images[key]).data.compute(), expected)
    channels = _channels(restored, key)
    assert [c["marker"] for c in channels] == ["CD3", "DAPI"]
    assert [c["exposure_ms"] for c in channels] == [1212.52, 51]
    assert list(json_object(restored.attrs, "spatialdata_io", "acquisitions")) == ["region_002"]


@pytest.mark.cli
@pytest.mark.parametrize(
    ("args", "diagnostic"),
    [
        (["--cycles", "22"], "cycles"),
        (["--elements", "nuclei_image"], "nuclei_marker"),
        (["--elements", "fullres_image", "--elements", "fullres_image"], "distinct"),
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
    expected = macsima(root, elements=("fullres_image", "nuclei_image"))
    check_all_products("macsima", root, tmp_path / "available.zarr", expected, format_version="v1.1")


def test_all_only_selects_available_nuclear_stains(tmp_path: Path) -> None:
    write_stack(tmp_path, SCAN_CHANNELS)
    result = macsima(tmp_path, elements="all", cycles=(2,))
    assert list(result.images) == ["fullres_image"]
    assert not result.tables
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


def test_all_resolves_nuclear_products_per_region(tmp_path: Path) -> None:
    write_stack(tmp_path / "A", SCAN_CHANNELS[:1])
    write_stack(tmp_path / "B", SCAN_CHANNELS[:2])
    result = macsima(tmp_path, elements="all", layout="multiple_regions")
    assert list(result.images) == ["region_001_fullres_image", "region_002_fullres_image", "region_002_nuclei_image"]
    assert not result.tables
    assert list(json_object(result.attrs, "spatialdata_io", "elements")) == list(result.images)
    cd3 = macsima(tmp_path, elements=["nuclei_image"], layout="multiple_regions", nuclei_marker="CD3")
    assert list(cd3.images) == ["region_001_nuclei_image", "region_002_nuclei_image"]
    for image in cd3.images.values():
        assert get_channel_names(image) == ["CD3"]
    with pytest.raises(ValueError, match="nuclei_marker"):
        macsima(tmp_path, elements=["nuclei_image"], layout="multiple_regions")
    with pytest.raises(ValueError, match="nuclei_marker"):
        macsima(tmp_path, elements="all", layout="multiple_regions", nuclei_marker="DAPI")
