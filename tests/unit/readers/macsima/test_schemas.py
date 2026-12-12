"""MACSiQView source vocabularies and the channel-table contract."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers.macsima._schemas import exposure_ms, identifier, normalize_image_type

if TYPE_CHECKING:
    from spatialdata_io.readers.macsima._schemas import AcquisitionProfile

_CONTEXT = ReaderErrorContext("macsima", "channel image", detected_version="v1.1")
_PATH = Path("channel.tif")


class TestNormalizeImageType:
    """Each acquisition profile has its own vocabulary."""

    @pytest.mark.parametrize(
        ("value", "profile", "expected"),
        [
            ("AntigenCycle", "MICS cycle type", "stain"),
            ("BleachCycle", "MICS cycle type", "bleach"),
            ("S", "ScanType", "stain"),
            ("B", "ScanType", "bleach"),
            ("AF", "ScanType", "autofluorescence"),
        ],
    )
    def test_normalizes_known_values(self, value: str, profile: AcquisitionProfile, expected: str) -> None:
        assert normalize_image_type(value, profile=profile, context=_CONTEXT, path=_PATH) == expected

    @pytest.mark.parametrize(
        ("value", "profile"),
        [("AF", "MICS cycle type"), ("S", "MICS cycle type"), ("AntigenCycle", "ScanType"), ("stain", "ScanType")],
    )
    def test_rejects_values_of_another_profile_or_unknown(self, value: str, profile: AcquisitionProfile) -> None:
        with pytest.raises(ReaderFormatError, match=rf"detected version 'v1\.1'.*found image type '{value}'"):
            normalize_image_type(value, profile=profile, context=_CONTEXT, path=_PATH)


@pytest.mark.parametrize("value", ["-1", "+1", "1.0", "0x01", "1_000", "9" * 4301, str(2**64)])
def test_bad_identifier(value: str) -> None:
    with pytest.raises(ReaderFormatError, match="uint64"):
        identifier(value, "cycle", context=_CONTEXT, path=_PATH)


@pytest.mark.parametrize("text", ["000", " 002 ", str(2**53 + 1), str(2**64 - 1)])
def test_decimal_range(text: str) -> None:
    assert identifier(text, "cycle", context=_CONTEXT, path=_PATH) == int(text)


@pytest.mark.parametrize("text", ["-0.1", "1e500", "NaN", "inf", "1_234", "ms"])
def test_bad_exposure(text: str) -> None:
    with pytest.raises(ReaderFormatError, match="exposure"):
        exposure_ms(text, None, context=_CONTEXT, path=_PATH)


def test_exposure_units_and_rounding() -> None:
    assert exposure_ms(None, None, context=_CONTEXT, path=_PATH) is None
    assert exposure_ms("0", None, context=_CONTEXT, path=_PATH) == 0
    assert exposure_ms("1.23456789012345678e2", "ms", context=_CONTEXT, path=_PATH) == 123.45678901234568
    with pytest.raises(ReaderFormatError, match="unit"):
        exposure_ms("1", "s", context=_CONTEXT, path=_PATH)
