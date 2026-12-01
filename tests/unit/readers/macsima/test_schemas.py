"""MACSiQView source vocabularies and the channel-table contract."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers.macsima._schemas import ChannelMetadata, channel_var_columns, normalize_image_type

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


class TestChannelVarColumns:
    """The channel table keeps the legacy column names in a fixed order."""

    def test_columns_and_types_in_output_order(self) -> None:
        columns = channel_var_columns([ChannelMetadata("DAPI", 1, "stain", None, None, None, None, None)])
        assert [(name, str(values.dtype)) for name, values in columns.items()] == [
            ("name", "string"),
            ("cycle", "uint64"),
            ("imagetype", "string"),
            ("well", "string"),
            ("ROI", "UInt64"),
            ("fluorophore", "string"),
            ("clone", "string"),
            ("exposure", "float64"),
        ]
