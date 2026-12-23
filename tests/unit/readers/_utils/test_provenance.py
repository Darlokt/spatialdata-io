"""Check replacement and ownership of the shared import record."""

from __future__ import annotations

from collections import UserDict
from typing import TYPE_CHECKING

from spatialdata_io import __version__
from spatialdata_io.readers._utils.provenance import set_reader_provenance

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.metadata.json import JsonValue


class TestSetReaderProvenance:
    def test_records_declared_format(self) -> None:
        attrs: dict[str, JsonValue] = {}
        set_reader_provenance(attrs, reader="xenium", format_version="3.0.1")

        assert attrs == {
            "spatialdata_io": {"reader": "xenium", "software_version": __version__, "format_version": "3.0.1"}
        }

    def test_replaces_entire_record_and_preserves_unrelated_attributes(self) -> None:
        previous: dict[str, JsonValue] = {
            "reader": "xenium",
            "software_version": "0.1",
            "format_version": "3.0.1",
            "dataset": {"sample_id": "007"},
        }
        study: dict[str, JsonValue] = {"replicate": 0}
        attrs: UserDict[str, JsonValue] = UserDict({"spatialdata_io": previous, "study": study})

        record = set_reader_provenance(attrs, reader="visium_hd")
        record["dataset"] = {"library_id": "001"}

        assert attrs == {
            "spatialdata_io": {
                "reader": "visium_hd",
                "software_version": __version__,
                "dataset": {"library_id": "001"},
            },
            "study": study,
        }
        assert attrs["spatialdata_io"] is not previous
        assert attrs["study"] is study
