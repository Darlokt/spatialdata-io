"""Check the real all-products conversion against an independently selected Python read."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from click.testing import CliRunner
from scipy import sparse
from spatialdata import read_zarr
from spatialdata.models import get_channel_names, get_table_keys
from spatialdata.transformations import get_transformation

from spatialdata_io import __version__
from spatialdata_io._cli import cli
from spatialdata_io._positions import POSITIONS_KEY
from tests._assertions import json_object, json_records

if TYPE_CHECKING:
    from pathlib import Path

    from anndata import AnnData
    from spatialdata import SpatialData

    from spatialdata_io.readers._utils.metadata.json import JsonValue


def _check_json(actual: JsonValue, expected: JsonValue) -> None:
    """Compare generated metadata without coercing keys, containers or numeric types."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict)
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            assert isinstance(key, str)
            _check_json(actual[key], value)
    elif isinstance(expected, list):
        assert isinstance(actual, list)
        for item, value in zip(actual, expected, strict=True):
            _check_json(item, value)
    else:
        # Plain equality would accept True, 1 and 1.0 interchangeably.
        assert type(expected) in (str, bool, int, float, type(None))
        assert type(actual) is type(expected)
        assert actual == expected
        if isinstance(expected, float):
            assert math.isfinite(expected)


def _check_record(record: dict[str, JsonValue]) -> None:
    """Require evidence at its declared scope without interpreting vendor fields."""
    assert record
    if "source" in record:
        assert json_object(record, "source")


def _check_provenance(data: SpatialData, reader: str, format_version: str | None) -> None:
    """Check the import record against the fixture and its emitted products."""
    assert data.attrs.keys().isdisjoint(
        {"spatialdata_io_reader", "spatialdata_io_software_version", "spatialdata_io_format_version"}
    )
    record = json_object(data.attrs, "spatialdata_io")
    expected = {"reader": reader, "software_version": __version__}
    if format_version is not None:
        expected["format_version"] = format_version
    sections = {"dataset", "acquisitions", "elements"}
    assert {key: value for key, value in record.items() if key not in sections} == expected

    if "dataset" in record:
        _check_record(json_object(record, "dataset"))
    acquisitions = json_object(record.get("acquisitions", {}))
    if "acquisitions" in record:
        assert acquisitions
        for key in acquisitions:
            _check_record(json_object(acquisitions, key))
    if "elements" not in record:
        return
    elements = json_object(record, "elements")
    assert elements
    assert elements.keys() <= {name for _, name, _ in data.gen_elements()}
    for key, value in elements.items():
        element = json_object(value)
        _check_record(element)
        if "acquisition_id" in element:
            acquisition = element["acquisition_id"]
            assert isinstance(acquisition, str)
            assert acquisition in acquisitions
        if "channels" in element:
            channels = json_records(element["channels"])
            assert channels
            assert [channel["name"] for channel in channels] == get_channel_names(data.images[key])
            for channel in channels:
                _check_record(channel)


def _element_frames(data: SpatialData) -> dict[tuple[str, str], set[str]]:
    """Keep target frames associated with each element's type and name."""
    return {
        (kind, key): set(get_transformation(element, get_all=True))
        for kind, key, element in data.gen_spatial_elements()
    }


def _check_positions(source: AnnData, table: AnnData) -> None:
    """Compare declared snapshots and their row frames, allowing lists to reopen as arrays."""
    if POSITIONS_KEY not in source.uns:
        assert POSITIONS_KEY not in table.uns
        return

    positions = source.uns[POSITIONS_KEY]
    np.testing.assert_equal(table.uns[POSITIONS_KEY], positions)
    for key, description in positions["coordinates"].items():
        np.testing.assert_array_equal(table.obsm[key], source.obsm[key], strict=True)
        if "frame_key" in description:
            column = description["frame_key"]
            np.testing.assert_array_equal(table.obs[column], source.obs[column])


def check_all_products(
    command: str, root: Path, output: Path, expected: SpatialData, *, format_version: str | None = None
) -> SpatialData:
    """Compare metadata, spatial elements, expression, identities and links after persistence."""
    result = CliRunner().invoke(cli, [command, "-i", str(root), "-o", str(output), "--elements", "all"])
    assert result.exit_code == 0, (result.output, result.exception)

    actual = read_zarr(output)
    _check_provenance(expected, command.replace("-", "_"), format_version)
    _check_json(actual.attrs, expected.attrs)
    assert _element_frames(actual) == _element_frames(expected)
    for key, image in expected.images.items():
        assert get_channel_names(actual.images[key]) == get_channel_names(image), key

    assert actual.tables.keys() == expected.tables.keys()
    for key, source in expected.tables.items():
        table = actual.tables[key]
        assert table.obs_names.equals(source.obs_names)
        assert table.var_names.equals(source.var_names)
        _check_positions(source, table)

        if isinstance(source.X, sparse.csr_array):
            assert isinstance(table.X, sparse.csr_array | sparse.csr_matrix)
            np.testing.assert_array_equal(source.X.data, table.X.data)
            np.testing.assert_array_equal(source.X.indices, table.X.indices)
            np.testing.assert_array_equal(source.X.indptr, table.X.indptr)

        if "spatialdata_attrs" not in source.uns:
            assert "spatialdata_attrs" not in table.uns
            continue
        region, column, instance = get_table_keys(source)
        target, restored_column, restored_instance = get_table_keys(table)
        np.testing.assert_array_equal(target, region)
        assert (restored_column, restored_instance) == (column, instance)
        np.testing.assert_array_equal(table.obs[column], source.obs[column])
        np.testing.assert_array_equal(table.obs[instance], source.obs[instance])
    return actual
