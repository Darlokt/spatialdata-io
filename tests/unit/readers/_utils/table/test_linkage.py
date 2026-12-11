"""Tests for validated table linkage through the public SpatialData parser."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast
from unittest.mock import PropertyMock

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from spatialdata.models import TableModel

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.membership import TableLinkage

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


_CONTEXT = ReaderErrorContext(reader="test_reader", artifact="cell table", detected_version="1")


def _table(
    *,
    regions: pd.Series | list[object] | np.ndarray | None = None,
    instances: pd.Series | pd.Categorical | np.ndarray | list[object] | None = None,
) -> ad.AnnData:
    if regions is None:
        regions = ["cells", "cells"]
    if instances is None:
        instances = np.asarray([1, 2], dtype=np.int64)
    index = pd.Index(["o1", "o2"][: len(regions)])
    region_values = regions.set_axis(index) if isinstance(regions, pd.Series) else regions
    instance_values = instances.set_axis(index) if isinstance(instances, pd.Series) else instances
    obs = pd.DataFrame({"region": region_values, "instance": instance_values}, index=index)
    expression = sparse.csr_array(np.eye(len(obs), dtype=np.int16))
    return ad.AnnData(expression, obs=obs)


def _public_parser_stub(
    adata: ad.AnnData,
    region: str | list[str] | None = None,
    region_key: str | None = None,
    instance_key: str | None = None,
    *,
    overwrite_metadata: bool = False,
) -> ad.AnnData:
    assert region is not None
    assert region_key is not None
    assert instance_key is not None
    assert not overwrite_metadata
    adata.uns[TableModel.ATTRS_KEY] = {
        TableModel.REGION_KEY: region,
        TableModel.REGION_KEY_KEY: region_key,
        TableModel.INSTANCE_KEY: instance_key,
    }
    obs = cast("pd.DataFrame", adata.obs)
    obs[region_key] = pd.Categorical(obs[region_key])
    return adata


class TestParseLinkedTable:
    """Check ownership, validation and the single mutating parser call."""

    def test_links_without_touching_final_expression(self, mocker: MockerFixture) -> None:
        adata = _table()
        expression = adata.X
        parser = mocker.patch.object(TableModel, "parse", side_effect=_public_parser_stub)
        assert parse_linked_table(adata, TableLinkage(("cells",), "region", "instance"), context=_CONTEXT) is adata
        assert adata.X is expression
        parser.assert_called_once_with(adata, region="cells", region_key="region", instance_key="instance")

    def test_passes_ordered_region_list(self, mocker: MockerFixture) -> None:
        adata = _table(regions=["b", "a"], instances=np.asarray([1, 1], dtype=np.int32))
        parser = mocker.patch.object(TableModel, "parse", side_effect=_public_parser_stub)

        parse_linked_table(
            adata,
            TableLinkage(("a", "b"), "region", "instance"),
            context=_CONTEXT,
        )

        parser.assert_called_once_with(adata, region=["a", "b"], region_key="region", instance_key="instance")

    def test_rejects_view_before_linkage_validation(self, mocker: MockerFixture) -> None:
        view = _table()[:1]
        validation = mocker.patch("spatialdata_io.readers._utils.table.linkage.validate_instances")
        parser = mocker.patch.object(TableModel, "parse")

        with pytest.raises(ValueError, match="not a view"):
            parse_linked_table(
                view,
                TableLinkage(("cells",), "missing", "also_missing"),
                context=_CONTEXT,
            )

        validation.assert_not_called()
        parser.assert_not_called()

    def test_rejects_backed_table_before_linkage_validation(self, mocker: MockerFixture) -> None:
        adata = _table()
        mocker.patch.object(ad.AnnData, "isbacked", new_callable=PropertyMock, return_value=True)
        validation = mocker.patch("spatialdata_io.readers._utils.table.linkage.validate_instances")
        parser = mocker.patch.object(TableModel, "parse")

        with pytest.raises(TypeError, match="not a backed table"):
            parse_linked_table(
                adata,
                TableLinkage(("cells",), "missing", "also_missing"),
                context=_CONTEXT,
            )

        validation.assert_not_called()
        parser.assert_not_called()

    def test_rejects_stale_metadata_without_mutation(self, mocker: MockerFixture) -> None:
        adata = _table()
        stale = {"region": "old"}
        adata.uns[TableModel.ATTRS_KEY] = stale
        expression = adata.X
        parser = mocker.patch.object(TableModel, "parse")

        with pytest.raises(ValueError, match="must be absent") as raised:
            parse_linked_table(
                adata,
                TableLinkage(("cells",), "region", "instance"),
                context=_CONTEXT,
            )
        assert raised.value.__notes__ == [f"While handling {_CONTEXT.describe()}."]

        assert adata.X is expression
        assert adata.uns[TableModel.ATTRS_KEY] is stale
        parser.assert_not_called()

    def test_preserves_parser_exception_identity_and_adds_context(self, mocker: MockerFixture) -> None:
        adata = _table()
        original = TypeError("injected parser failure")
        parser = mocker.patch.object(TableModel, "parse", side_effect=original)

        with pytest.raises(TypeError, match="injected") as raised:
            parse_linked_table(
                adata,
                TableLinkage(("cells",), "region", "instance"),
                context=_CONTEXT,
            )

        parser.assert_called_once()
        assert raised.value is original
        assert "test_reader" in raised.value.__notes__[0]
        assert isinstance(adata.X, sparse.csr_array)

    def test_linkage_failure_precedes_parser_and_records_path(self, tmp_path: Path, mocker: MockerFixture) -> None:
        source = tmp_path / "table.h5ad"
        parser = mocker.patch.object(TableModel, "parse")

        with pytest.raises(ReaderFormatError, match="observed regions") as raised:
            parse_linked_table(_table(), TableLinkage(("nuclei",), "region", "instance"), context=_CONTEXT, path=source)

        assert raised.value.path == source
        parser.assert_not_called()

    def test_rejects_mapping_key_outside_descriptor(self) -> None:
        adata = _table()

        with pytest.raises(ValueError, match="outside TableLinkage"):
            parse_linked_table(
                adata,
                TableLinkage(("cells",), "region", "instance"),
                context=_CONTEXT,
                expected_instance_ids={"other": pd.Index([1, 2])},
            )
