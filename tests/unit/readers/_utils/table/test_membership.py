"""Validate region and instance identity without a SpatialData model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.table.membership import TableLinkage, validate_instances

_CONTEXT = ReaderErrorContext(reader="test_reader", artifact="cell table", detected_version="1")


def _observations(
    *,
    regions: pd.Series | list[object] | np.ndarray | None = None,
    instances: pd.Series | pd.Categorical | np.ndarray | list[object] | None = None,
) -> pd.DataFrame:
    if regions is None:
        regions = ["cells", "cells"]
    if instances is None:
        instances = np.asarray([1, 2], dtype=np.int64)
    index = pd.RangeIndex(len(regions))
    region_values = regions.set_axis(index) if isinstance(regions, pd.Series) else regions
    instance_values = instances.set_axis(index) if isinstance(instances, pd.Series) else instances
    return pd.DataFrame({"region": region_values, "instance": instance_values}, index=index)


class TestTableLinkage:
    """Validate the immutable reader-authored linkage descriptor."""

    @pytest.mark.parametrize(
        ("regions", "region_key", "instance_key", "match"),
        [
            ((), "region", "instance", "at least one"),
            (("",), "region", "instance", "empty names"),
            (("a", "b", "a"), "region", "instance", "duplicates"),
            (("a",), "", "instance", "nonempty"),
            (("a",), "region", "", "nonempty"),
            (("a",), "key", "key", "distinct"),
        ],
    )
    def test_rejects_invalid_relational_state(
        self,
        regions: tuple[str, ...],
        region_key: str,
        instance_key: str,
        match: str,
    ) -> None:
        with pytest.raises(ValueError, match=match):
            TableLinkage(regions, region_key, instance_key)

    def test_is_frozen_and_slotted(self) -> None:
        linkage = TableLinkage(("cells",), "region", "instance")

        assert not hasattr(linkage, "__dict__")
        assert vars(TableLinkage)["__dataclass_params__"].frozen


class TestValidateInstances:
    """Check unique observation pairs and exact target membership."""

    @pytest.mark.parametrize(
        ("regions", "instances", "match"),
        [
            (["cells", "cells"], np.asarray([1, 1], dtype=np.int64), "duplicate"),
            (["cells", None], np.asarray([1, 2], dtype=np.int64), "null values"),
            (["cells", "other"], np.asarray([1, 2], dtype=np.int64), "observed regions"),
            ([1, 1], np.asarray([1, 2], dtype=np.int64), "string region"),
            (["cells", "cells"], np.asarray([1.0, 2.0]), "parser-compatible"),
            (["cells", "cells"], np.asarray([True, False]), "parser-compatible"),
            (["cells", "cells"], np.asarray([1, 2], dtype=np.int8), "parser-compatible"),
            (["cells", "cells"], np.asarray([1, 2], dtype=np.uint8), "parser-compatible"),
            (["cells", "cells"], np.asarray([1, "2"], dtype=object), "parser-compatible"),
            (["cells", "cells"], np.asarray([1, 2], dtype=object), "parser-compatible"),
            (["cells", "cells"], np.asarray([b"1", b"2"], dtype=object), "parser-compatible"),
            (["cells", "cells"], pd.Series([1, 2], dtype="Int64"), "parser-compatible"),
            (["cells", "cells"], pd.Series([1, 2], dtype="UInt64"), "parser-compatible"),
            (["cells", "cells"], pd.Series([1, None], dtype="Int64"), "null instance"),
        ],
    )
    def test_rejects_malformed_observations(
        self,
        regions: list[object],
        instances: pd.Series | np.ndarray,
        match: str,
    ) -> None:
        obs = _observations(regions=regions, instances=instances)

        with pytest.raises(ReaderFormatError, match=match):
            validate_instances(
                obs,
                TableLinkage(("cells",), "region", "instance"),
                context=_CONTEXT,
                targets={},
            )

    def test_rejects_missing_columns(self) -> None:
        obs = _observations()
        del obs["instance"]

        with pytest.raises(ReaderFormatError, match="missing observation columns"):
            validate_instances(
                obs,
                TableLinkage(("cells",), "region", "instance"),
                context=_CONTEXT,
                targets={},
            )

    @pytest.mark.parametrize("dtype", [np.int16, np.uint16, np.int32, np.uint32, np.int64, np.uint64])
    def test_accepts_parser_compatible_integer_widths(
        self,
        dtype: np.dtype,
    ) -> None:
        obs = _observations(instances=np.asarray([1, 2], dtype=dtype))

        validate_instances(
            obs,
            TableLinkage(("cells",), "region", "instance"),
            context=_CONTEXT,
            targets={},
        )

        assert obs["instance"].dtype == dtype

    @pytest.mark.parametrize(
        "instances",
        [
            pd.Series(["01", "02"], dtype="string"),
            pd.Series(np.asarray(["01", "02"], dtype=object), dtype=object),
            pd.Categorical(["01", "02"]),
            pd.Categorical(np.asarray([1, 2], dtype=np.uint16)),
        ],
    )
    def test_accepts_supported_string_and_categorical_storage(
        self,
        instances: pd.Series | pd.Categorical,
    ) -> None:
        obs = _observations(instances=instances)

        validate_instances(
            obs,
            TableLinkage(("cells",), "region", "instance"),
            context=_CONTEXT,
            targets={},
        )

    def test_allows_same_instance_in_different_regions(self) -> None:
        obs = _observations(regions=["a", "b"], instances=np.asarray([7, 7], dtype=np.int32))

        validate_instances(
            obs,
            TableLinkage(("a", "b"), "region", "instance"),
            context=_CONTEXT,
            targets={},
        )

    @pytest.mark.parametrize("dtype", ["int64", "uint64", "object", "string", "string[pyarrow]"])
    def test_preserves_borrowed_readonly_targets(self, dtype: str) -> None:
        values = [2, 1] if dtype in {"int64", "uint64"} else ["02", "01"]
        target = pd.Index(values, dtype=dtype, name="source")
        before = target.copy(deep=True)
        array = target.to_numpy(copy=False)
        array.flags.writeable = False
        obs = _observations(instances=pd.Series(values[::-1], dtype=dtype))
        validate_instances(
            obs,
            TableLinkage(("cells",), "region", "instance"),
            context=_CONTEXT,
            targets={"cells": target},
        )
        pd.testing.assert_index_equal(target, before, exact=True)

    def test_empty_integer_target_reports_every_table_pair_as_unexpected(self) -> None:
        with pytest.raises(ReaderFormatError, match="0 target pairs missing from the table and 2 unexpected"):
            validate_instances(
                _observations(),
                TableLinkage(("cells",), "region", "instance"),
                context=_CONTEXT,
                targets={"cells": pd.Index([], dtype=np.int64)},
            )

    def test_accepts_partial_reordered_targets_without_mutation(self) -> None:
        obs = _observations(
            regions=["a", "b", "a"],
            instances=np.asarray([1, 1, 2], dtype=np.uint32),
        )
        target = pd.Index(np.asarray([2, 1], dtype=np.int16), name="target")
        values_before = target.to_numpy(copy=True)

        validate_instances(
            obs,
            TableLinkage(("a", "b"), "region", "instance"),
            context=_CONTEXT,
            targets={"a": target},
        )

        assert target.dtype == np.int16
        assert target.name == "target"
        np.testing.assert_array_equal(target, values_before)

    def test_compares_mixed_integer_widths_without_float_promotion(self) -> None:
        maximum = np.iinfo(np.uint64).max
        obs = _observations(
            regions=["a", "b"],
            instances=np.asarray([1, maximum], dtype=np.uint64),
        )
        targets = {
            "b": pd.Index(np.asarray([maximum], dtype=np.uint64)),
            "a": pd.Index(np.asarray([1], dtype=np.int64)),
        }

        validate_instances(
            obs,
            TableLinkage(("a", "b"), "region", "instance"),
            context=_CONTEXT,
            targets=targets,
        )

    def test_detects_uint64_adjacent_mismatch(self) -> None:
        maximum = np.iinfo(np.uint64).max
        obs = _observations(
            regions=["a", "b"],
            instances=np.asarray([1, maximum], dtype=np.uint64),
        )

        with pytest.raises(ReaderFormatError, match="1 target pairs missing"):
            validate_instances(
                obs,
                TableLinkage(("a", "b"), "region", "instance"),
                context=_CONTEXT,
                targets={
                    "a": pd.Index(np.asarray([1], dtype=np.int64)),
                    "b": pd.Index(np.asarray([maximum - 1], dtype=np.uint64)),
                },
            )

    @pytest.mark.parametrize(
        ("target", "match"),
        [
            (pd.Index(np.asarray([-1, 2], dtype=np.int64)), "losslessly representable"),
            (pd.Index([True, False]), "non-boolean"),
            (pd.Index(["1", "2"]), "string target"),
            (pd.Index([1.0, 2.0]), "non-boolean"),
            (pd.Index([1, 1]), "duplicate"),
            (pd.Index([1, None]), "null"),
            (pd.Index([], dtype=object), "dtype object"),
            (pd.MultiIndex.from_tuples([("x", 1), ("x", 2)]), "2-level"),
        ],
    )
    def test_rejects_malformed_or_incompatible_targets(self, target: pd.Index, match: str) -> None:
        obs = _observations(instances=np.asarray([1, 2], dtype=np.uint64))

        with pytest.raises(ReaderFormatError, match=match):
            validate_instances(
                obs,
                TableLinkage(("cells",), "region", "instance"),
                context=_CONTEXT,
                targets={"cells": target},
            )

    @pytest.mark.parametrize(
        "target",
        [
            pd.Index(np.asarray([2, 1], dtype=np.int8)),
            pd.Index(pd.array([2, 1], dtype="UInt64")),
            pd.Index(np.asarray([2, 1], dtype=object), dtype=object),
            pd.CategoricalIndex(pd.Index(np.asarray([2, 1], dtype=np.int16))),
        ],
    )
    def test_accepts_broader_lossless_integer_target_storage(
        self,
        target: pd.Index,
    ) -> None:
        obs = _observations(instances=np.asarray([1, 2], dtype=np.uint64))

        validate_instances(
            obs,
            TableLinkage(("cells",), "region", "instance"),
            context=_CONTEXT,
            targets={"cells": target},
        )

    def test_preserves_leading_zero_string_identity(self) -> None:
        obs = _observations(instances=pd.Series(["01", "1"], dtype="string"))

        validate_instances(
            obs,
            TableLinkage(("cells",), "region", "instance"),
            context=_CONTEXT,
            targets={"cells": pd.Index(["1", "01"])},
        )
