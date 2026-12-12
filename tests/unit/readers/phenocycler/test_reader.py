"""Public option validation before visiting the dataset."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from spatialdata.transformations import Affine

from spatialdata_io import phenocycler

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from spatialdata_io.readers.phenocycler._layout import Element


class TestPhenocycler:
    @pytest.mark.parametrize(
        ("value", "error", "message"),
        [
            ("DAPI", TypeError, "sequence"),
            ((1,), TypeError, "sequence"),
            ((), ValueError, "unique, nonempty"),
            ((" ",), ValueError, "unique, nonempty"),
            (("CD3", "CD3"), ValueError, "unique, nonempty"),
        ],
    )
    def test_invalid_channel_names(self, tmp_path: Path, value: object, error: type[Exception], message: str) -> None:
        with pytest.raises(error, match=message):
            phenocycler(tmp_path / "missing.qptiff", channel_names=cast("Sequence[str]", value))

    @pytest.mark.parametrize(
        "selection", ["fullres_image", b"bad", (), ("unknown",), ("companion_image", "companion_image")]
    )
    def test_invalid_selection(self, tmp_path: Path, selection: object) -> None:
        with pytest.raises((TypeError, ValueError), match="elements"):
            phenocycler(tmp_path / "missing", elements=cast("Sequence[Element]", selection))

    def test_region_and_label_dependencies(self, tmp_path: Path) -> None:
        path = tmp_path / "absent"
        with pytest.raises(ValueError, match="regions"):
            phenocycler(path, regions=["A", "A"])
        with pytest.raises(ValueError, match="portable"):
            phenocycler(path, channel_names=["file:///secret"])
        with pytest.raises(ValueError, match="together"):
            phenocycler(path, label_files={"A": "mask"})
        with pytest.raises(ValueError, match="together"):
            phenocycler(path, elements=["instance_labels"])
        with pytest.raises(ValueError, match="nonempty"):
            phenocycler(path, elements=["instance_labels"], label_files={})
        with pytest.raises(ValueError, match="selected regions"):
            phenocycler(path, elements=["instance_labels"], regions=["A"], label_files={"B": "mask"})
        with pytest.raises(ValueError, match="every requested"):
            phenocycler(path, elements=["instance_labels"], regions=["A", "B"], label_files={"B": "mask"})
        with pytest.raises(ValueError, match="intensity"):
            phenocycler(path, elements=["instance_labels"], label_files={"A": "mask"}, channel_names=["B"])
        xy = ("x", "y")
        with pytest.raises(ValueError, match="keys"):
            phenocycler(path, labels_to_image={"B": Affine(np.eye(3), xy, xy)})
        with pytest.raises(ValueError, match="invertible"):
            phenocycler(
                path,
                elements=["instance_labels"],
                label_files={"A": "mask"},
                labels_to_image={"A": Affine(np.diag([0.0, 1.0, 1.0]), xy, xy)},
            )
