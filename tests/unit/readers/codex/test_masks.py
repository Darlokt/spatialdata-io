"""Check regional mask selection, TIFF grids and coordinate registration."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from spatialdata.transformations import Affine

from spatialdata_io.readers._akoya._labels import MaskSource
from spatialdata_io.readers._utils.errors import ReaderErrorContext
from spatialdata_io.readers._utils.paths.artifacts import DatasetRoot, require_file
from spatialdata_io.readers.codex._masks import bind_masks, resolve_mask_files

if TYPE_CHECKING:
    from pathlib import Path


_CONTEXT = ReaderErrorContext("codex", "segmentation mask")
_XY = ("x", "y")


class TestResolveMaskFiles:
    def test_relative_region_paths(self, tmp_path: Path) -> None:
        root = DatasetRoot.open(tmp_path, path_policy="strict", context=_CONTEXT)
        path = tmp_path / "cells.tif"
        path.touch()
        assert resolve_mask_files(root, {"A": "cells.tif"}, context=_CONTEXT) == {"A": path}
        assert resolve_mask_files(root, path, context=_CONTEXT) == {None: path}

    @pytest.mark.parametrize("labels", [[], {}, {"": "mask"}])
    def test_invalid_associations(self, tmp_path: Path, labels: object) -> None:
        root = DatasetRoot.open(tmp_path, path_policy="strict", context=_CONTEXT)
        with pytest.raises((ValueError, TypeError), match="labels"):
            resolve_mask_files(root, cast("dict[str, str]", labels), context=_CONTEXT)


class TestBindMasks:
    def test_registrations_only_for_supplied_selected_images(self, tmp_path: Path) -> None:
        path = tmp_path / "cells.tif"
        path.touch()
        mask = require_file(path, context=_CONTEXT)
        affine = Affine(np.diag([2, 2, 1]), _XY, _XY)
        masks = bind_masks({"A": mask, "B": mask}, {"B": affine}, image_regions=["A", "B"], region_count=2)
        assert masks == {"A": MaskSource(mask, None), "B": MaskSource.from_affine(mask, affine)}
        with pytest.raises(ValueError, match="regions without selected images"):
            bind_masks({"C": mask}, None, image_regions=["A", "B"], region_count=2)
        with pytest.raises(ValueError, match="single labels path"):
            bind_masks({None: mask}, None, image_regions=["B"], region_count=2)
        with pytest.raises(ValueError, match="keys must identify"):
            bind_masks({"B": mask}, {"A": affine}, image_regions=["B"], region_count=1)
        with pytest.raises(ValueError, match="exactly one mask"):
            bind_masks({}, affine, image_regions=["A"], region_count=1)
        with pytest.raises(TypeError, match="XY Affine"):
            bind_masks({"A": mask}, cast("Affine", []), image_regions=["A"], region_count=1)
