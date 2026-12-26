"""Audit the published IMC measurements against both segmentations in Zenodo 7624451."""

from __future__ import annotations

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from zipfile import ZipFile

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import tifffile
from scipy import sparse
from scipy.ndimage import center_of_mass

from spatialdata_io import steinbock
from tests._assertions import json_object, numeric_array

if TYPE_CHECKING:
    from collections.abc import Callable


@pytest.mark.slow
def test_published_imc(require_test_dataset: Callable[[str], Path], tmp_path: Path) -> None:
    source = require_test_dataset("steinbock_imc")
    # Pytest retains recent tmp_path trees. Release the 805 MiB of TIFFs after the audit.
    with TemporaryDirectory(dir=tmp_path) as directory:
        project = Path(directory)
        _stage_project(source, project)
        _audit_measurements(project)


def _stage_project(source: Path, project: Path) -> None:
    for filename in ("images.csv", "cells.h5ad"):
        shutil.copyfile(source / filename, project / filename)
    for folder in ("masks_deepcell", "masks_ilastik", "ome"):
        (project / folder).mkdir()
        with ZipFile(source / f"{folder}.zip") as archive:
            for name in archive.namelist():
                member = Path(name)
                if member.parent == Path(folder) and member.suffix == ".tiff" and not member.name.startswith("."):
                    with archive.open(name) as stream, (project / member).open("wb") as target:
                        shutil.copyfileobj(stream, target)


def _audit_measurements(project: Path) -> None:
    with pytest.warns(UserWarning, match=r"Steinbock var"):
        result = steinbock(project, mask_directory="masks_deepcell", table_file="cells.h5ad")
    table = result.tables["table"]
    reference = ad.read_h5ad(project / "cells.h5ad")
    assert len(result.images) == len(result.labels) == 14
    assert table.shape == (47859, 40)
    assert table.obs_names.equals(reference.obs_names)
    assert table.var_names.equals(reference.var_names)
    assert isinstance(table.X, sparse.csr_array)
    assert table.X.nnz == 1909000
    assert isinstance(reference.obs, pd.DataFrame)
    reference_counts = numeric_array(reference.X)
    assert isinstance(table.obsm["spatial"], np.ndarray)
    expected = sparse.csr_array(reference_counts)
    for attr in ("data", "indices", "indptr"):
        np.testing.assert_array_equal(getattr(table.X, attr), getattr(expected, attr))
    channels = [f"{c}_{n}" for c, n in zip(reference.var["channel"], reference.var["name"], strict=True)]
    np.testing.assert_allclose(table.obsm["spatial"][0], [469.0833333333333, 0.9166666666666667])
    elements = json_object(result.attrs, "spatialdata_io", "elements")

    missing = extra = displaced = 0
    for name, indices in reference.obs.groupby("Image", observed=True).indices.items():
        filename = str(name)
        rows = np.asarray(indices, dtype=np.intp)
        stem = Path(filename).stem
        assert elements[f"fullres_image_{stem}"] == elements[f"cell_labels_{stem}"] == {"acquisition_id": filename}
        assert table.obs["region"].iloc[rows].eq(f"cell_labels_{stem}").all()
        assert table.obs["spatial_frame"].iloc[rows].eq(f"um_{stem}").all()

        image = result.images[f"fullres_image_{stem}"]
        assert image.shape == (40, 600, 600)
        assert image.dtype == np.dtype("float32")
        assert image.c.to_numpy().tolist() == channels
        labels = result.labels[f"cell_labels_{stem}"].data.compute()
        assert labels.dtype == np.dtype("uint16")
        ids = np.array([int(value.split()[1]) for value in reference.obs_names[rows]])
        np.testing.assert_array_equal(table.obs["cell_id"].iloc[rows], ids)
        np.testing.assert_array_equal(np.unique(labels)[1:], np.sort(ids))
        xy = reference.obs.iloc[rows][["centroid-1", "centroid-0"]].to_numpy()
        np.testing.assert_allclose(center_of_mass(labels > 0, labels, ids), xy[:, ::-1], rtol=0, atol=1e-9)
        areas = np.bincount(labels.ravel())[ids]
        np.testing.assert_array_equal(areas, reference.obs["area"].iloc[rows])
        # Each published intensity is the mean over that object's pixels in the corresponding OME plane.
        for channel, plane in enumerate(image.data.compute()):
            totals = np.bincount(labels.ravel(), weights=plane.ravel())
            means = (totals[ids] / areas).astype(np.float32)
            np.testing.assert_array_max_ulp(means, reference_counts[rows, channel], maxulp=1)
        np.testing.assert_array_equal(table.obsm["spatial_pixels"][rows], xy)
        # The alternate segmentation has matching filenames and dimensions.
        other = tifffile.imread(project / "masks_ilastik" / filename)
        objects = np.unique(other)[1:]
        common = np.isin(ids, objects)
        missing += int((~common).sum())
        extra += len(np.setdiff1d(objects, ids))
        centres = np.array(center_of_mass(other > 0, other, ids[common]))
        displaced += int((np.abs(centres - xy[common, ::-1]) > 1e-9).any(axis=1).sum())
    assert (missing, extra, displaced) == (2419, 248, 45440)
