"""Verify dependencies loaded through utility modules and their package initializers."""

from __future__ import annotations

import subprocess
import sys

import pytest

_MODELS = ("anndata", "spatialdata", "dask.dataframe")
_FORBIDDEN_COUNT_IMPORTS = (
    *_MODELS,
    "dask",
    "geopandas",
    "scanpy",
    "shapely",
    "xarray",
    "spatialdata_io.readers._utils.table.linkage",
)
_DECODERS = (
    "spatialdata_io.readers._utils.image.channels",
    "spatialdata_io.readers._utils.image.tiff",
    "spatialdata_io.readers._utils.image.jpeg",
    "spatialdata_io.readers._utils.image.png",
    "spatialdata_io.readers._utils.image.zarr",
    "tifffile",
    "ome_types",
    "imagecodecs",
)
_PROBE = """
import importlib
import sys

importlib.import_module(sys.argv[1])
unexpected = set(sys.argv[2:]).intersection(sys.modules)
if unexpected:
    sys.exit(f"{sys.argv[1]} loaded {sorted(unexpected)}")
"""


@pytest.mark.parametrize(
    ("module", "forbidden"),
    [
        ("counts.h5", _FORBIDDEN_COUNT_IMPORTS),
        ("counts.mtx", _FORBIDDEN_COUNT_IMPORTS),
        ("csv.streams", _MODELS),
        ("csv.header", _MODELS),
        ("csv.records", _MODELS),
        ("image.axes", (*_MODELS, *_DECODERS, "dask", "numpy")),
        ("image.options", (*_MODELS, *_DECODERS, "dask", "numpy")),
        ("image.tiff.read", _MODELS),
        ("metadata.json", (*_MODELS, "h5py", "numpy")),
        ("metadata.hdf5", (*_MODELS, "h5py")),
        ("geometry.policy", (*_MODELS, "geopandas")),
        ("points", _MODELS),
        ("provenance", (*_MODELS, "numpy", "pandas")),
        ("table.sparse", (*_MODELS, "pandas", "dask", "h5py", "zarr")),
        ("table.counts", (*_MODELS, "pandas", "dask")),
        ("table.membership", (*_MODELS, "dask")),
        ("table.owned", (*_MODELS, "pandas", "dask")),
        ("table.annotations", (*_MODELS, "dask", "h5py", "zarr")),
    ],
)
def test_independent_utility_imports(module: str, forbidden: tuple[str, ...]) -> None:
    """Import in isolation so pytest collection cannot hide an eager dependency."""
    subprocess.run(  # noqa: S603 - Fixed probe and arguments from the table above.
        [sys.executable, "-c", _PROBE, f"spatialdata_io.readers._utils.{module}", *forbidden], check=True
    )
