"""Load public spatial-omics readers, writers and converters on first access."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from spatialdata_io._version import __version__ as __version__

_LAZY_IMPORTS: dict[str, str] = {
    "akoya_qptiff": "spatialdata_io.readers.akoya_qptiff",
    "atera": "spatialdata_io.readers.atera",
    "codex": "spatialdata_io.readers.codex",
    "cosmx": "spatialdata_io.readers.cosmx",
    "curio": "spatialdata_io.readers.curio",
    "dbit": "spatialdata_io.readers.dbit",
    "generic": "spatialdata_io.readers.generic",
    "generic_to_zarr": "spatialdata_io.converters.generic_to_zarr",
    "geojson": "spatialdata_io.readers.generic",
    "image": "spatialdata_io.readers.generic",
    "macsima": "spatialdata_io.readers.macsima",
    "mcmicro": "spatialdata_io.readers.mcmicro",
    "merscope": "spatialdata_io.readers.merscope",
    "seqfish": "spatialdata_io.readers.seqfish",
    "steinbock": "spatialdata_io.readers.steinbock",
    "stereoseq": "spatialdata_io.readers.stereoseq",
    "visium": "spatialdata_io.readers.visium",
    "visium_hd": "spatialdata_io.readers.visium_hd",
    "write_atera_cell_feature_matrix": "spatialdata_io.writers.atera",
    "write_atera_proseg": "spatialdata_io.writers.atera",
    "xenium": "spatialdata_io.readers.xenium",
    "xenium_aligned_image": "spatialdata_io.readers.xenium",
    "xenium_explorer_selection": "spatialdata_io.readers.xenium",
}

__all__ = [
    "akoya_qptiff",
    "atera",
    "codex",
    "cosmx",
    "curio",
    "dbit",
    "generic",
    "generic_to_zarr",
    "geojson",
    "image",
    "macsima",
    "mcmicro",
    "merscope",
    "seqfish",
    "steinbock",
    "stereoseq",
    "visium",
    "visium_hd",
    "write_atera_cell_feature_matrix",
    "write_atera_proseg",
    "xenium",
    "xenium_aligned_image",
    "xenium_explorer_selection",
]


def __dir__() -> list[str]:
    """Expose lazy public entry points and package version to introspection."""
    return [*__all__, "__version__"]


if TYPE_CHECKING:
    from spatialdata_io.converters.generic_to_zarr import generic_to_zarr
    from spatialdata_io.readers.akoya_qptiff import akoya_qptiff
    from spatialdata_io.readers.atera import atera
    from spatialdata_io.readers.codex import codex
    from spatialdata_io.readers.cosmx import cosmx
    from spatialdata_io.readers.curio import curio
    from spatialdata_io.readers.dbit import dbit
    from spatialdata_io.readers.generic import generic, geojson, image
    from spatialdata_io.readers.macsima import macsima
    from spatialdata_io.readers.mcmicro import mcmicro
    from spatialdata_io.readers.merscope import merscope
    from spatialdata_io.readers.seqfish import seqfish
    from spatialdata_io.readers.steinbock import steinbock
    from spatialdata_io.readers.stereoseq import stereoseq
    from spatialdata_io.readers.visium import visium
    from spatialdata_io.readers.visium_hd import visium_hd
    from spatialdata_io.readers.xenium import (
        xenium,
        xenium_aligned_image,
        xenium_explorer_selection,
    )
    from spatialdata_io.writers.atera import write_atera_cell_feature_matrix, write_atera_proseg
else:
    # Exposing the dynamic fallback to type checkers would also admit misspelled names.
    def __getattr__(name: str) -> object:
        """Load a public entry point on first access and cache successful imports."""
        module = _LAZY_IMPORTS.get(name)
        if module is None:
            msg = f"Module {__name__!r} has no attribute {name!r}"
            raise AttributeError(msg)

        entry = getattr(import_module(module), name)
        globals()[name] = entry
        return entry
