"""Check the stable lazy PhenoCycler export in a clean interpreter."""

from __future__ import annotations

import subprocess
import sys


def test_lazy_reader_export() -> None:
    code = """
import sys
import spatialdata_io
assert 'spatialdata_io.readers.phenocycler' not in sys.modules
from spatialdata_io import phenocycler
from spatialdata_io.readers import phenocycler as package
assert package.__all__ == ['phenocycler']
assert phenocycler is package.phenocycler
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)  # noqa: S603 - Fixed test source.
