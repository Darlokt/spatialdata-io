"""Measure imports in fresh interpreters with ASV's raw timing support."""

from __future__ import annotations


class ImportBenchmark:
    """Compare lazy package import, reader imports and their dependencies."""

    params = (
        "import spatialdata_io",
        "from spatialdata_io import xenium",
        "from spatialdata_io import visium",
        "from spatialdata_io import visium_hd",
        "from spatialdata_io import merscope",
        "from spatialdata_io import cosmx",
        "import spatialdata",
        "import anndata",
    )
    param_names = ("statement",)
    timeout = 120
    repeat = 5
    number = 1  # A second import in the same interpreter would hit sys.modules.
    warmup_time = 0
    processes = 1

    def timeraw_import(self, statement: str) -> str:
        """Time just the import statement inside each new Python process."""
        return statement
