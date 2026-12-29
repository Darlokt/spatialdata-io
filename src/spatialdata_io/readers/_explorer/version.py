"""Validate the independent format versions in 10x Explorer inputs.

Xenium and Atera version their archives separately from the experiment and
producer release. Each reader identifies the major versions it understands
and checks the actual fields and types even for a familiar minor release.

References
----------
- `Xenium Zarr outputs
  <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/advanced/xoa-output-zarr>`_
- `Atera experiment versions
  <https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/advanced/experiment-file>`_
"""

from __future__ import annotations

from spatialdata_io.readers._utils.errors import ReaderFormatError, warn_user


def format_version(major: object, minor: object, *, source: str, known_majors: tuple[int, ...]) -> str:
    """Preserve valid declarations and flag unfamiliar major versions for structural checks."""
    if type(major) is not int or type(minor) is not int or major < 0 or minor < 0:
        message = (
            f"Expected nonnegative integer major and minor version fields. Found major={major!r}, minor={minor!r}."
        )
        raise ReaderFormatError(message)
    if major not in known_majors:
        warn_user(
            f"{source} declares unfamiliar format version {major}.{minor}. "
            "Checking the selected fields against the known layout."
        )
    return f"{major}.{minor}"
