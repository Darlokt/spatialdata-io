"""Read the artifact-scoped version declarations of native Atera outputs.

``experiment.spatial`` and the cells and transcript roots declare
``major_version`` and ``minor_version``. Matrix roots declare a nested pair
such as ``version={"major": 0, "minor": 1}``. The fields are nonnegative
integers. The manifest's ``analysis_sw_version`` identifies the producer.
AnnData slot encoding versions describe the wire format of individual nodes.

10x uses the major version to signal breaking changes in the manifest,
cells and transcripts. Unfamiliar major versions warn. Matrix reads still
require the supported AnnData encodings.

References
----------
- `10x Genomics, Atera experiment file metadata and versions
  <https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/advanced/experiment-file>`_
- `10x Genomics, Cell segmentation archive versions
  <https://www.10xgenomics.com/support/jp/software/atera-onboard-analysis/latest/analysis/output-zarr-cell>`_
- `10x Genomics, Transcript archive versions
  <https://www.10xgenomics.com/support/cn/software/atera-onboard-analysis/latest/analysis/output-zarr-tx>`_
- `10x Genomics, Cell-feature matrix Zarr output
  <https://www.10xgenomics.com/support/jp/software/atera-onboard-analysis/latest/analysis/output-zarr-cfmatrix>`_
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from spatialdata_io.readers._explorer.version import format_version
from spatialdata_io.readers._utils.errors import ReaderFormatError

if TYPE_CHECKING:
    from zarr import Group


def store_version(root: Group, source: str) -> str:
    """Read the top-level version fields used by native cells and transcripts."""
    return format_version(
        root.attrs.get("major_version"), root.attrs.get("minor_version"), source=source, known_majors=(6,)
    )


def matrix_version(root: Group, source: str) -> str:
    """Validate the native version mapping of one count archive."""
    version = root.attrs.get("version")
    if not isinstance(version, dict):
        message = f"Expected matrix version mapping with major and minor. Found matrix version {version!r}."
        raise ReaderFormatError(message)
    return format_version(version.get("major"), version.get("minor"), source=source, known_majors=(0,))
