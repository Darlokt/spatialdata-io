"""Read the artifact-scoped version declarations of native Atera outputs.

``experiment.spatial`` and the cells and transcript roots declare
``major_version`` and ``minor_version``. Matrix roots declare a nested pair
such as ``version={"major": 0, "minor": 1}``. The fields are nonnegative
integers. The manifest's ``analysis_sw_version`` identifies the producer.
AnnData slot encoding versions describe the wire format of individual nodes.

In the characterized bundle, manifest 1.2 accompanies cells 6.3, transcripts
6.0 and matrix 0.1. The manifest declaration identifies the ROI format in
provenance. Store declarations identify their own artifacts in diagnostics.
The selected artifacts' fields, encodings and coordinate semantics determine
compatibility.

References
----------
- `10x Genomics, Atera experiment file metadata and versions
  <https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/advanced/experiment-file>`_
- `10x Genomics, Cell-feature matrix Zarr output
  <https://www.10xgenomics.com/support/jp/software/atera-onboard-analysis/latest/analysis/output-zarr-cfmatrix>`_
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note

if TYPE_CHECKING:
    from zarr import Group

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


def native_version(major_value: object, minor_value: object, *, artifact: ArtifactFile) -> str:
    """Validate nonnegative major and minor format numbers and return their dotted spelling."""
    if type(major_value) is not int or type(minor_value) is not int or major_value < 0 or minor_value < 0:
        message = (
            f"Expected nonnegative integer major and minor format version fields. "
            f"Found major={major_value!r}, minor={minor_value!r}."
        )
        failure = ReaderFormatError(message)
        add_source_note(failure, SourceIdentity("atera", artifact.name), artifact)
        raise failure
    return f"{major_value}.{minor_value}"


def store_version(root: Group, artifact: ArtifactFile) -> str:
    """Read the top-level version fields used by native cells and transcripts."""
    return native_version(root.attrs.get("major_version"), root.attrs.get("minor_version"), artifact=artifact)


def matrix_version(root: Group, artifact: ArtifactFile) -> str:
    """Validate the native version mapping of one count archive."""
    version = root.attrs.get("version")
    if not isinstance(version, dict):
        message = f"Expected matrix version mapping with major and minor. Found matrix version {version!r}."
        failure = ReaderFormatError(message)
        add_source_note(failure, SourceIdentity("atera", artifact.name), artifact)
        raise failure
    return native_version(version.get("major"), version.get("minor"), artifact=artifact)
