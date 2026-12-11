"""Read the artifact-scoped version declarations of native Atera outputs.

``experiment.spatial`` and the cells and transcript roots declare
``major_version`` and ``minor_version``. Matrix roots declare a nested
pair such as ``version={"major": 0, "minor": 1}``. The fields are
nonnegative integers. The manifest's ``analysis_sw_version`` identifies
the producer. AnnData slot encoding versions describe the wire format of
individual nodes.

The manifest declaration identifies the ROI format in provenance. Store
declarations identify their own artifacts in diagnostics. The selected
artifacts' fields, encodings and coordinate semantics determine compatibility.

See the `10x experiment file metadata
<https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/advanced/experiment-file>`_.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError

if TYPE_CHECKING:
    from zarr import Group

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile


def native_version(major_value: object, minor_value: object, *, artifact: ArtifactFile) -> str:
    """Return the version recorded by the producer, for provenance and diagnostics."""
    if type(major_value) is not int or type(minor_value) is not int or major_value < 0 or minor_value < 0:
        raise ReaderFormatError(
            context=ReaderErrorContext("atera", artifact.name),
            path=artifact,
            expected="nonnegative integer major and minor format version fields",
            found=f"major={major_value!r}, minor={minor_value!r}",
        )
    return f"{major_value}.{minor_value}"


def store_version(root: Group, artifact: ArtifactFile) -> str:
    """Read the top-level version fields used by native cells and transcripts."""
    return native_version(root.attrs.get("major_version"), root.attrs.get("minor_version"), artifact=artifact)
