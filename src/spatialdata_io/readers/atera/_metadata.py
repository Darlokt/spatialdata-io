"""Decode the native Atera ``experiment.spatial`` manifest for one ROI.

The manifest declares its format version, Atera chemistry, and optional
analysis software release. Its ``explorer_files`` and ``images`` objects
contain text references. The XY pixel spacing and the Z step are in
micrometres. Artifact discovery requests these fields for selected products
and resolves the references against the ROI directory.

See the `10x experiment file metadata
<https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/advanced/experiment-file>`_.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.metadata.json import parse_json_object
from spatialdata_io.readers.atera._version import native_version

if TYPE_CHECKING:
    from collections.abc import Mapping

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

type ManifestSection = Literal["explorer_files", "images"]
type SpacingField = Literal["pixel_size", "z_step_size"]

_MANIFEST_LIMIT = 1024 * 1024
_CSC_FIELD = "cell_feature_viz_zarr_filepath"


@dataclass(frozen=True, slots=True)
class Manifest:
    """Versioned manifest with typed access to selected references and spacings."""

    path: ArtifactFile
    version: str
    analysis_version: str | None
    _fields: Mapping[str, object]

    def _value(self, section: ManifestSection, key: str) -> object:
        """Read an untyped manifest field, treating an absent or non-object section as missing."""
        mapping = self._fields.get(section)
        return mapping.get(key) if isinstance(mapping, dict) else None

    def required_reference(self, section: ManifestSection, key: str) -> tuple[str, ReaderErrorContext]:
        """Return the declared text and context for a selected required artifact."""
        value = self._value(section, key)
        context = ReaderErrorContext("atera", f"{section}.{key}", self.version)
        if not isinstance(value, str) or not value.strip():
            raise ReaderFormatError(
                context=context, path=self.path, expected="a nonempty native artifact path", found=repr(value)
            )
        return value, context

    def csc_reference(self) -> tuple[str, ReaderErrorContext] | None:
        """Return the optional CSC archive reference when declared."""
        value = self._value("explorer_files", _CSC_FIELD)
        if value is None:
            return None
        context = ReaderErrorContext("atera", _CSC_FIELD, self.version)
        if not isinstance(value, str) or not value.strip():
            raise ReaderFormatError(
                context=context, path=self.path, expected="a nonempty CSC archive path", found=repr(value)
            )
        return value, context

    def spacing(self, field: SpacingField) -> float:
        """Return one positive finite physical spacing in micrometres."""
        value = self._fields.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ReaderFormatError(
                context=ReaderErrorContext("atera", field, self.version),
                path=self.path,
                expected="a positive finite length in µm",
                found=repr(value),
            )
        return float(value)


def read_manifest(path: ArtifactFile) -> Manifest:
    """Read and validate the bounded native manifest identity once."""
    context = ReaderErrorContext("atera", "experiment.spatial")
    with path.open("rb") as stream:
        raw = stream.read(_MANIFEST_LIMIT + 1)
    if len(raw) > _MANIFEST_LIMIT:
        raise ReaderFormatError(
            context=context, path=path, expected="at most 1 MiB of JSON metadata", found="larger file"
        )
    try:
        fields = parse_json_object(raw.decode("utf-8"), context=context, path=path)
    except UnicodeDecodeError as error:
        raise ReaderFormatError(context=context, path=path, expected="UTF-8 JSON", found=str(error)) from error

    version = native_version(fields.get("major_version"), fields.get("minor_version"), artifact=path)
    context = ReaderErrorContext("atera", "experiment.spatial", version)
    chemistry = fields.get("chemistry_version")
    if not isinstance(chemistry, str) or chemistry.split(maxsplit=1)[:1] != ["Atera"]:
        raise ReaderFormatError(context=context, path=path, expected="native Atera chemistry", found=repr(chemistry))
    analysis = fields.get("analysis_sw_version")
    if analysis is not None and (not isinstance(analysis, str) or not analysis.strip()):
        raise ReaderFormatError(
            context=context, path=path, expected="nonempty analysis_sw_version", found=repr(analysis)
        )

    selected_fields = {key: fields.get(key) for key in ("explorer_files", "images", "pixel_size", "z_step_size")}
    return Manifest(path, version, analysis, selected_fields)
