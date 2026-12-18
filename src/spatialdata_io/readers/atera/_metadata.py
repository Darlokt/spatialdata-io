"""Read the Atera manifest and publish selected matrix analysis metadata.

The manifest declares its format version, Atera chemistry, and optional
analysis software release. Its ``explorer_files`` and ``images`` objects
contain text references. The XY pixel spacing and the Z step are in
micrometres. Artifact discovery requests these fields for selected products
and resolves the references against the ROI directory.

Read at most 1 MiB of UTF-8 JSON from ``experiment.spatial``. A supplied
release must be a single identifier. From the open primary matrix, project known
fields of ``clusterings`` and ``cell_annotations``. Parse the embedded
``hyperparameters`` JSON separately. Drop unfamiliar fields at every depth
before serializing descriptors for ``uns["atera"]``.

References
----------
- `10x Genomics, Atera experiment file metadata and versions
  <https://www.10xgenomics.com/support/software/atera-onboard-analysis/latest/advanced/experiment-file>`_
- `10x Genomics, Cell-feature matrix Zarr output
  <https://www.10xgenomics.com/support/jp/software/atera-onboard-analysis/latest/analysis/output-zarr-cfmatrix>`_
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.metadata.json import parse_json_object, read_json_object
from spatialdata_io.readers.atera._version import native_version

if TYPE_CHECKING:
    from collections.abc import Mapping

    from zarr import Group
    from zarr.core.common import JSON

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

type ManifestSection = Literal["explorer_files", "images"]
type SpacingField = Literal["pixel_size", "z_step_size"]

_MANIFEST_LIMIT = 1024 * 1024
_CSC_FIELD = "cell_feature_viz_zarr_filepath"


@dataclass(frozen=True, slots=True)
class Manifest:
    """Versioned manifest with typed access to selected references and spacings.

    Keep the original fields until layout discovery knows which products
    are needed. A missing reference or calibration matters only when a
    selected output depends on it.
    """

    path: ArtifactFile
    version: str
    analysis_version: str | None
    _fields: Mapping[str, object]

    def _value(self, section: ManifestSection, key: str) -> object:
        """Read an untyped manifest field, treating an absent or non-object section as missing."""
        mapping = self._fields.get(section)
        return mapping.get(key) if isinstance(mapping, dict) else None

    def declares(self, section: ManifestSection, key: str) -> bool:
        """Distinguish absent roles from invalid declared paths during discovery."""
        if section not in self._fields:
            return False
        mapping = self._fields[section]
        if not isinstance(mapping, dict):
            message = f"Expected a manifest object. Found {mapping!r}."
            failure = ReaderFormatError(message)
            add_source_note(failure, SourceIdentity("atera", section, self.version), self.path)
            raise failure
        return key in mapping

    def required_reference(self, section: ManifestSection, key: str) -> tuple[str, SourceIdentity]:
        """Return the declared text and context for a selected required artifact."""
        value = self._value(section, key)
        context = SourceIdentity("atera", f"{section}.{key}", self.version)
        if not isinstance(value, str) or not value.strip():
            message = f"Expected a nonempty native artifact path. Found {value!r}."
            failure = ReaderFormatError(message)
            add_source_note(failure, context, self.path)
            raise failure
        return value, context

    def csc_reference(self) -> tuple[str, SourceIdentity] | None:
        """Return the optional CSC archive reference when declared."""
        value = self._value("explorer_files", _CSC_FIELD)
        if value is None:
            return None
        context = SourceIdentity("atera", _CSC_FIELD, self.version)
        if not isinstance(value, str) or not value.strip():
            message = f"Expected a nonempty CSC archive path. Found {value!r}."
            failure = ReaderFormatError(message)
            add_source_note(failure, context, self.path)
            raise failure
        return value, context

    def pixel_size(self) -> float | None:
        """Permit independent native calibration only when the manifest key is absent."""
        return self.spacing("pixel_size") if "pixel_size" in self._fields else None

    def spacing(self, field: SpacingField) -> float:
        """Return one positive finite physical spacing in micrometres."""
        value = self._fields.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            message = f"Expected a positive finite length in µm. Found {value!r}."
            failure = ReaderFormatError(message)
            add_source_note(failure, SourceIdentity("atera", field, self.version), self.path)
            raise failure
        return float(value)


def read_manifest(path: ArtifactFile) -> Manifest:
    """Validate the manifest version, Atera chemistry and optional producer release."""
    context = SourceIdentity("atera", "experiment.spatial")
    with reading(context, path):
        fields = read_json_object(path, max_bytes=_MANIFEST_LIMIT)

    version = native_version(fields.get("major_version"), fields.get("minor_version"), artifact=path)
    context = SourceIdentity("atera", "experiment.spatial", version)
    chemistry = fields.get("chemistry_version")
    if not isinstance(chemistry, str) or chemistry.split(maxsplit=1)[:1] != ["Atera"]:
        message = f"Expected native Atera chemistry. Found {chemistry!r}."
        failure = ReaderFormatError(message)
        add_source_note(failure, context, path)
        raise failure
    analysis = fields.get("analysis_sw_version")
    if analysis is not None and (
        not isinstance(analysis, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.+_-]*", analysis)
    ):
        message = f"Expected nonempty analysis_sw_version release token. Found {analysis!r}."
        failure = ReaderFormatError(message)
        add_source_note(failure, context, path)
        raise failure

    selected_fields = {
        key: fields[key] for key in ("explorer_files", "images", "pixel_size", "z_step_size") if key in fields
    }
    return Manifest(path, version, analysis, selected_fields)


def _valid_field(key: str, value: JSON) -> bool:
    """Check a scalar or ordered name list from the descriptor allowlist."""
    if key == "num_clusters":
        return type(value) is int and value >= 0
    if key.endswith(("_names", "_prefixes")):
        return isinstance(value, list) and all(isinstance(item, str) and item for item in value)
    return isinstance(value, str) and bool(value)


def _hyperparameters(item: JSON) -> str:
    """Retain the typed resolution from the producer's embedded JSON object."""
    if not isinstance(item, str):
        message = f"Expected JSON text in hyperparameters. Found {type(item).__name__}."
        raise ReaderFormatError(message)
    params = parse_json_object(item)
    if "resolution" in params and type(params["resolution"]) not in (int, float):
        message = "Expected numeric clustering resolution. Found invalid hyperparameters."
        raise ReaderFormatError(message)
    return json.dumps({k: v for k, v in params.items() if k == "resolution"})


def _descriptor(
    value: JSON,
    *,
    fields: tuple[str, ...],
    artifact: ArtifactFile,
) -> dict[str, object]:
    """Project only known scientific fields, including inside embedded parameter JSON.

    Each nested record has its own allowed fields. Keep annotation
    levels in order and restrict differential expression to the method
    name. Unknown producer fields may contain private paths or commands.
    """
    if not isinstance(value, dict):
        message = f"Expected a descriptor object. Found {type(value).__name__}."
        raise ReaderFormatError(message)

    result: dict[str, object] = {}
    for key in fields:
        if key not in value:
            continue
        item = value[key]

        if key == "cell_annotation_levels":
            if not isinstance(item, list):
                message = f"Expected a list of cell_annotation_levels. Found {type(item).__name__}."
                raise ReaderFormatError(message)

            result[key] = [
                _descriptor(
                    level,
                    fields=("level_name", "level_prefix", "cell_type_names", "cell_type_prefixes", "diffexp"),
                    artifact=artifact,
                )
                for level in item
            ]
        elif key == "diffexp":
            result[key] = _descriptor(item, fields=("method",), artifact=artifact)
        elif key == "hyperparameters":
            result[key] = _hyperparameters(item)
        elif _valid_field(key, item):
            result[key] = item
        else:
            message = f"Expected valid descriptor field {key}. Found {type(item).__name__}."
            raise ReaderFormatError(message)
    return result


def analysis_descriptors(root: Group, artifact: ArtifactFile) -> dict[str, str]:
    """Publish recognized analysis descriptors as portable JSON strings.

    Keep clustering and annotation metadata in source order. Discard
    unrecognized fields, including those nested inside method parameters,
    and reject malformed values for recognized fields.
    """
    result: dict[str, str] = {}
    for key, fields in (
        (
            "clusterings",
            (
                "name",
                "key_prefix",
                "clustering_method",
                "num_clusters",
                "cluster_names",
                "cluster_prefixes",
                "diffexp",
                "hyperparameters",
            ),
        ),
        ("cell_annotations", ("annotation_method", "cell_annotation_levels")),
    ):
        value = root.attrs.get(key)
        if value is None:
            continue
        if not isinstance(value, list):
            message = f"Expected a descriptor list. Found invalid {key} metadata."
            raise ReaderFormatError(message)

        result[key] = json.dumps(
            [_descriptor(d, fields=fields, artifact=artifact) for d in value],
            ensure_ascii=False,
            allow_nan=False,
        )
    return result
