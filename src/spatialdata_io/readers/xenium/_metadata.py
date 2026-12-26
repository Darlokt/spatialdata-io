"""Separate Xenium discovery metadata from the values published with the dataset.

Read ``experiment.xenium`` eagerly for the bundle family, pixel calibration
and morphology paths. Publish only recognized run and panel fields.
Image paths, Ranger commands and nested producer payloads stay out of the store.

Notes
-----
The one-row metrics CSV has a 1 MiB limit. Known numeric columns use explicit
Arrow types. Unknown columns retain their text, including leading zeros.
Empty fields become ``None``. Absolute paths in metric names or values
exclude that metric from the published summary.

Panel identities describe the run even when expression is omitted. Target
annotations are decoded only for the requested feature types.

References
----------
- `10x Genomics, Experiment file metadata and versions
  <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/advanced/experiment-file>`_
- `10x Genomics, Xenium analysis summary
  <https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-analysis-summary>`_
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, TypeGuard, cast

import pyarrow.csv as pacsv

from spatialdata_io.readers._utils.csv.header import csv_header
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, reading
from spatialdata_io.readers._utils.metadata.json import read_json_object
from spatialdata_io.readers.xenium._schemas import METRIC_TYPES, header_types
from spatialdata_io.readers.xenium._version import detect_version

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

    from spatialdata_io.readers._utils.metadata.json import JsonValue
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.xenium._counts import FeatureSelection
    from spatialdata_io.readers.xenium._layout import XeniumLayout
    from spatialdata_io.readers.xenium._version import Family

EXPERIMENT = SourceIdentity("xenium", "experiment metadata")

# Only publish recognized experiment fields. Future path blocks and producer commands stay private.
_EXPERIMENT_KEYS = frozenset(
    {
        "analysis_sw_version",
        "analysis_uuid",
        "calibration_uuid",
        "cassette_name",
        "cassette_uuid",
        "chemistry_version",
        "experiment_uuid",
        "fraction_transcripts_assigned",
        "imported_cell_frac",
        "instrument_sn",
        "instrument_sw_version",
        "major_version",
        "minor_version",
        "non_zero_matrix_entries",
        "nuclear_transcripts_per_100um",
        "num_cells",
        "num_protein_targets",
        "num_transcripts",
        "num_transcripts_high_quality",
        "panel_design_id",
        "panel_designer_version",
        "panel_name",
        "panel_num_targets_custom",
        "panel_num_targets_predesigned",
        "panel_organism",
        "panel_predesigned_id",
        "panel_tissue_type",
        "panel_type",
        "patch_version",
        "pixel_size",
        "preservation_method",
        "protein_subpanel_ids",
        "region_area",
        "region_name",
        "roi_uuid",
        "run_name",
        "run_start_time",
        "segmentation_stain",
        "segmented_cell_boundary_frac",
        "segmented_cell_interior_frac",
        "segmented_cell_nuc_expansion_frac",
        "segmented_cell_stain_frac",
        "segmented_nucleus_focus_count",
        "segmented_nucleus_focus_frac",
        "segmented_nucleus_zstack_count",
        "segmented_nucleus_zstack_frac",
        "slide_id",
        "thickness_of_high_quality_decoded_transcripts",
        "total_cell_area",
        "transcripts_per_100um",
        "transcripts_per_cell",
        "well_uuid",
        "z_step_size",
    }
)
_MAX_METRICS_BYTES = 1024 * 1024
_RANGER_KEYS = ("version", "run_id", "original_analysis_uuid")
_PANEL_KEYS = ("num_gene_targets", "num_targets", "panel_type", "species", "tissue", "spec_version")
# Quoted metric values may contain newlines.
_PARSE = pacsv.ParseOptions(newlines_in_values=True)


@dataclass(frozen=True, slots=True)
class Experiment:
    """Validated ``experiment.xenium`` facts used by discovery and assembly.

    ``version`` is the dotted format version, ``None`` for XOA 1.0/1.1.
    """

    version: str | None
    family: Family
    pixel_size: float | None
    images: Mapping[str, str]
    attrs: Mapping[str, JsonValue]

    def context(self, artifact: str) -> SourceIdentity:
        """Return the error context of a bundle artifact with the detected format version."""
        return SourceIdentity("xenium", artifact, self.version)


@dataclass(frozen=True, slots=True)
class ProteinTarget:
    """Annotation of one protein feature from ``protein_panel.json``."""

    long_name: str
    clone: str
    codeword_index: int


@dataclass(frozen=True, slots=True)
class ProteinPanel:
    """Protein panel identity and per-feature annotations keyed by public feature ID."""

    identity: Mapping[str, JsonValue]
    targets: Mapping[str, ProteinTarget]


@dataclass(frozen=True, slots=True)
class GeneCoverage:
    """Vendor gene coverage by the two source categories of a panel."""

    base: int | None = None
    current: int | None = None


@dataclass(frozen=True, slots=True)
class GenePanel:
    """Gene panel identity and coverage keyed by exact (ID, name) pairs."""

    identity: Mapping[str, JsonValue]
    coverage: Mapping[tuple[str, str], GeneCoverage]


def _positive(value: object, name: str) -> float:
    """Read a positive JSON number for a physical size or spacing."""
    # JSON booleans are ints in Python but never a size; strict JSON numbers are finite.
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        message = f"Expected a positive {name}. Found {name} = {value!r}."
        raise ReaderFormatError(message)
    return float(value)


def _object(value: object, name: str) -> dict[str, object]:
    """Require a named object from metadata already decoded as strict JSON."""
    if not isinstance(value, dict):
        message = f"Expected {name} as a JSON object. Found {name} of type {type(value).__name__}."
        raise ReaderFormatError(message)
    # read_json_object builds every JSON object, at any depth, as dict[str, object].
    return cast("dict[str, object]", value)


def _public_text(value: str) -> bool:
    """Screen metadata text for absolute paths using POSIX and Windows rules."""
    return not (PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute())


def _public_value(value: object) -> TypeGuard[str | int | float | bool | None]:
    """Exclude absolute paths and structured payloads from published metadata."""
    if isinstance(value, str):
        return _public_text(value)
    return value is None or isinstance(value, (bool, int, float))


def _public_fields(source: dict[str, object], keys: Iterable[str]) -> dict[str, JsonValue]:
    """Select declared scalar fields in publication order, preserving explicit nulls."""
    return {key: value for key in keys if key in source and _public_value(value := source[key])}


def read_experiment(path: ArtifactFile) -> Experiment:
    """Read ``experiment.xenium`` once: version, family, pixel size, image entries and attrs.

    Raises
    ------
    ReaderFormatError
        If the file is malformed, a supplied ``pixel_size`` is not finite and positive,
        ``analysis_sw_version`` is not text, ``z_step_size`` is not finite and
        positive when present, ``images`` is not an object of text paths, or the
        format version is unsupported.
    """
    with reading(EXPERIMENT, path):
        experiment = read_json_object(path)

        software = experiment.get("analysis_sw_version")
        if type(software) is not str:
            message = f"Expected a software version string. Found analysis_sw_version = {software!r}."
            raise ReaderFormatError(message)
        version, family = detect_version(experiment, software)
    with reading(replace(EXPERIMENT, version=version), path):
        pixel_size = _positive(experiment["pixel_size"], "pixel_size") if "pixel_size" in experiment else None
        if "z_step_size" in experiment:
            _positive(experiment["z_step_size"], "z_step_size")

        images = _object(experiment.get("images", {}), "images")
        if any(type(value) is not str or not value for value in images.values()):
            message = f"Expected nonempty relative image paths. Found images = {images!r}."
            raise ReaderFormatError(message)

        attrs = _public_fields(experiment, (key for key in experiment if key in _EXPERIMENT_KEYS))
        subpanels = experiment.get("protein_subpanel_ids")
        if isinstance(subpanels, list) and all(isinstance(item, str) and _public_text(item) for item in subpanels):
            attrs["protein_subpanel_ids"] = subpanels
        if "xenium_ranger" in experiment:
            ranger = _object(experiment["xenium_ranger"], "xenium_ranger")
            if selected := _public_fields(ranger, _RANGER_KEYS):
                attrs["xenium_ranger"] = selected

    return Experiment(version, family, pixel_size, {key: str(value) for key, value in images.items()}, attrs)


def read_metrics(path: ArtifactFile) -> dict[str, JsonValue]:
    """Read a bounded one-record summary, preserving unknown metrics as literal text.

    Empty fields become ``None``. Reject nonfinite numeric measurements
    and exclude metrics whose names or values reveal absolute paths.
    """
    if path.stat().st_size > _MAX_METRICS_BYTES:
        message = "Expected at most 1 MiB. Found oversized metrics file."
        raise ReaderFormatError(message)
    with open_csv_stream(path) as source:
        header = csv_header(source)
        if "" in header:
            message = "Expected one nonempty header and one record. Found empty column name."
            raise ReaderFormatError(message)
        options = pacsv.ConvertOptions(
            column_types=header_types(header, METRIC_TYPES, keep_extra=True),
            include_columns=list(header),
            null_values=[""],
            strings_can_be_null=True,
        )
        source.seek(0)
        table = pacsv.read_csv(source, parse_options=_PARSE, convert_options=options)
    if table.num_rows != 1:
        message = (
            f"Expected one nonempty header and one record. "
            f"Found {table.num_rows} records with columns {list(header)!r}."
        )
        raise ReaderFormatError(message)

    values = table.to_pylist()[0]
    for name, value in values.items():
        if isinstance(value, float) and not math.isfinite(value):
            message = f"Expected finite metrics or empty fields. Found nonfinite metric {name}."
            raise ReaderFormatError(message)
    return _public_fields(values, (name for name in header if _public_text(name)))


def _payload(path: ArtifactFile) -> tuple[dict[str, object], dict[str, object]]:
    """Return ``payload`` and ``payload.panel`` of a panel JSON document."""
    document = read_json_object(path)
    payload = _object(document.get("payload"), "payload")
    return payload, _object(payload.get("panel"), "payload.panel")


def _panel_identity(panel: dict[str, object]) -> dict[str, JsonValue]:
    """Keep recognized scalar panel fields without interpreting target annotations."""
    identity = _object(panel.get("identity", {}), "panel.identity")
    return _public_fields(identity, ("design_id", "name", "version")) | _public_fields(panel, _PANEL_KEYS)


def _targets(
    values: object,
    location: str,
) -> Iterator[dict[str, object]]:
    """Validate the target list and each record when annotations are selected."""
    if type(values) is not list:
        message = f"Expected {location} as a list. Found no targets list."
        raise ReaderFormatError(message)
    for item in values:
        yield _object(item, "target")


def _uint64(value: object) -> TypeGuard[int]:
    """Panel counts and codeword indices must be exact JSON integers, excluding booleans."""
    return type(value) is int and 0 <= value < 2**64


def _gene_coverage(
    values: object,
) -> dict[tuple[str, str], GeneCoverage]:
    """Read uint64 coverage by exact gene ID, name and base or current panel category.

    Ignore non-gene targets. The same gene can appear in both panel
    categories. Reject a second value in either category, even if the
    reported coverages agree.
    """
    coverage: dict[tuple[str, str], GeneCoverage] = {}
    for target in _targets(values, "payload.targets"):
        kind = _object(target.get("type"), "target.type")
        if kind.get("descriptor") != "gene":
            continue

        data = _object(kind.get("data"), "gene target.type.data")
        source = _object(target.get("source"), "gene target.source")
        info = _object(target.get("info"), "gene target.info")
        identifier, name = data.get("id"), data.get("name")
        category, count = source.get("category"), info.get("gene_coverage")
        if not (
            isinstance(identifier, str)
            and identifier
            and isinstance(name, str)
            and name
            and category in ("base", "current")
            and _uint64(count)
        ):
            message = (
                f"Expected nonempty gene ID and name, a base or current source, and uint64 gene_coverage. "
                f"Found gene target {name!r}, ID {identifier!r}, source {category!r}, coverage {count!r}."
            )
            raise ReaderFormatError(message)

        key = identifier, name
        previous = coverage.get(key, GeneCoverage())
        if (previous.base if category == "base" else previous.current) is not None:
            message = (
                f"Expected one gene target per ID, name and source category. "
                f"Found duplicate {category} coverage for gene {name!r} ({identifier})."
            )
            raise ReaderFormatError(message)
        coverage[key] = replace(previous, base=count) if category == "base" else replace(previous, current=count)
    return coverage


def read_gene_panel(path: ArtifactFile, *, include_coverage: bool) -> GenePanel:
    """Read scalar panel identity and optionally the spec 0.1.0 gene coverage entries."""
    payload, panel = _payload(path)
    identity = _panel_identity(panel)
    # Gene panels record their specification version beside the panel.
    spec = payload.get("spec_version")
    if isinstance(spec, str) and _public_text(spec):
        identity["spec_version"] = spec
    coverage = (
        _gene_coverage(payload["targets"]) if include_coverage and spec == "0.1.0" and "targets" in payload else {}
    )
    return GenePanel(identity, coverage)


def read_protein_panel(path: ArtifactFile, *, include_targets: bool = True) -> ProteinPanel:
    """Return the protein panel identity and, when requested, targets keyed by ``public_id``.

    Raises
    ------
    ReaderFormatError
        If requested targets are malformed or a ``public_id`` repeats.
    """
    _, panel = _payload(path)
    targets: dict[str, ProteinTarget] = {}
    records = _targets(panel.get("targets"), "payload.panel.targets") if include_targets else ()
    for target in records:
        public_id, long_name, clone, codeword = (
            target.get(key) for key in ("public_id", "long_name", "clone", "codeword_index")
        )
        if not (
            isinstance(public_id, str) and isinstance(long_name, str) and isinstance(clone, str) and _uint64(codeword)
        ):
            message = f"Expected text public_id, long_name, clone and a uint64 codeword_index. Found target {target!r}."
            raise ReaderFormatError(message)

        if public_id in targets:
            message = f"Expected one target per protein. Found duplicate public_id {public_id!r}."
            raise ReaderFormatError(message)
        targets[public_id] = ProteinTarget(long_name, clone, codeword)
    return ProteinPanel(_panel_identity(panel), targets)


def read_metadata(
    layout: XeniumLayout, features: FeatureSelection
) -> tuple[dict[str, JsonValue], GenePanel | None, ProteinPanel | None]:
    """Collect dataset metadata and decode only the requested panel annotations."""
    context = layout.experiment.context
    attrs: dict[str, JsonValue] = {"experiment": dict(layout.experiment.attrs)}
    if layout.metrics is not None:
        with reading(context("metrics_summary.csv"), layout.metrics):
            attrs["metrics_summary"] = read_metrics(layout.metrics)

    def selected(kind: str) -> bool:
        return "table" in layout.requested and (features is None or features == "all" or kind in features)

    gene_panel = protein_panel = None
    if layout.gene_panel is not None:
        with reading(context("gene_panel.json"), layout.gene_panel):
            gene_panel = read_gene_panel(layout.gene_panel, include_coverage=selected("Gene Expression"))
        attrs["gene_panel"] = dict(gene_panel.identity)

    if layout.protein_panel is not None:
        with reading(context("protein_panel.json"), layout.protein_panel):
            protein_panel = read_protein_panel(layout.protein_panel, include_targets=selected("Protein Expression"))
        attrs["protein_panel"] = dict(protein_panel.identity)

    return {key: value for key, value in attrs.items() if value}, gene_panel, protein_panel
