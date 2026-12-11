"""Read Xenium run, metrics and panel metadata into JSON-serializable records."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, cast

import pyarrow as pa
import pyarrow.csv as pacsv

from spatialdata_io.readers._utils.csv.header import csv_errors, csv_header
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.metadata.json import read_json_object
from spatialdata_io.readers.xenium._version import detect_version

if TYPE_CHECKING:
    from collections.abc import Mapping

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.xenium._version import Family

# Path blocks name files inside the bundle and are not dataset metadata. The Xenium
# Ranger command line can contain the producer's local paths.
_EXCLUDED_KEYS = frozenset({"images", "xenium_explorer_files"})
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
    pixel_size: float
    images: Mapping[str, str]
    attrs: Mapping[str, object]

    def context(self, artifact: str) -> ReaderErrorContext:
        """Return the error context of a bundle artifact with the detected format version."""
        return ReaderErrorContext("xenium", artifact, self.version)


@dataclass(frozen=True, slots=True)
class ProteinTarget:
    """Annotation of one protein feature from ``protein_panel.json``."""

    long_name: str
    clone: str
    codeword_index: int


@dataclass(frozen=True, slots=True)
class ProteinPanel:
    """Protein panel identity and per-feature annotations keyed by public feature ID."""

    identity: Mapping[str, object]
    targets: Mapping[str, ProteinTarget]


@dataclass(frozen=True, slots=True)
class GeneCoverage:
    """Vendor gene coverage by the two source categories of a panel."""

    base: int | None = None
    current: int | None = None


@dataclass(frozen=True, slots=True)
class GenePanel:
    """Gene panel identity and coverage keyed by exact (ID, name) pairs."""

    identity: Mapping[str, object]
    coverage: Mapping[tuple[str, str], GeneCoverage]


def _positive(value: object, name: str, path: ArtifactFile, context: ReaderErrorContext) -> float:
    """Read a positive JSON number for a physical size or spacing."""
    # JSON booleans are ints in Python but never a size; strict JSON numbers are finite.
    if isinstance(value, bool) or not isinstance(value, int | float) or value <= 0:
        raise ReaderFormatError(context=context, path=path, found=f"{name} = {value!r}", expected=f"a positive {name}")
    return float(value)


def _object(value: object, name: str, path: ArtifactFile, context: ReaderErrorContext) -> dict[str, object]:
    """Require a named object from metadata already decoded as strict JSON."""
    if not isinstance(value, dict):
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"{name} of type {type(value).__name__}",
            expected=f"{name} as a JSON object",
        )
    # read_json_object builds every JSON object, at any depth, as dict[str, object].
    return cast("dict[str, object]", value)


def read_experiment(path: ArtifactFile) -> Experiment:
    """Read ``experiment.xenium`` once: version, family, pixel size, image entries and attrs.

    Raises
    ------
    ReaderFormatError
        If the file is malformed, ``pixel_size`` is not finite and positive,
        ``analysis_sw_version`` is not text, ``z_step_size`` is not finite and
        positive when present, ``images`` is not an object of text paths, or the
        format version is unsupported.
    """
    context = ReaderErrorContext("xenium", "experiment.xenium")
    experiment = read_json_object(path, context=context)

    software = experiment.get("analysis_sw_version")
    if type(software) is not str:
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"analysis_sw_version = {software!r}",
            expected="a software version string",
        )
    version, family = detect_version(experiment, software, path=path)
    context = replace(context, detected_version=version)

    pixel_size = _positive(experiment.get("pixel_size"), "pixel_size", path, context)
    if "z_step_size" in experiment:
        _positive(experiment["z_step_size"], "z_step_size", path, context)

    images = _object(experiment.get("images", {}), "images", path, context)
    if any(type(value) is not str or not value for value in images.values()):
        raise ReaderFormatError(
            context=context, path=path, found=f"images = {images!r}", expected="nonempty relative image paths"
        )

    attrs = {key: value for key, value in experiment.items() if key not in _EXCLUDED_KEYS}
    if "xenium_ranger" in attrs:
        ranger = _object(attrs["xenium_ranger"], "xenium_ranger", path, context)
        attrs["xenium_ranger"] = {key: ranger[key] for key in _RANGER_KEYS if key in ranger}

    return Experiment(version, family, pixel_size, {key: str(value) for key, value in images.items()}, attrs)


def read_metrics(path: ArtifactFile, *, context: ReaderErrorContext) -> dict[str, object]:
    """Read the one-row ``metrics_summary.csv``; Arrow infers the type of each metric.

    The metric names and their types vary between releases, so no types are
    declared. An empty field is missing (``None``); other fields become int64,
    float64, boolean or text values as Arrow infers them. Dates and times,
    which are not JSON values, keep their text.

    Raises
    ------
    ReaderFormatError
        If the file is not UTF-8 CSV, or is not one unique, nonempty header and
        one record of equal width.
    """
    header = csv_header(path, context=context)
    if "" in header:
        raise ReaderFormatError(
            context=context, path=path, found="empty column name", expected="one nonempty header and one record"
        )
    options = pacsv.ConvertOptions(null_values=[""], strings_can_be_null=True)
    with csv_errors(context=context, path=path):
        table = pacsv.read_csv(path, parse_options=_PARSE, convert_options=options)
        temporal = [field.name for field in table.schema if pa.types.is_temporal(field.type)]
        if temporal:
            options.column_types = dict.fromkeys(temporal, pa.string())
            table = pacsv.read_csv(path, parse_options=_PARSE, convert_options=options)
    if table.num_rows != 1:
        raise ReaderFormatError(
            context=context,
            path=path,
            found=f"{table.num_rows} records with columns {list(header)!r}",
            expected="one nonempty header and one record",
        )
    # Arrow infers binary for text that is not UTF-8.
    binary = [field.name for field in table.schema if pa.types.is_binary(field.type)]
    if binary:
        raise ReaderFormatError(
            context=context, path=path, found=f"metrics {binary!r} that are not UTF-8", expected="UTF-8 text"
        )
    return table.to_pylist()[0]


def _payload(path: ArtifactFile, context: ReaderErrorContext) -> tuple[dict[str, object], dict[str, object]]:
    """Return ``payload`` and ``payload.panel`` of a panel JSON document."""
    document = read_json_object(path, context=context)
    payload = _object(document.get("payload"), "payload", path, context)
    return payload, _object(payload.get("panel"), "payload.panel", path, context)


def _panel_identity(panel: dict[str, object], path: ArtifactFile, context: ReaderErrorContext) -> dict[str, object]:
    """Keep the scalar identity fields of a panel; per-target entries stay unread."""
    identity = _object(panel.get("identity", {}), "panel.identity", path, context)
    values: dict[str, object] = {key: value for key, value in identity.items() if isinstance(value, (str, int, float))}
    return values | {key: panel[key] for key in _PANEL_KEYS if isinstance(panel.get(key), (str, int, float))}


def _gene_coverage(
    values: object, path: ArtifactFile, context: ReaderErrorContext
) -> dict[tuple[str, str], GeneCoverage]:
    """Read uint64 coverage by exact gene ID, name and base or current panel category."""
    if type(values) is not list:
        raise ReaderFormatError(
            context=context, path=path, found="no targets list", expected="payload.targets as a list"
        )

    coverage: dict[tuple[str, str], GeneCoverage] = {}
    for item in values:
        target = _object(item, "target", path, context)
        kind = _object(target.get("type"), "target.type", path, context)
        if kind.get("descriptor") != "gene":
            continue

        data = _object(kind.get("data"), "gene target.type.data", path, context)
        source = _object(target.get("source"), "gene target.source", path, context)
        info = _object(target.get("info"), "gene target.info", path, context)
        identifier, name = data.get("id"), data.get("name")
        category, count = source.get("category"), info.get("gene_coverage")
        if not (
            isinstance(identifier, str)
            and identifier
            and isinstance(name, str)
            and name
            and category in ("base", "current")
            and type(count) is int
            and 0 <= count < 2**64
        ):
            raise ReaderFormatError(
                context=context,
                path=path,
                found=f"gene target {name!r}, ID {identifier!r}, source {category!r}, coverage {count!r}",
                expected="nonempty gene ID and name, a base or current source, and uint64 gene_coverage",
            )

        key = identifier, name
        previous = coverage.get(key, GeneCoverage())
        if (previous.base if category == "base" else previous.current) is not None:
            raise ReaderFormatError(
                context=context,
                path=path,
                found=f"duplicate {category} coverage for gene {name!r} ({identifier})",
                expected="one gene target per ID, name and source category",
            )
        coverage[key] = replace(previous, base=count) if category == "base" else replace(previous, current=count)
    return coverage


def read_gene_panel(path: ArtifactFile, *, include_coverage: bool, context: ReaderErrorContext) -> GenePanel:
    """Read scalar panel identity and optionally the spec 0.1.0 gene coverage entries."""
    payload, panel = _payload(path, context)
    identity = _panel_identity(panel, path, context)
    # Gene panels record their specification version beside the panel.
    spec = payload.get("spec_version")
    if isinstance(spec, str):
        identity["spec_version"] = spec
    coverage = (
        _gene_coverage(payload["targets"], path, context)
        if include_coverage and spec == "0.1.0" and "targets" in payload
        else {}
    )
    return GenePanel(identity, coverage)


def read_protein_panel(path: ArtifactFile, *, context: ReaderErrorContext) -> ProteinPanel:
    """Return the protein panel identity and a 1:1 ``public_id`` target map.

    Raises
    ------
    ReaderFormatError
        If targets are malformed or a ``public_id`` repeats.
    """
    _, panel = _payload(path, context)
    targets_value = panel.get("targets")
    if type(targets_value) is not list:
        raise ReaderFormatError(
            context=context, path=path, found="no targets list", expected="payload.panel.targets as a list"
        )

    targets: dict[str, ProteinTarget] = {}
    for item in targets_value:
        target = _object(item, "target", path, context)
        public_id, long_name, clone, codeword = (
            target.get(key) for key in ("public_id", "long_name", "clone", "codeword_index")
        )
        if not (
            isinstance(public_id, str)
            and isinstance(long_name, str)
            and isinstance(clone, str)
            and type(codeword) is int
            and 0 <= codeword <= 2**64 - 1
        ):
            raise ReaderFormatError(
                context=context,
                path=path,
                found=f"target {target!r}",
                expected="text public_id, long_name, clone and a uint64 codeword_index",
            )
        if public_id in targets:
            raise ReaderFormatError(
                context=context,
                path=path,
                found=f"duplicate public_id {public_id!r}",
                expected="one target per protein",
            )
        targets[public_id] = ProteinTarget(long_name, clone, codeword)
    return ProteinPanel(_panel_identity(panel, path, context), targets)
