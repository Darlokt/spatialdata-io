"""Read MCMICRO workflow declarations and channel panels.

Read ``workflow.tma`` and ``workflow.background`` from ``qc/params.yml`` or
``tma_dearray`` and ``backsub`` from the nf-core parameter JSON. Keep the
declared tool options needed for mask identity and MCQuant column roles.
Compose YAML into inert nodes so unrelated module commands and recursive
aliases are never evaluated. Only the options needed for selected products
are interpreted. The nf-core MultiQC marker report is a long TSV. Reconstruct plane order
from numeric ``row_id`` values and ignore its diagnostic symbols.

References
----------
- `Labsyspharm workflow defaults
  <https://github.com/labsyspharm/mcmicro/blob/65d528e9407f6e32f8d7e7cc3252026a381edf1c/config/defaults.yml>`_
- `nf-core/mcmicro 2.0.0 marker report
  <https://github.com/nf-core/mcmicro/blob/2.0.0/bin/summary_markersheet.py>`_
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import yaml

from spatialdata_io.readers._utils.csv.header import csv_header
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.metadata.json import read_json_object
from spatialdata_io.readers.mcmicro._schemas import (
    MARKERS_CONTEXT,
    MarkerPanel,
    marker_types,
    normalize_markers,
    report_panel,
)

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers.mcmicro._schemas import PanelFormat

_CONTEXT = SourceIdentity("mcmicro", "workflow parameters")


@dataclass(frozen=True, slots=True)
class Workflow:
    """Producer declarations with scientific meaning for the selected run."""

    pipeline: Literal["labsyspharm", "nf_core"]
    tma: bool
    correction: str | None
    methods: tuple[str, ...] = ()
    cytoplasm: str | None = None
    quantification: str = ""
    revision: str | None = None


def _yaml(path: ArtifactFile) -> yaml.Node:
    """Parse one parameter document as inert YAML nodes without constructing tagged objects."""
    try:
        with path.open(encoding="utf-8-sig") as source:
            node = yaml.compose(source, Loader=yaml.SafeLoader)
    except OSError as error:
        add_source_note(error, _CONTEXT, path)
        raise
    except UnicodeDecodeError as error:
        message = "Expected UTF-8 YAML. Found invalid UTF-8."
        failure = ReaderFormatError(message)
        add_source_note(failure, _CONTEXT, path)
        raise failure from error
    except (yaml.YAMLError, RecursionError) as error:
        message = f"Expected one YAML document. Found malformed YAML: {error}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _CONTEXT, path)
        raise failure from error
    if node is None:
        message = "Expected a mapping. Found an empty document."
        failure = ReaderFormatError(message)
        add_source_note(failure, _CONTEXT, path)
        raise failure
    return node


def _member(node: yaml.Node | None, key: str, path: ArtifactFile, *, required: bool = False) -> yaml.Node | None:
    """Reject duplicate declarations before interpreting a selected workflow key."""
    if node is None and not required:
        return None
    with reading(_CONTEXT, path):
        if not isinstance(node, yaml.MappingNode):
            message = f"Expected a mapping. Found non-mapping for {key!r}."
            raise ReaderFormatError(message)
        values = [v for k, v in node.value if isinstance(k, yaml.ScalarNode) and k.value == key]
        if len(values) > 1 or (required and not values):
            message = f"Expected exactly one {key!r} entry. Found {len(values)} {key!r} entries."
            raise ReaderFormatError(message)
    return values[0] if values else None


def _flag(node: yaml.Node | None, key: str, path: ArtifactFile) -> bool:
    """Require a YAML boolean for TMA mode and treat omitted optional flags as false."""
    flag = _member(node, key, path, required=key == "tma")
    if flag is None:
        return False
    if isinstance(flag, yaml.ScalarNode) and flag.tag == "tag:yaml.org,2002:bool":
        value = yaml.SafeLoader.bool_values.get(flag.value.lower())
        if value is not None:
            return value
    message = f"Expected a boolean workflow.{key}. Found workflow.{key} tagged {flag.tag}."
    failure = ReaderFormatError(message)
    add_source_note(failure, _CONTEXT, path)
    raise failure


def _text(node: yaml.Node | None, key: str, path: ArtifactFile) -> str:
    """Return an optional scalar tool setting verbatim, using empty text when absent."""
    value = _member(node, key, path)
    if value is None:
        return ""
    if not isinstance(value, yaml.ScalarNode):
        message = f"Expected a literal option string. Found {key} tagged {value.tag}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _CONTEXT, path)
        raise failure
    return value.value


def read_workflow(
    path: ArtifactFile,
    *,
    masks: bool = True,
    table: bool = True,
    cores: bool = True,
    metadata: ArtifactFile | None = None,
) -> Workflow:
    """Read the labsyspharm workflow flags and selected tool settings.

    The cytoplasm option determines mask meaning, and MCQuant options
    identify generated columns. Keep only a portable release identifier
    from the optional run metadata.
    """
    root = _yaml(path)
    workflow = _member(root, "workflow", path, required=True)
    tma = _flag(workflow, "tma", path)
    correction = (
        (_text(workflow, "background-method", path) or "backsub") if _flag(workflow, "background", path) else None
    )
    options = _member(root, "options", path) if masks or table or (tma and cores) else None
    if tma and cores and "--outputChan" in _text(options, "coreograph", path):
        message = "Expected an all-channel core. Found Coreograph --outputChan."
        failure = ReaderFormatError(message)
        add_source_note(failure, _CONTEXT, path)
        raise failure

    mode = None
    if masks:
        args = _text(options, "s3seg", path)
        match = re.search(r"(?:^|\s)--segmentCytoplasm[= ]+(\w+)", args)
        if match:
            mode = match[1]
        elif "--segmentCytoplasm" not in args:
            watershed = _member(_member(root, "modules", path), "watershed", path)
            if _text(watershed, "name", path) == "s3seg" and _text(watershed, "version", path) == "1.5.6":
                mode = "ignoreCytoplasm"

    revision = None
    if metadata is not None:
        candidate = _text(_yaml(metadata), "githubTag", metadata)
        if re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}", candidate) and candidate.lower() not in {
            "null",
            "none",
            "unknown",
        }:
            revision = candidate

    return Workflow(
        "labsyspharm",
        tma,
        correction,
        cytoplasm=mode,
        quantification=_text(options, "mcquant", path) if table else "",
        revision=revision,
    )


def read_nfcore(path: ArtifactFile, *, masks: bool) -> Workflow:
    """Read the nf-core flags without following any paths in the run report."""
    with reading(_CONTEXT, path):
        report = read_json_object(path)
        tma, backsub = report.get("tma_dearray"), report.get("backsub")
        if not isinstance(tma, bool) or not isinstance(backsub, bool):
            message = f"Expected two JSON booleans. Found tma_dearray={tma!r}, backsub={backsub!r}."
            raise ReaderFormatError(message)

        methods = ()
        if masks:
            raw = report.get("segmentation")
            if not isinstance(raw, str):
                message = f"Expected comma-separated segmenters. Found segmentation={raw!r}."
                raise ReaderFormatError(message)
            methods = tuple(raw.split(",")) if raw else ()
            if len(set(methods)) != len(methods) or set(methods) - {"cellpose", "mesmer", "mccellpose"}:
                message = f"Expected unique cellpose, mesmer or mccellpose methods. Found segmentation={raw!r}."
                raise ReaderFormatError(message)
    return Workflow("nf_core", tma, "backsub" if backsub else None, methods)


def read_markers(path: ArtifactFile, *, panel_format: PanelFormat = "markers") -> MarkerPanel:
    """Read a wide CSV or project the nf-core report into one row per plane."""
    report = panel_format == "prelude"
    delimiter = "\t" if report else ","
    with reading(MARKERS_CONTEXT, path), open_csv_stream(path) as source:
        columns = csv_header(source, delimiter=delimiter)
        types = (
            pa.schema([("row_id", pa.uint64()), ("variable_name", pa.string()), ("value", pa.string())])
            if report
            else marker_types(columns)
        )
        source.seek(0)
        table = pacsv.read_csv(
            source,
            parse_options=pacsv.ParseOptions(delimiter=delimiter, newlines_in_values=True),
            convert_options=pacsv.ConvertOptions(
                column_types=types, include_columns=types.names, null_values=[], strings_can_be_null=False
            ),
        )

    frame = table.to_pandas(types_mapper=pd.ArrowDtype)
    if report:
        with reading(MARKERS_CONTEXT, path):
            frame = report_panel(frame)
    with reading(MARKERS_CONTEXT, path):
        return normalize_markers(frame, panel_format=panel_format)
