"""Discover one MCMICRO sample and bind each measured mask to its source.

Identify the producer from ``qc/params.yml`` or the unique nf-core
``pipeline_info/params_*.json``. Require a choice when both are present.
Keep the other registered IDs to detect ambiguous publication names.

A labsyspharm registration ID retains embedded punctuation. The first
hyphen separates the segmentation method from that ID or a numeric core.
MCQuant takes the mask token before the first dot. Match the entire expected
CSV name so underscores in either identifier remain significant.

Coreograph tissue masks have their own grids. Only resolve artifacts used
by the selection, including calibration parents of corrected images and
crops. Discovery keeps logical names separate from resolved symlinks.

References
----------
- `MCMICRO output directories <https://mcmicro.org/io.html>`_
- `Labsyspharm workflow
  <https://github.com/labsyspharm/mcmicro/blob/65d528e9407f6e32f8d7e7cc3252026a381edf1c/main.nf>`_
- `S3segmenter 1.5.6 mask writers
  <https://github.com/HMS-IDAC/S3segmenter/blob/1.5.6/S3segmenter.py#L535-L549>`_
- `nf-core/mcmicro output <https://nf-co.re/mcmicro/2.0.0/docs/output>`_
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.names import colliding_element_names, sanitize_element_name
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, DatasetRoot
from spatialdata_io.readers._utils.paths.discovery import list_directory
from spatialdata_io.readers.mcmicro._metadata import Workflow, read_nfcore, read_workflow
from spatialdata_io.readers.mcmicro._nfcore import nfcore_pairs
from spatialdata_io.readers.mcmicro._schemas import MARKERS_CONTEXT

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from spatialdata_io.readers._utils.paths.artifacts import PathPolicy
    from spatialdata_io.readers.mcmicro._schemas import PanelFormat

Element = Literal[
    "registered_image", "background_subtracted_image", "core_images", "tissue_masks", "segmentations", "table"
]
_TIFF = (".tif", ".tiff", ".btf")
_CONTEXT = SourceIdentity("mcmicro", "layout")
_PRODUCTS = {
    "cell": "cell",
    "nuclei": "nucleus",
    "nucleus": "nucleus",
    "cyto": "cytoplasm",
    "cellRing": "cell_ring",
    "nucleiRing": "nucleus_ring",
    "cytoRing": "cytoplasm_ring",
}


@dataclass(frozen=True, slots=True)
class Selection:
    """Named products and owners, with omitted products retaining the run defaults."""

    elements: frozenset[Element] | None = None
    dataset_id: str | None = None
    cores: tuple[int, ...] = ()
    methods: tuple[str, ...] = ()

    def require(self, groups: set[tuple[int | None, str]], product: str) -> None:
        """Require only the dimensions named by the caller, including every explicit pair."""
        observed = {(core if self.cores else None, method if self.methods else None) for core, method in groups}
        missing = [(c, m) for c in self.cores or (None,) for m in self.methods or (None,) if (c, m) not in observed]
        if missing:
            message = (
                f"Expected nonempty {product} for every requested group. "
                f"Found missing or empty {product} for core/method {missing}."
            )
            raise ReaderFormatError(message)


@dataclass(frozen=True, slots=True)
class Registration:
    """One logical registration path and the other possible owners in the run."""

    sample: str
    path: Path
    other_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Segmentation:
    """One exact producer mask and its optional selected measurement."""

    method: str
    name: str
    product: str
    compartment: str
    key: str
    path: ArtifactFile
    csv: ArtifactFile | None


@dataclass(frozen=True, slots=True)
class Core:
    """One selected full-resolution crop and its instance masks."""

    number: int
    image: ArtifactFile
    masks: tuple[Segmentation, ...]


@dataclass(frozen=True, slots=True)
class WholeSlide:
    """Instance masks on the effective full-resolution slide."""

    masks: tuple[Segmentation, ...]


@dataclass(frozen=True, slots=True)
class Microarray:
    """Independently selected cores and tissue masks in numeric order."""

    cores: tuple[Core, ...]
    tissue: tuple[tuple[int, ArtifactFile], ...]


@dataclass(frozen=True, slots=True)
class ImageSource:
    """A full-resolution image and its selected channel declaration, if needed."""

    image: ArtifactFile
    panel: ArtifactFile | None
    panel_format: PanelFormat


@dataclass(frozen=True, slots=True)
class Layout:
    """Validated source dependencies for one selected sample."""

    root: DatasetRoot
    workflow: Workflow
    sample: str
    elements: frozenset[Element]
    registration: ImageSource | None
    corrected: ImageSource | None
    sources: WholeSlide | Microarray


def _entries(root: DatasetRoot, name: str, *, required: bool = False) -> list[str]:
    """List visible published names, treating an absent optional directory as empty."""
    with reading(_CONTEXT):
        directory = root.directory(name) if required else root.optional_directory(name)
        return [] if directory is None else [p.name for p in list_directory(directory) if not p.name.startswith(".")]


def _workflow(root: DatasetRoot, pipeline: str | None, selected: set[Element]) -> Workflow:
    """Select one parameter declaration and read only the tool options needed for this request."""
    labs = None
    if pipeline != "nf_core":
        with reading(_CONTEXT):
            if root.optional_directory("qc"):
                labs = root.optional_file("qc/params.yml")

    reports: list[str] = []
    if pipeline != "labsyspharm":
        reports = [
            name for name in _entries(root, "pipeline_info") if name.startswith("params_") and name.endswith(".json")
        ]

    masks = bool(selected & {"segmentations", "table"})
    if labs and not reports:
        with reading(_CONTEXT):
            metadata = root.optional_file("qc/metadata.yml")
        return read_workflow(
            labs,
            masks=masks,
            table="table" in selected,
            cores=masks or "core_images" in selected,
            metadata=metadata,
        )
    if not labs and len(reports) == 1:
        with reading(_CONTEXT):
            report = root.file(Path("pipeline_info") / reports[0])
        return read_nfcore(report, masks=masks)
    message = (
        f"Expected one qc/params.yml or pipeline_info/params_*.json for the selected pipeline. "
        f"Found qc/params.yml present={bool(labs)}, nf-core reports {reports}."
    )
    failure = ReaderFormatError(message)
    add_source_note(failure, _CONTEXT, root.path)
    raise failure


def _sample(root: DatasetRoot, workflow: Workflow, dataset_id: str | None, *, cores: bool) -> Registration:
    """Keep the full registration inventory to detect names that could belong to another sample."""
    directory = "registration/ashlar" if workflow.pipeline == "nf_core" else "registration"
    images = [
        (name.rsplit(".", 1)[0].removesuffix(".ome"), name)
        for name in _entries(root, directory, required=True)
        if name.lower().endswith(_TIFF)
    ]
    matches = [(sample, name) for sample, name in images if sample and (dataset_id is None or sample == dataset_id)]
    if len(matches) != 1 or (workflow.tma and cores and len(images) > 1):
        message = (
            f"Expected one exact dataset_id and unambiguous ownership of numbered cores. "
            f"Found registered IDs {[sample for sample, _ in images]} for dataset_id={dataset_id!r}."
        )
        failure = ReaderFormatError(message)
        add_source_note(failure, _CONTEXT, root.path / directory)
        raise failure
    sample, name = matches[0]
    return Registration(sample, Path(directory) / name, tuple(other for other, _ in images if other != sample))


def _numbered(root: DatasetRoot, directory: str, pattern: str, requested: Sequence[int] | None) -> tuple[int, ...]:
    """Return requested Coreograph IDs in numeric order after checking the inventory."""
    ids = set()
    for name in _entries(root, directory, required=True):
        if name in {"masks", "TMA_MAP.tif", "centroidsY-X.txt"}:
            continue
        match = re.fullmatch(pattern, name)
        if not match:
            message = f"Expected numbered Coreograph files matching {pattern}. Found {name}."
            failure = ReaderFormatError(message)
            add_source_note(failure, _CONTEXT, root.path / directory)
            raise failure
        ids.add(int(match[1]))
    if not ids or (requested and set(requested) - ids):
        message = f"Expected nonempty cores including {requested}. Found cores {sorted(ids)}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _CONTEXT, root.path / directory)
        raise failure
    return tuple(sorted(requested or ids))


def _labs_pairs(
    root: DatasetRoot,
    sample: str,
    cores: tuple[int | None, ...],
    selection: Selection,
    *,
    table: bool,
) -> Iterator[tuple[int | None, str, Path, Path | None]]:
    """Pair labsyspharm masks with MCQuant files by image, method and mask token.

    A CSV can have only one matching mask. After visiting the masks, reject
    unpaired measurements within the selected samples, cores and methods.
    Mask-only reads never need to enumerate the quantification directory.
    """
    methods = selection.methods
    filtered = bool(selection.dataset_id or selection.cores)
    owners = {str(core) if core else sample: core for core in cores}
    csvs = {name for name in _entries(root, "quantification") if name.endswith(".csv")} if table else set()
    paired: set[str] = set()

    for directory in _entries(root, "segmentation"):
        method, sep, owner = directory.partition("-")
        if not sep or not method:
            message = f"Expected <method>-<image>. Found {directory}."
            failure = ReaderFormatError(message)
            add_source_note(failure, _CONTEXT, root.path / "segmentation" / directory)
            raise failure
        if owner not in owners and not filtered:
            message = f"Expected a registered image or numbered core. Found {owner}."
            failure = ReaderFormatError(message)
            add_source_note(failure, _CONTEXT, root.path / "segmentation" / directory)
            raise failure
        if owner not in owners or (methods and method not in methods):
            continue

        for name in _entries(root, f"segmentation/{directory}", required=True):
            if not name.lower().endswith(_TIFF) or name == "spots.ome.tif" or "Outlines." in name:
                continue
            token = name.split(".", 1)[0]
            filename = f"{owner}--{method}_{token}.csv"
            csv = Path("quantification") / filename if filename in csvs else None
            if csv and filename in paired:
                message = "Expected an unambiguous MCQuant mask token. Found multiple matching masks."
                failure = ReaderFormatError(message)
                add_source_note(failure, _CONTEXT, root.path / csv)
                raise failure
            paired.add(filename)
            yield owners[owner], method, Path("segmentation") / directory / name, csv

    for name in sorted(csvs - paired):
        owner, _, rest = name.rpartition("--")
        if (owner in owners or not filtered) and (not methods or any(rest.startswith(f"{m}_") for m in methods)):
            message = "Expected one matching segmentation mask. Found orphan MCQuant CSV."
            failure = ReaderFormatError(message)
            add_source_note(failure, _CONTEXT, root.path / "quantification" / name)
            raise failure


def _product(workflow: Workflow, method: str, path: Path) -> tuple[str, str]:
    """Distinguish the published mask name from the compartment implied by segmentation options."""
    if workflow.pipeline == "nf_core":
        product = {"mesmer": "nucleus", "mccellpose": "cell", "cellpose": "instance"}[method]
        return product, "unknown" if product == "instance" else product
    if method == "cellpose" and path.name.endswith("_cp_masks.tif"):
        return "instance", "unknown"

    name = path.stem.removesuffix(".ome")
    if name not in _PRODUCTS or (name == "nucleus" and method != "mccellpose"):
        message = f"Expected a recognized instance mask product. Found {path.name}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _CONTEXT, path)
        raise failure
    product = _PRODUCTS[name]
    # S3segmenter can write a nuclei-only segmentation under the cell filename.
    if product == "cell" and method not in {"mccellpose", "mesmer"}:
        return product, {"ignoreCytoplasm": "nucleus", "segmentCytoplasm": "cell"}.get(
            workflow.cytoplasm or "", "unknown"
        )
    return product, product


def _masks(
    root: DatasetRoot,
    workflow: Workflow,
    registration: Registration,
    cores: tuple[int | None, ...],
    selection: Selection,
) -> dict[int | None, list[Segmentation]]:
    """Collect selected instance masks in deterministic order by core, method and product.

    A table-only request skips masks without a matching CSV. Selecting
    segmentations also retains unmeasured masks. Reject keys that collide
    after sanitization before reading any mask.
    """
    grouped: dict[int | None, list[Segmentation]] = {number: [] for number in cores}
    selected = selection.elements or {"table", "segmentations"}
    table = "table" in selected
    if not table and "segmentations" not in selected:
        return grouped

    if workflow.pipeline == "nf_core":
        methods = tuple(m for m in workflow.methods if not selection.methods or m in selection.methods)
        pairs = nfcore_pairs(
            root,
            registration.sample,
            cores,
            methods,
            other_ids=registration.other_ids,
            corrected=bool(workflow.correction),
            table=table,
        )
    else:
        sample = registration.sample
        owner = sample + "_backsub" if workflow.correction and not workflow.tma else sample
        pairs = _labs_pairs(root, owner, cores, selection, table=table)

    keys = []
    for core, method, path, csv in pairs:
        if not csv and "segmentations" not in selected:
            continue
        product, compartment = _product(workflow, method, root.path / path)
        with reading(_CONTEXT):
            prefix = f"core_{core}_" if core else ""
            key = sanitize_element_name(
                f"{prefix}{method}_{product}_labels", source="mcmicro: the label name", parameter=None
            )
            keys.append(key)
            grouped[core].append(
                Segmentation(
                    method,
                    path.name,
                    product,
                    compartment,
                    key,
                    root.file(path),
                    root.file(csv) if csv else None,
                )
            )

    if duplicates := colliding_element_names(keys):
        message = f"Expected distinct mask products ignoring case. Found colliding keys {duplicates}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _CONTEXT, root.path)
        raise failure
    for group in grouped.values():
        group.sort(key=lambda mask: (mask.method, mask.product))
    return grouped


def _sources(
    root: DatasetRoot,
    workflow: Workflow,
    registration: Registration,
    selected: set[Element],
    selection: Selection,
) -> WholeSlide | Microarray:
    """Resolve slide masks or numbered TMA crops and their independently selected tissue masks."""
    sample = registration.sample
    core_ids = selection.cores
    defaults = selection.elements is None
    wants_masks = bool(selected & {"segmentations", "table"})
    need_cores = workflow.tma and (wants_masks or "core_images" in selected)

    nf = workflow.pipeline == "nf_core"
    directory = "tma_dearray" if nf else "dearray"
    suffix = ".tif" if nf else ".ome.tif"
    cores = _numbered(root, directory, r"([1-9][0-9]*)" + re.escape(suffix), core_ids) if need_cores else ()
    tissue = (
        _numbered(root, f"{directory}/masks", r"([1-9][0-9]*)_mask\.tif", core_ids)
        if "tissue_masks" in selected
        else ()
    )
    if cores and tissue and cores != tissue and (defaults or "core_images" in selected):
        message = f"Expected matching core and tissue mask IDs. Found cores {cores}, masks {tissue}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _CONTEXT, root.path / directory)
        raise failure

    grouped = _masks(root, workflow, registration, cores or (None,), selection)
    with reading(_CONTEXT, root.path / sample):
        if wants_masks and ((defaults and selection.methods) or (not defaults and "segmentations" in selected)):
            selection.require(
                {(c, m.method) for c, group in grouped.items() for m in group},
                "segmentations",
            )
        if not defaults and "table" in selected:
            selection.require(
                {(c, m.method) for c, group in grouped.items() for m in group if m.csv},
                "table",
            )

    if not workflow.tma:
        return WholeSlide(tuple(grouped[None]))
    with reading(_CONTEXT):
        return Microarray(
            tuple(
                Core(c, root.file(f"{directory}/{c}{suffix}"), tuple(grouped[c]))
                for c in cores
                if grouped[c] or "core_images" in selected
            ),
            tuple((c, root.file(f"{directory}/masks/{c}_mask.tif")) for c in tissue),
        )


def discover_layout(
    path: str | Path,
    *,
    selection: Selection = Selection(),
    pipeline: Literal["labsyspharm", "nf_core"] | None = None,
    markers_file: str | Path | None = None,
    path_policy: PathPolicy = "strict",
) -> Layout:
    """Resolve one registration and the sources needed for the selected products.

    Default outputs follow the producer's TMA and correction flags. Derived
    images and instance masks need the registration grid even when the
    registration itself is omitted. Tissue masks have independent grids.
    """
    with reading(_CONTEXT):
        root = DatasetRoot.open(path, path_policy=path_policy)
    selected: set[Element] = set(selection.elements or ("registered_image", "segmentations", "table"))
    workflow = _workflow(root, pipeline, selected)
    if selection.elements is None:
        if workflow.tma:
            selected.update(("core_images", "tissue_masks"))
        if workflow.correction:
            selected.add("background_subtracted_image")

    if not workflow.tma and (selection.cores or selected & {"core_images", "tissue_masks"}):
        message = "Expected TMA for core selection. Found whole-slide workflow."
        failure = ReaderFormatError(message)
        add_source_note(failure, _CONTEXT, root.path)
        raise failure
    downstream = bool(selected & {"core_images", "table", "segmentations", "background_subtracted_image"})
    needs_correction = "background_subtracted_image" in selected or (downstream and bool(workflow.correction))
    if needs_correction and workflow.correction != "backsub":
        message = f"Expected Backsub enabled for corrected products. Found correction {workflow.correction!r}."
        failure = ReaderFormatError(message)
        add_source_note(failure, _CONTEXT, root.path)
        raise failure

    registration = _sample(
        root,
        workflow,
        selection.dataset_id,
        cores=bool(selected & {"core_images", "tissue_masks", "segmentations", "table"}),
    )
    sample = registration.sample
    sources = _sources(root, workflow, registration, selected, selection)

    nf = workflow.pipeline == "nf_core"
    corrected = None
    original = None
    panel_format: PanelFormat = "nf_core" if nf else "markers"
    panels = bool(selected & {"core_images", "table", "background_subtracted_image"})
    if needs_correction:
        prefix = "backsub" if nf else "background"
        with reading(_CONTEXT):
            image = root.file(f"{prefix}/{sample}_backsub.ome.tif")
        reduced = None
        if panels:
            with reading(MARKERS_CONTEXT):
                reduced = root.file(
                    f"backsub/{sample}_backsub.csv" if nf else "background/markers_bs.csv",
                )
        corrected = ImageSource(image, reduced, "nf_core_backsub" if nf else "markers")

    if markers_file is not None:
        with reading(MARKERS_CONTEXT):
            original = root.caller_file(markers_file)
    elif "registered_image" in selected or (panels and not corrected):
        panel_format = "prelude" if nf else "markers"
        with reading(MARKERS_CONTEXT):
            original = root.file("prelude/markers_markersheet_mqc.tsv" if nf else "markers.csv")

    with reading(_CONTEXT):
        parent = (
            ImageSource(root.file(registration.path), original, panel_format)
            if downstream or "registered_image" in selected
            else None
        )
    return Layout(root, workflow, sample, frozenset(selected), parent, corrected, sources)
