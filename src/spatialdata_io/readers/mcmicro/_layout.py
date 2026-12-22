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
from typing import TYPE_CHECKING, Literal, get_args

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, reading
from spatialdata_io.readers._utils.names import colliding_element_names, sanitize_element_name
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, DatasetRoot
from spatialdata_io.readers._utils.paths.discovery import list_directory
from spatialdata_io.readers.mcmicro._metadata import Workflow, read_nfcore, read_workflow
from spatialdata_io.readers.mcmicro._nfcore import NFCORE_PRODUCTS, nfcore_pairs
from spatialdata_io.readers.mcmicro._schemas import MARKERS_CONTEXT

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from spatialdata_io.readers._utils.paths.artifacts import PathPolicy
    from spatialdata_io.readers.mcmicro._schemas import PanelFormat

Element = Literal[
    "registered_image", "background_subtracted_image", "core_images", "tissue_masks", "segmentations", "table"
]
MASK_PRODUCTS = frozenset({"segmentations", "table"})
CROP_PRODUCTS = MASK_PRODUCTS | {"core_images"}
CORE_PRODUCTS = CROP_PRODUCTS | {"tissue_masks"}
PANEL_PRODUCTS = frozenset({"registered_image", "background_subtracted_image", "core_images", "table"})
_ALL = frozenset[Element](get_args(Element))
_TIFF = (".tif", ".tiff", ".btf")
_CONTEXT = SourceIdentity("mcmicro", "layout")
_S3_PRODUCTS = {"cell": "cell", "nuclei": "nucleus", "cyto": "cytoplasm"}


@dataclass(frozen=True, slots=True)
class Selection:
    """An empty required set follows the workflow defaults, including for ``"all"``."""

    required: frozenset[Element] = frozenset()
    dataset_id: str | None = None
    cores: tuple[int, ...] = ()
    methods: tuple[str, ...] = ()

    @property
    def products(self) -> frozenset[Element]:
        """Consider every family until the workflow rules out correction or cores."""
        return self.required or _ALL

    def require(self, masks: Iterable[Segmentation], product: str) -> None:
        """Require only the dimensions named by the caller, including every explicit pair."""
        observed = {(m.core if self.cores else None, m.method if self.methods else None) for m in masks}
        for core in self.cores or (None,):
            for method in self.methods or (None,):
                if (core, method) not in observed:
                    message = f"Missing or empty {product} for requested core/method {(core, method)}."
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

    core: int | None
    method: str
    name: str
    product: str
    compartment: str
    key: str
    path: ArtifactFile
    csv: ArtifactFile | None


@dataclass(frozen=True, slots=True)
class WholeSlide:
    """Instance masks on the effective full-resolution slide."""

    masks: tuple[Segmentation, ...]


@dataclass(frozen=True, slots=True)
class Microarray:
    """Independently selected cores and tissue masks in numeric order."""

    masks: tuple[Segmentation, ...]
    cores: tuple[tuple[int, ArtifactFile], ...]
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
    selection: Selection
    registration: ImageSource | None
    corrected: ImageSource | None
    sources: WholeSlide | Microarray


def _entries(root: DatasetRoot, name: str, *, required: bool = False) -> list[str]:
    """List visible published names, treating an absent optional directory as empty."""
    with reading(_CONTEXT):
        directory = root.directory(name) if required else root.optional_directory(name)
        return [] if directory is None else [p.name for p in list_directory(directory) if not p.name.startswith(".")]


def _workflow(root: DatasetRoot, pipeline: str | None, selected: frozenset[Element]) -> Workflow:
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

    masks = bool(selected & MASK_PRODUCTS)
    if labs and not reports:
        with reading(_CONTEXT):
            metadata = root.optional_file("qc/metadata.yml")
        return read_workflow(
            labs,
            masks=masks,
            table="table" in selected,
            cores=bool(selected & CROP_PRODUCTS),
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
    with reading(_CONTEXT, root.path):
        raise ReaderFormatError(message)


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
        with reading(_CONTEXT, root.path / directory):
            raise ReaderFormatError(message)
    sample, name = matches[0]
    return Registration(sample, Path(directory) / name, tuple(other for other, _ in images if other != sample))


def _numbered(root: DatasetRoot, directory: str, suffix: str, requested: tuple[int, ...]) -> tuple[int, ...]:
    """Select numbered Coreograph outputs, ignoring unnumbered QC and sidecars."""
    names = _entries(root, directory, required=True)
    pattern = re.compile(r"([1-9][0-9]*)" + re.escape(suffix))
    ids: set[int] = set()
    with reading(_CONTEXT, root.path / directory):
        for name in names:
            if not re.match(r"[+-]?\d", name):
                continue
            if not (match := pattern.fullmatch(name)):
                message = f"Expected numbered Coreograph files <n>{suffix}. Found {name}."
                raise ReaderFormatError(message)
            ids.add(int(match[1]))
        if not ids or not ids.issuperset(requested):
            message = f"Expected nonempty cores including {requested}. Found cores {sorted(ids)}."
            raise ReaderFormatError(message)
    return tuple(sorted(requested or ids))


def _instance_candidate(name: str) -> bool:
    """Exclude S3 spot masks and outline previews by product stem."""
    stem = Path(name).stem.removesuffix(".ome")
    return name.lower().endswith(_TIFF) and stem != "spots" and not stem.endswith("Outlines")


def _labs_pairs(
    root: DatasetRoot,
    sample: str,
    cores: tuple[int | None, ...],
    selection: Selection,
) -> Iterator[tuple[int | None, str, Path, Path | None]]:
    """Pair labsyspharm masks with MCQuant files by image, method and mask token.

    A CSV can have only one matching mask. After visiting the masks, reject
    unpaired measurements within the selected samples, cores and methods.
    Mask-only reads never need to enumerate the quantification directory.
    """
    methods = selection.methods
    table = "table" in selection.products
    filtered = bool(selection.dataset_id or selection.cores)
    owners = {str(core) if core else sample: core for core in cores}
    csvs = {name for name in _entries(root, "quantification") if name.endswith(".csv")} if table else set()
    paired: set[str] = set()

    for directory in _entries(root, "segmentation"):
        method, sep, owner = directory.partition("-")
        with reading(_CONTEXT, root.path / "segmentation" / directory):
            if not sep or not method:
                message = f"Expected <method>-<image>. Found {directory}."
                raise ReaderFormatError(message)
            if owner not in owners and not filtered:
                message = f"Expected a registered image or numbered core. Found {owner}."
                raise ReaderFormatError(message)
        if owner not in owners or (methods and method not in methods):
            continue

        for name in _entries(root, f"segmentation/{directory}", required=True):
            if not _instance_candidate(name):
                continue
            token = name.split(".", 1)[0]
            filename = f"{owner}--{method}_{token}.csv"
            csv = Path("quantification") / filename if filename in csvs else None
            if csv and filename in paired:
                with reading(_CONTEXT, root.path / csv):
                    message = "Expected an unambiguous MCQuant mask token. Found multiple matching masks."
                    raise ReaderFormatError(message)
            paired.add(filename)
            yield owners[owner], method, Path("segmentation") / directory / name, csv

    for name in sorted(csvs - paired):
        owner, _, rest = name.rpartition("--")
        if (owner in owners or not filtered) and (not methods or any(rest.startswith(f"{m}_") for m in methods)):
            message = "Expected one matching segmentation mask. Found orphan MCQuant CSV."
            with reading(_CONTEXT, root.path / "quantification" / name):
                raise ReaderFormatError(message)


def _product(workflow: Workflow, method: str, path: Path) -> tuple[str, str]:
    """Distinguish the published mask name from the compartment implied by segmentation options."""
    if workflow.pipeline == "nf_core":
        product = NFCORE_PRODUCTS[method]
        return product, "unknown" if product == "instance" else product
    if method == "cellpose" and path.name.endswith("_cp_masks.tif"):
        return "instance", "unknown"

    name = path.stem.removesuffix(".ome")
    if name == "nucleus" and method == "mccellpose":
        return "nucleus", "nucleus"
    base = name.removesuffix("Ring")
    if base not in _S3_PRODUCTS:
        message = f"Expected a recognized instance mask product. Found {path.name}."
        raise ReaderFormatError(message)
    product = _S3_PRODUCTS[base]
    if base != name:
        product += "_ring"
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
) -> tuple[Segmentation, ...]:
    """Collect selected instance masks in deterministic order by core, method and product.

    A table-only request skips masks without a matching CSV. Selecting
    segmentations also retains unmeasured masks. Reject keys that collide
    after sanitization before reading any mask.
    """
    selected = selection.products
    if selected.isdisjoint(MASK_PRODUCTS):
        return ()

    if workflow.pipeline == "nf_core":
        methods = tuple(m for m in workflow.methods if not selection.methods or m in selection.methods)
        pairs = nfcore_pairs(
            root,
            registration.sample,
            cores,
            methods,
            other_ids=registration.other_ids,
            corrected=bool(workflow.correction),
            table="table" in selected,
        )
    else:
        sample = registration.sample
        owner = sample + "_backsub" if workflow.correction and not workflow.tma else sample
        pairs = _labs_pairs(root, owner, cores, selection)

    masks = []
    for core, method, path, csv in pairs:
        if not csv and "segmentations" not in selected:
            continue
        with reading(_CONTEXT, root.path / path):
            product, compartment = _product(workflow, method, path)
            prefix = f"core_{core}_" if core else ""
            key = sanitize_element_name(
                f"{prefix}{method}_{product}_labels", source="mcmicro: the label name", parameter=None
            )
        with reading(_CONTEXT):
            mask_file = root.file(path)
            measurement = root.file(csv) if csv else None
        masks.append(Segmentation(core, method, path.name, product, compartment, key, mask_file, measurement))

    with reading(_CONTEXT, root.path):
        if duplicates := colliding_element_names(mask.key for mask in masks):
            message = f"Expected distinct mask products ignoring case. Found colliding keys {duplicates}."
            raise ReaderFormatError(message)
        if "segmentations" in selected and (selection.required or selection.methods):
            selection.require(masks, "segmentations")
        if "table" in selection.required:
            selection.require((m for m in masks if m.csv), "table")
    masks.sort(key=lambda m: (m.core or 0, m.method, m.product))
    return tuple(masks)


def _sources(
    root: DatasetRoot,
    workflow: Workflow,
    registration: Registration,
    selection: Selection,
) -> WholeSlide | Microarray:
    """Resolve slide masks or numbered TMA crops and their independently selected tissue masks."""
    if not workflow.tma:
        return WholeSlide(_masks(root, workflow, registration, (None,), selection))

    selected = selection.products
    nf = workflow.pipeline == "nf_core"
    directory = "tma_dearray" if nf else "dearray"
    suffix = ".tif" if nf else ".ome.tif"
    cores = _numbered(root, directory, suffix, selection.cores) if selected & CROP_PRODUCTS else ()
    tissue = _numbered(root, f"{directory}/masks", "_mask.tif", selection.cores) if "tissue_masks" in selected else ()
    if "core_images" in selected and tissue and cores != tissue:
        message = f"Expected matching core and tissue mask IDs. Found cores {cores}, masks {tissue}."
        with reading(_CONTEXT, root.path / directory):
            raise ReaderFormatError(message)

    masks = _masks(root, workflow, registration, cores, selection)
    if "core_images" not in selected:
        cores = tuple(dict.fromkeys(mask.core for mask in masks if mask.core is not None))
    with reading(_CONTEXT):
        return Microarray(
            masks,
            tuple((c, root.file(f"{directory}/{c}{suffix}")) for c in cores),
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
    selected = selection.products
    workflow = _workflow(root, pipeline, selected)
    downstream = selected.difference(("registered_image", "tissue_masks"))
    needs_correction = "background_subtracted_image" in selection.required or bool(downstream and workflow.correction)
    with reading(_CONTEXT, root.path):
        if not workflow.tma and (selection.cores or selection.required & {"core_images", "tissue_masks"}):
            message = "Expected TMA for core selection. Found whole-slide workflow."
            raise ReaderFormatError(message)
        if needs_correction and workflow.correction != "backsub":
            message = f"Expected Backsub enabled for corrected products. Found correction {workflow.correction!r}."
            raise ReaderFormatError(message)

    registration = _sample(root, workflow, selection.dataset_id, cores=bool(selected & CORE_PRODUCTS))
    sample = registration.sample
    sources = _sources(root, workflow, registration, selection)

    nf = workflow.pipeline == "nf_core"
    corrected = None
    original = None
    panel_format: PanelFormat = "nf_core" if nf else "markers"
    panels = bool(downstream & PANEL_PRODUCTS)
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
    return Layout(root, workflow, sample, selection, parent, corrected, sources)
