"""Pair nf-core/mcmicro masks and MCQuant files by their exact publication names.

The workflow passes the sample (or sample plus core) to each segmenter.
MCQuant also sees the original input basenames. Apply the publication
renames only after forming the pre-publication names. Cellpose flows and
other diagnostics never enter the mask inventory.

For example, the published TEST1 whole slide has ``TEST1_mask.ome.tif``
and ``TEST1.csv`` for MCCellpose. The reader also accepts retained composite
names such as ``1_TEST1_1_mask.csv`` for Mesmer. Both core tokens must agree.
Reject a name that another registered sample could also have produced.

References
----------
- `nf-core/mcmicro 2.0.0 segmentation and quantification
  <https://github.com/nf-core/mcmicro/blob/2.0.0/workflows/mcmicro.nf#L127-L189>`_
- `Output directories and renaming rules
  <https://github.com/nf-core/mcmicro/blob/2.0.0/conf/modules.config#L51-L105>`_
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.paths.discovery import list_directory, optional_unique_path

if TYPE_CHECKING:
    from collections.abc import Iterator

    from spatialdata_io.readers._utils.paths.artifacts import DatasetRoot

NFCORE_PRODUCTS = {"mesmer": "nucleus", "mccellpose": "cell", "cellpose": "instance"}
_CONTEXT = SourceIdentity("mcmicro", "nf-core segmentation and MCQuant")


def _names(root: DatasetRoot, relative: Path) -> set[str]:
    """Collect published filenames, allowing an optional output tree to be absent."""
    with reading(_CONTEXT):
        for parent in reversed(relative.parents[:-1]):
            if root.optional_directory(parent) is None:
                return set()
        directory = root.optional_directory(relative)
        return {entry.name for entry in list_directory(directory)} if directory else set()


def _one(directory: Path, matches: set[str]) -> Path | None:
    """Select the sole matching publication name or return None for an absent artifact."""
    with reading(_CONTEXT):
        return optional_unique_path((directory / name for name in matches), search_path=directory)


def _candidates(method: str, sample: str, core: int | None, *, corrected: bool) -> tuple[set[str], set[str]]:
    """Derive accepted mask and CSV basenames before and after the workflow's publication renames."""
    owner = sample if core is None else f"{sample}_{core}"
    image = sample + ("_backsub" if corrected else "") if core is None else str(core)
    suffix = ".ome.tif" if method == "mccellpose" else ".tif"
    published = f"{owner}_mask{suffix}"
    raw = published
    if method == "cellpose":
        raw = f"{image}.ome_cp_masks.tif" if core is None else f"{image}_cp_masks.tif"
    # MCQuant truncates the mask basename at the first dot, even inside a sample ID.
    token = raw.partition(".")[0]
    csvs = {f"{owner}.csv", f"{image}_{token}.csv"}
    if method != "cellpose":
        # Also recognize retained composites with the complete owner token.
        csvs.add(f"{image}_{owner}_mask.csv")
    return {raw, published}, csvs


def _check_core_tokens(
    directory: Path, names: set[str], sample: str, cores: tuple[int | None, ...], method: str
) -> None:
    """Require the image and mask parts of a composite MCQuant filename to name the same core."""
    selected = {str(core) for core in cores}
    mask = r"([0-9]+)_cp_masks" if method == "cellpose" else rf"{re.escape(sample)}_([0-9]+)_mask"
    composite = re.compile(rf"([0-9]+)_{mask}\.csv")
    for name in sorted(names):
        match = composite.fullmatch(name)
        if match and match[1] != match[2] and selected.intersection(match.groups()):
            message = (
                f"Expected the same core in both MCQuant inputs. Found image core {match[1]} and mask core {match[2]}."
            )
            failure = ReaderFormatError(message)
            add_source_note(failure, _CONTEXT, directory / name)
            raise failure


def nfcore_pairs(  # noqa: PLR0913, RUF100 - Explicit source identities and publication choices.
    root: DatasetRoot,
    sample: str,
    cores: tuple[int | None, ...],
    methods: tuple[str, ...],
    *,
    other_ids: tuple[str, ...],
    corrected: bool,
    table: bool,
) -> Iterator[tuple[int | None, str, Path, Path | None]]:
    """Yield each selected mask with its optional MCQuant file.

    Reject orphan measurements, inconsistent core numbers and names that
    another registration in the run could also have produced.
    """
    for method in methods:
        seg = Path("segmentation") / ("deepcell_mesmer" if method == "mesmer" else method)
        quant = Path("quantification/mcquant") / method
        masks = _names(root, seg)
        csvs = _names(root, quant) if table else set()
        if csvs and cores != (None,):
            _check_core_tokens(root.path / quant, csvs, sample, cores, method)

        for core in cores:
            images, measurements = _candidates(method, sample, core, corrected=corrected)
            mask = _one(root.path / seg, masks & images)
            csv = _one(root.path / quant, csvs & measurements)

            for other in other_ids:
                other_masks, other_csvs = _candidates(method, other, None, corrected=corrected)
                if (mask and mask.name in other_masks) or (csv and csv.name in other_csvs):
                    message = (
                        f"Expected a unique sample for each published name. "
                        f"Found {mask} or {csv} shared by {sample!r} and {other!r}."
                    )
                    failure = ReaderFormatError(message)
                    add_source_note(failure, _CONTEXT, root.path)
                    raise failure

            if mask:
                yield core, method, mask, csv
            elif csv:
                message = f"Expected one of {sorted(images)}. Found orphan MCQuant file."
                failure = ReaderFormatError(message)
                add_source_note(failure, _CONTEXT, csv)
                raise failure
