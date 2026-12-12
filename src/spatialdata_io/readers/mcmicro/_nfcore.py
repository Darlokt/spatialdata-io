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

from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths.discovery import list_directory

if TYPE_CHECKING:
    from collections.abc import Iterator

    from spatialdata_io.readers._utils.paths.artifacts import DatasetRoot

_CONTEXT = ReaderErrorContext("mcmicro", "nf-core segmentation and MCQuant")


def _names(root: DatasetRoot, relative: Path) -> set[str]:
    """Collect published filenames, allowing an optional output tree to be absent."""
    for parent in reversed(relative.parents[:-1]):
        if root.optional_directory(parent, context=_CONTEXT) is None:
            return set()
    directory = root.optional_directory(relative, context=_CONTEXT)
    return {entry.name for entry in list_directory(directory, context=_CONTEXT)} if directory else set()


def _one(root: DatasetRoot, directory: Path, names: set[str], expected: set[str]) -> Path | None:
    """Select the sole matching publication name or return None for an absent artifact."""
    matches = names & expected
    if len(matches) > 1:
        raise ReaderFormatError(
            context=_CONTEXT,
            path=root.path / directory,
            found=f"competing files {sorted(matches)}",
            expected="one published artifact per measurement",
        )
    return directory / next(iter(matches)) if matches else None


def _candidates(method: str, sample: str, core: int | None, *, corrected: bool) -> tuple[set[str], set[str]]:
    """Derive accepted mask and CSV basenames before and after the workflow's publication renames."""
    owner = sample if core is None else f"{sample}_{core}"
    image = sample + ("_backsub" if corrected else "") if core is None else str(core)
    token = f"{owner}_mask"
    if method == "cellpose":
        raw = f"{image}.ome_cp_masks.tif" if core is None else f"{image}_cp_masks.tif"
        masks = {raw, f"{owner}_mask.tif"}
        token = raw.split(".", 1)[0]
    else:
        suffix = ".ome.tif" if method == "mccellpose" else ".tif"
        masks = {token + suffix}
    return masks, {f"{owner}.csv", f"{image}_{token}.csv"}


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
            raise ReaderFormatError(
                context=_CONTEXT,
                path=directory / name,
                found=f"image core {match[1]} and mask core {match[2]}",
                expected="the same core in both MCQuant inputs",
            )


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
        if cores != (None,):
            _check_core_tokens(root.path / quant, csvs, sample, cores, method)

        for core in cores:
            images, measurements = _candidates(method, sample, core, corrected=corrected)
            mask = _one(root, seg, masks, images)
            csv = _one(root, quant, csvs, measurements)

            for other in other_ids:
                other_masks, other_csvs = _candidates(method, other, None, corrected=corrected)
                if (mask and mask.name in other_masks) or (csv and csv.name in other_csvs):
                    raise ReaderFormatError(
                        context=_CONTEXT,
                        path=root.path,
                        found=f"{mask} or {csv} shared by {sample!r} and {other!r}",
                        expected="a unique sample for each published name",
                    )

            if mask:
                yield core, method, mask, csv
            elif csv:
                raise ReaderFormatError(
                    context=_CONTEXT,
                    path=root.path / csv,
                    found="orphan MCQuant file",
                    expected=f"one of {sorted(images)}",
                )
