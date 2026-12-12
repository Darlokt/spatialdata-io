"""Associate CODEX regional images with explicit label paths and XY registrations.

A single path binds to the sole selected image. Multiple masks use CODEX
region keys. Exclude generic TIFF aliases during discovery while reserving
QPTIFF entries for identity checks on the selected scan. The result holds
validated paths and immutable XY coefficients. Pixels remain unread.
This explicit association is a reader policy for separately supplied masks.

References
----------
- `Akoya, CODEX Processor outputs
  <https://help.codex.bio/codex/processor/technical-notes/expected-output>`_
"""

from __future__ import annotations

from collections.abc import Mapping
from os.path import realpath
from pathlib import Path
from typing import TYPE_CHECKING

from spatialdata.transformations import Affine

from spatialdata_io.readers._akoya._labels import MaskSource
from spatialdata_io.readers._akoya._transforms import validate_xy_affine

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence
    from collections.abc import Set as AbstractSet

    from spatialdata_io.readers._utils.errors import ReaderErrorContext
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, DatasetRoot


def resolve_mask_files(
    root: DatasetRoot, labels: str | Path | Mapping[str, str | Path] | None, *, context: ReaderErrorContext
) -> dict[str | None, ArtifactFile]:
    """Resolve caller paths against the dataset root before discovering image candidates."""
    if labels is None:
        return {}
    if isinstance(labels, (str, Path)):
        return {None: root.caller_file(labels, context=context)}
    if not isinstance(labels, Mapping):
        message = "labels must be a file path or a mapping from region names to paths."
        raise TypeError(message)
    if not labels or any(not isinstance(region, str) or not region.strip() for region in labels):
        message = "labels requires at least one nonempty region name."
        raise ValueError(message)
    return {region: root.caller_file(path, context=context) for region, path in labels.items()}


def exclude_mask_files(candidates: Iterable[Path], mask_targets: AbstractSet[Path]) -> Iterator[Path]:
    """Keep mask files and symlink aliases out of image discovery."""
    directories: dict[Path, Path] = {}
    for path in candidates:
        parent = path.parent
        if parent not in directories:
            directories[parent] = Path(realpath(parent))
        target = directories[parent] / path.name
        if target.is_symlink():
            # A broken or circular link can remain a candidate until it is selected.
            target = Path(realpath(target))
        if path.name.lower().endswith(".qptiff") or target not in mask_targets:
            yield path


def bind_masks(
    files: Mapping[str | None, ArtifactFile],
    labels_to_image: Affine | Mapping[str, Affine] | None,
    *,
    image_regions: Sequence[str],
    region_count: int,
) -> dict[str, MaskSource]:
    """Associate masks and optional XY registrations with the selected primary images."""
    if None in files:
        if region_count != 1 or len(image_regions) != 1:
            message = (
                "A single labels path requires one selected region with an image. For several regions use a mapping."
            )
            raise ValueError(message)
        named = {image_regions[0]: files[None]}
    else:
        named = {key: file for key, file in files.items() if key is not None}
    if unknown := named.keys() - image_regions:
        message = f"labels references regions without selected images: {sorted(unknown)}."
        raise ValueError(message)

    if labels_to_image is None:
        registrations: dict[str, Affine] = {}
    elif isinstance(labels_to_image, Affine):
        if len(named) != 1:
            message = "A single labels_to_image affine requires exactly one mask."
            raise ValueError(message)
        registrations = {next(iter(named)): labels_to_image}
    elif isinstance(labels_to_image, Mapping):
        if not labels_to_image or any(key not in named for key in labels_to_image):
            message = "labels_to_image keys must identify supplied masks."
            raise ValueError(message)
        registrations = dict(labels_to_image)
    else:
        message = "labels_to_image must be an XY Affine or a mapping from mask regions to affines."
        raise TypeError(message)
    for affine in registrations.values():
        validate_xy_affine(affine, option="labels_to_image")
    return {region: MaskSource.from_affine(path, registrations.get(region)) for region, path in named.items()}
