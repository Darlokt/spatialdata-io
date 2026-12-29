"""Pair selected post-run stains with 10x Explorer registration files.

Explorer exports use the image stem followed by ``_imagealignment.csv``
or ``_keypoints.csv``. Sample downloads also use ``he_imagealignment.csv``
and ``if_imagealignment.csv`` after the sample prefix. H&E preview exports
can use ``he_alignment.csv`` or put landmarks under the compact matrix
name. Inspect only that ambiguous header, leaving matrices, fits and pixels
to the builders. Match logical filenames before resolving staged links.

References
----------
- `10x Genomics, Image alignment in 10x Explorer
  <https://www.10xgenomics.com/support/software/tenx-explorer/latest/tutorials/image-alignment>`_
- `10x Genomics, Image alignment in Xenium Explorer
  <https://www.10xgenomics.com/support/software/xenium-explorer/latest/tutorials/xe-image-alignment>`_
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._explorer._schemas import is_keypoint_header
from spatialdata_io.readers._explorer.alignment import AlignedImage, AlignmentKeypoints, AlignmentPair
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderFormatError
from spatialdata_io.readers._utils.paths.discovery import list_directory

if TYPE_CHECKING:
    from pathlib import Path

    from spatialdata_io.readers._explorer.alignment import HeAlignment, ImageAlignment
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, DatasetRoot

_STAINS: tuple[Literal["he", "if"], ...] = ("he", "if")
_HEADER_BYTES = 64 * 1024


def _files(root: DatasetRoot, *names: str) -> dict[str, ArtifactFile]:
    """Retain staged names for ambiguity diagnostics."""
    return {name: file for name in names if (file := root.optional_file(name)) is not None}


def _unique(role: str, candidates: dict[str, ArtifactFile]) -> ArtifactFile | None:
    """Reject competing logical names even if they resolve to the same target."""
    if len(candidates) > 1:
        message = f"Expected at most one matching file. Found competing {role}, {list(candidates)!r}."
        raise ReaderFormatError(message)
    return next(iter(candidates.values()), None)


def _he_registration(root: DatasetRoot, stem: str, mode: HeAlignment) -> ImageAlignment | None:
    """Prefer a supplied matrix and retain paired landmarks unless fitting explicitly."""
    sample = stem.removesuffix("he_image")
    landmarks = _files(root, f"{stem}_keypoints.csv", f"{sample}keypoints.csv")
    matrices: dict[str, ArtifactFile] = {}
    if mode == "auto":
        matrices = _files(root, f"{stem}_imagealignment.csv", f"{sample}he_alignment.csv")

    # An explicit fit with a named landmark file never needs to open a matrix.
    if mode == "auto" or not landmarks:
        name = f"{stem}alignment.csv"
        if (compact := root.optional_file(name)) is not None:
            with open_csv_stream(compact) as source:
                points = is_keypoint_header(source.readline(_HEADER_BYTES))
            if points:
                landmarks[name] = compact
            else:
                matrices[name] = compact

    keypoints = _unique("H&E keypoint files", landmarks)
    if mode != "auto":
        if keypoints is None:
            message = f"Expected landmarks for he_alignment={mode!r}. Found no matching H&E keypoints for {stem!r}."
            raise ReaderFormatError(message)
        return AlignmentKeypoints(keypoints, model=mode)

    matrix = _unique("H&E alignment matrices", matrices)
    if keypoints is None:
        return matrix
    return AlignmentPair(matrix, keypoints) if matrix is not None else AlignmentKeypoints(keypoints, automatic=True)


def _if_registration(root: DatasetRoot, stem: str) -> ImageAlignment | None:
    """Use only IF-specific sidecars and skip landmarks when a matrix exists."""
    matrices = _files(root, f"{stem}alignment.csv", f"{stem}_imagealignment.csv")
    if (matrix := _unique("IF alignment matrices", matrices)) is not None:
        return matrix
    points = root.optional_file(f"{stem}_keypoints.csv")
    return AlignmentKeypoints(points, automatic=True) if points is not None else None


def discover_stains(
    root: DatasetRoot,
    elements: frozenset[str] | None,
    he_alignment: HeAlignment,
    *,
    entries: tuple[Path, ...] | None = None,
) -> tuple[AlignedImage, ...]:
    """Require explicitly selected stains or discover both when elements is None.

    Reuse a previous listing when available. An explicit H&E fit always
    requires the H&E image, including during automatic product discovery.
    """
    images: list[AlignedImage] = []
    for kind in _STAINS:
        if elements is not None and f"{kind}_image" not in elements:
            continue
        if entries is None:
            entries = list_directory(root.path)
        suffix = f"{kind}_image.ome.tif"
        matches = [path for path in entries if path.name.endswith(suffix)]
        if not matches and elements is None and (kind == "if" or he_alignment == "auto"):
            continue
        if len(matches) != 1:
            missing = "no H&E image" if kind == "he" else "no IF image"
            found = f"{len(matches)} {kind.upper()} images {[p.name for p in matches]}" if matches else missing
            message = f"Expected exactly one *{suffix}. Found {found}."
            raise ReaderFormatError(message)
        path = matches[0]
        image = root.file(path)
        stem = path.name.removesuffix(".ome.tif")
        alignment = _he_registration(root, stem, he_alignment) if kind == "he" else _if_registration(root, stem)
        images.append(AlignedImage(image, kind, alignment))
    return tuple(images)
