"""Resolve the selected files for one processed ISS field.

The Cartana example supplies the default names ``raw.ome.tif``,
``label.ome.tif`` and ``iss.h5ad``. These filenames carry no version
information. Each requested role can use a caller-supplied path. Image
and mask must resolve to distinct files. A table always requires a mask.

References
----------
Tong Li, Cartana ISS example, https://zenodo.org/records/10887810
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, add_source_note, reading
from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile, DatasetRoot

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.paths.artifacts import PathPolicy

Element = Literal["fullres_image", "cell_labels", "table"]
LABELS = "cell_labels"
_TIFF_SUFFIXES = (".tif", ".tiff", ".btf")


@dataclass(frozen=True, slots=True)
class ImageOnly:
    """A standalone intensity image."""

    image: ArtifactFile


@dataclass(frozen=True, slots=True)
class SegmentedField:
    """A mask, optionally paired with intensities and/or expression."""

    labels: ArtifactFile
    image: ArtifactFile | None
    table: ArtifactFile | None


def _validate_overrides(
    elements: frozenset[Element] | Literal["all"],
    fullres_image_file: str | Path | None,
    cell_labels_file: str | Path | None,
    table_file: str | Path | None,
) -> None:
    """Check file types and selection conflicts before opening the dataset."""
    for role, value in (("fullres_image", fullres_image_file), (LABELS, cell_labels_file), ("table", table_file)):
        if value is None:
            continue
        if elements != "all" and role not in elements:
            message = f"{role}_file requires {role!r} in elements."
            raise ValueError(message)
        if not isinstance(value, (str, Path)):
            message = f"{role}_file must be a string or Path."
            raise TypeError(message)
        suffixes = (".h5ad",) if role == "table" else _TIFF_SUFFIXES
        if Path(value).suffix.lower() not in suffixes:
            message = f"{role}_file must end in one of {suffixes}, found {value!r}."
            raise ValueError(message)


def discover_layout(  # noqa: PLR0913, RUF100
    path: str | Path,
    *,
    elements: frozenset[Element] | Literal["all"],
    fullres_image_file: str | Path | None,
    cell_labels_file: str | Path | None,
    table_file: str | Path | None,
    path_policy: PathPolicy,
) -> ImageOnly | SegmentedField:
    """Resolve selected file roles for a single ISS field.

    A direct override must match its selected role. An intensity image
    can stand alone, but an expression table needs a separate mask file.
    """
    _validate_overrides(elements, fullres_image_file, cell_labels_file, table_file)
    context = SourceIdentity("iss", "dataset layout")
    with reading(context):
        root = DatasetRoot.open(path, path_policy=path_policy)

    def source(role: Element, override: str | Path | None, default: str) -> ArtifactFile | None:
        """Resolve a caller override against the field root or require the published filename."""
        artifact = SourceIdentity("iss", role)
        if elements != "all" and role not in elements:
            return None
        if override is not None:
            with reading(artifact):
                return root.caller_file(override)

        if elements == "all":
            with reading(artifact):
                return root.optional_file(default)
        with reading(artifact):
            return root.file(default)

    image = source("fullres_image", fullres_image_file, "raw.ome.tif")
    labels = source(LABELS, cell_labels_file, "label.ome.tif")
    table = source("table", table_file, "iss.h5ad")

    if labels is None:
        if table is not None:
            message = "Expected cell_labels. Found table without a mask."
            failure = ReaderFormatError(message)
            add_source_note(failure, context, table)
            raise failure
        if image is None:
            message = "Expected an image or mask. Found no available elements."
            failure = ReaderFormatError(message)
            add_source_note(failure, context, root.path)
            raise failure
        return ImageOnly(image)

    if image is not None and labels.samefile(image):
        message = f"Expected distinct image and cell label files. Found the same file as fullres_image {image}."
        failure = ReaderFormatError(message)
        add_source_note(failure, context, labels)
        raise failure

    return SegmentedField(labels, image, table)
