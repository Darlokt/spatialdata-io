"""Resolve a processed MACSima export and inspect selected regions once.

A single region can span nested directories. Multiple regions occupy
immediate subdirectories. Number the visible directories in lexical order
before selection, so an independent region keeps its own frame even when
read alone. Preserve logical entry names for ordering and diagnostics.
An empty folder still occupies its ordinal. The reader skips it with a
warning during automatic discovery and rejects it if explicitly selected.
The layout retains TIFF metadata without open handles or pixel graphs.

References
----------
- `OMAP-10 channel files <https://doi.org/10.5281/zenodo.18196366>`_
- `OMAP-23 channel files <https://doi.org/10.5281/zenodo.18196452>`_
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, reading, warn_user
from spatialdata_io.readers._utils.paths.artifacts import DatasetRoot
from spatialdata_io.readers._utils.paths.discovery import list_directory
from spatialdata_io.readers.macsima._channels import reconcile_identity, select_channels
from spatialdata_io.readers.macsima._metadata import read_channel

if TYPE_CHECKING:
    from collections.abc import Iterator

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactDirectory, PathPolicy
    from spatialdata_io.readers.macsima._channels import Channel, RegionAnnotations
    from spatialdata_io.readers.macsima._metadata import Header

Element = Literal["fullres_image", "nuclei_image"]
_CONTEXT = SourceIdentity("macsima", "dataset layout")


@dataclass(frozen=True, slots=True)
class Region:
    """One ROI with a stable ordinal, local frame and ordered measurements."""

    directory: ArtifactDirectory
    name: str
    region_id: str
    multiple: bool
    annotations: RegionAnnotations
    fullres: tuple[Channel, ...]
    nuclei: tuple[Channel, ...]

    @property
    def frame(self) -> str:
        """Keep independent regions in separate local frames."""
        return self.region_id if self.multiple else "global"

    @property
    def channels(self) -> tuple[Channel, ...]:
        """Only emitted measurements determine the grid and require annotations."""
        return self.fullres or self.nuclei

    def products(self) -> Iterator[tuple[str, tuple[Channel, ...]]]:
        """Pair each output key with its ordered measurements."""
        prefix = f"{self.region_id}_" if self.multiple else ""
        if self.fullres:
            yield prefix + "fullres_image", self.fullres
        if self.nuclei:
            yield prefix + "nuclei_image", self.nuclei


@dataclass(frozen=True, slots=True)
class MacsimaLayout:
    """Validated dataset root and selected regions in inventory order."""

    root: DatasetRoot
    regions: tuple[Region, ...]


def is_visible(name: str) -> bool:
    """Exclude hidden entries and macOS archive metadata from the region inventory."""
    return bool(name) and not name.startswith(".") and name != "__MACOSX"


def _candidates(directory: ArtifactDirectory) -> list[Path]:
    """Find visible TIFF files in logical path order without descending into directory symlinks."""
    pending: list[Path] = [directory]
    files = []
    while pending:
        for path in list_directory(pending.pop()):
            if not is_visible(path.name):
                continue
            if path.is_dir():
                if not path.is_symlink():
                    pending.append(path)
            elif path.suffix.lower() in {".tif", ".tiff"}:
                files.append(path)
    return sorted(files, key=Path.as_posix)


def _inspect(root: DatasetRoot, directory: ArtifactDirectory, entry: Path, files: list[Path]) -> list[Header]:
    """Reject aliases within a region and retain only processed OME measurements."""
    headers = []
    seen: dict[tuple[int, int], Path] = {}
    for path in files:
        logical = entry / path.relative_to(directory)
        with reading(_CONTEXT, logical):
            file = root.file(path)
            stat = file.stat()
            key = (stat.st_dev, stat.st_ino)
            if stat.st_ino and key in seen:
                message = f"Expected distinct channel files. Found alias of {seen[key]}."
                raise ReaderFormatError(message)
            seen[key] = logical
        if (header := read_channel(file, logical)) is not None:
            headers.append(header)
    if not headers:
        with reading(_CONTEXT, entry):
            message = "Expected processed .tif or .tiff measurements. Found no OME channels."
            raise ReaderFormatError(message)
    return headers


def _nuclear_stains(
    channels: tuple[Channel, ...], elements: frozenset[Element] | Literal["all"], nuclei_marker: str | None
) -> tuple[Channel, ...]:
    """Only automatic discovery with the default marker permits a missing stain."""
    if elements != "all" and "nuclei_image" not in elements:
        return ()
    marker = nuclei_marker or "DAPI"
    stains = tuple(c for c in channels if c.image_type == "stain" and c.marker == marker)
    if not stains and (elements != "all" or nuclei_marker is not None):
        message = f"macsima: no stain for nuclei_marker={marker!r} in region containing {channels[0].source.path}."
        raise ValueError(message)
    return stains


def discover_layout(  # noqa: PLR0913 - Independent region and measurement selections.
    path: str | Path,
    *,
    elements: frozenset[Element] | Literal["all"],
    layout: Literal["single_region", "multiple_regions"],
    regions: frozenset[str] | None,
    cycles: frozenset[int] | None,
    channel_names: Literal["marker", "cycle_marker"],
    nuclei_marker: str | None,
    path_policy: PathPolicy,
) -> MacsimaLayout:
    """Inspect the requested regions and select their ordered measurements.

    In multi-region mode even an empty directory occupies an ordinal.
    Automatic discovery can skip such a directory with a warning, whereas
    an explicit selection must yield a measurement for every named region.
    """
    with reading(_CONTEXT):
        root = DatasetRoot.open(path, path_policy=path_policy)
        multiple = layout == "multiple_regions"
        entries = (
            [p for p in list_directory(root.path) if is_visible(p.name) and p.is_dir()] if multiple else [root.path]
        )
    if regions and (missing := regions.difference(p.name for p in entries)):
        message = f"macsima: unknown regions {sorted(missing)} under {root.path}."
        raise ValueError(message)

    selected = []
    for number, entry in enumerate(entries, 1):
        if regions and entry.name not in regions:
            continue
        with reading(_CONTEXT):
            directory = root.directory(entry) if multiple else root.path
            files = _candidates(directory)
        if not files and multiple and regions is None:
            warn_user(f"macsima: skipping empty region {entry} without TIFF files.")
            continue

        headers = _inspect(root, directory, entry, files)
        annotations = reconcile_identity(headers)
        channels = select_channels(headers, cycles=cycles, channel_names=channel_names)
        name = entry.name if multiple else Path(path).expanduser().name
        selected.append(
            Region(
                directory=directory,
                name=name if name not in ("", "..") else entry.name,
                region_id=f"region_{number:03d}",
                multiple=multiple,
                annotations=annotations,
                fullres=channels if elements == "all" or "fullres_image" in elements else (),
                nuclei=_nuclear_stains(channels, elements, nuclei_marker),
            )
        )

    if not selected:
        with reading(_CONTEXT, root.path):
            message = "Expected at least one region with TIFF files. Found no regions."
            raise ReaderFormatError(message)
    return MacsimaLayout(root, tuple(selected))
