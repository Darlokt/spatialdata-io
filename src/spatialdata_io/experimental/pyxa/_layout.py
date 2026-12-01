"""Discover one Pyxa v1 region and bind its selected artifacts.

The flat export puts the following files in one directory::

    cell_by_gene_v1.csv                    # wide expression matrix
    cell_metadata_v1.csv                   # cell identities and paired centroids
    cell_assigned_gene_v1.csv              # optional molecules
    pyxa_studio_v1.csv                     # optional filtered analysis
    segmentation_geometries_v1.parquet     # optional cell-by-plane WKB
    mosaic_3d.ome.zarr[.zip]                # optional DAPI volume

The instrument layout places the first five files in ``ag_output/`` and the
mosaic in ``Region/mosaic/``. The ``_v1`` suffix identifies the artifact
profile. Discovery rejects competing table roots, versioned alternatives of
a selected artifact and competing image stores. An explicit ``mosaic_path``
selects the store by filesystem kind and may resolve outside the dataset when
given as an absolute path.

CSV sources carry their parsed headers and Arrow projections. Every read
requires counts and cell metadata. Requested shapes and labels use the same
plane geometry artifact. Images and labels can select different native
levels of one mosaic store.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from spatialdata_io.experimental.pyxa._schemas import bind_counts, bind_metadata, bind_studio, bind_transcripts
from spatialdata_io.readers._utils.errors import ReaderErrorContext, ReaderFormatError
from spatialdata_io.readers._utils.paths import (
    list_directory,
    normalize_dataset_root,
    require_caller_directory,
    require_caller_file,
    require_metadata_directory,
    require_metadata_file,
)

if TYPE_CHECKING:
    from spatialdata_io.experimental.pyxa._schemas import TabularSource
    from spatialdata_io.readers._utils.paths import ArtifactDirectory, ArtifactFile, DatasetRoot, PathPolicy

_LAYOUT = ReaderErrorContext("pyxa", "region layout")
_MOSAIC = ReaderErrorContext("pyxa", "mosaic", "v1")
_MOSAIC_NAME = "mosaic_3d.ome.zarr"


@dataclass(frozen=True, slots=True)
class MosaicSource:
    """One local mosaic store and the native levels selected from it."""

    path: ArtifactDirectory | ArtifactFile
    storage: Literal["directory", "zip"]
    path_policy: PathPolicy
    image_level: int | None = field(default=None, kw_only=True)
    label_level: int | None = field(default=None, kw_only=True)


@dataclass(frozen=True, slots=True)
class PyxaLayout:
    """Required expression and cell sources with each independently selected product."""

    root: DatasetRoot
    counts: TabularSource
    metadata: TabularSource
    transcripts: TabularSource | None
    studio: TabularSource | None
    geometry: ArtifactFile | None
    mosaic: MosaicSource | None


@dataclass(frozen=True, slots=True)
class _Region:
    """One resolved table directory and its deterministic, nonrecursive listing."""

    root: DatasetRoot
    tables: Path
    entries: tuple[Path, ...]

    def file(self, role: str, suffix: str = ".csv") -> ArtifactFile:
        context = ReaderErrorContext("pyxa", role, "v1")
        name = f"{role}_v1{suffix}"
        other = [
            p.name for p in self.entries if p.name.startswith(f"{role}_v") and p.suffix == suffix and p.name != name
        ]
        if other:
            raise ReaderFormatError(context=context, path=self.tables, expected=name, found=f"other versions {other}")
        return require_metadata_file(self.root, self.tables / name, context=context)

    def mosaic(self, override: str | Path | None, *, image_level: int | None, label_level: int | None) -> MosaicSource:
        path, storage = self._mosaic_path(override)
        return MosaicSource(path, storage, self.root.path_policy, image_level=image_level, label_level=label_level)

    def _mosaic_path(
        self, override: str | Path | None
    ) -> tuple[ArtifactDirectory | ArtifactFile, Literal["directory", "zip"]]:
        if override is not None:
            try:
                directory = require_caller_directory(self.root, override, context=_MOSAIC)
            except NotADirectoryError:
                return require_caller_file(self.root, override, context=_MOSAIC), "zip"
            return directory, "directory"
        if self.tables == self.root.path:
            directory, entries = self.tables, self.entries
        else:
            directory = self.root.path / "Region" / "mosaic"
            entries = list_directory(require_metadata_directory(self.root, directory, context=_MOSAIC), context=_MOSAIC)
        names = {p.name for p in entries}
        zipped = _MOSAIC_NAME + ".zip"
        if zipped in names:
            if _MOSAIC_NAME in names:
                raise ReaderFormatError(
                    context=_MOSAIC,
                    path=directory,
                    found="both a directory and ZIP candidate",
                    expected="one mosaic or an explicit mosaic_path",
                )
            return require_metadata_file(self.root, directory / zipped, context=_MOSAIC), "zip"
        return (
            require_metadata_directory(self.root, directory / _MOSAIC_NAME, context=_MOSAIC),
            "directory",
        )


def _region(path: str | Path, path_policy: PathPolicy) -> _Region:
    root = normalize_dataset_root(path, context=_LAYOUT, path_policy=path_policy)
    entries = list_directory(root.path, context=_LAYOUT)
    tables = root.path / "ag_output"
    if tables not in entries:
        return _Region(root, root.path, entries)
    instrument_entries = list_directory(require_metadata_directory(root, tables, context=_LAYOUT), context=_LAYOUT)
    prefix = ("cell_metadata_v", "cell_by_gene_v")
    if any(entry.name.startswith(prefix) for entry in entries):
        if any(entry.name.startswith(prefix) for entry in instrument_entries):
            raise ReaderFormatError(
                context=_LAYOUT,
                path=root.path,
                expected="one flat or instrument export",
                found="flat tables alongside ag_output tables",
            )
        return _Region(root, root.path, entries)
    return _Region(root, tables, instrument_entries)


def _check_level(level: int | None, option: str) -> None:
    if level is None:
        return
    if isinstance(level, bool) or not isinstance(level, int):
        msg = f"pyxa: {option} must be an integer."
        raise TypeError(msg)
    if level < 0:
        msg = f"pyxa: {option} must be nonnegative."
        raise ValueError(msg)


def discover_layout(  # noqa: PLR0913 - each selected source has its own layout contract.
    path: str | Path,
    *,
    include_transcripts: bool = False,
    include_studio: bool = False,
    boundaries: Literal["none", "planes", "footprints", "both"] = "none",
    image_level: int | None = None,
    label_level: int | None = None,
    mosaic_path: str | Path | None = None,
    path_policy: PathPolicy = "strict",
) -> PyxaLayout:
    """Resolve the caller-selected native products and bind each CSV header once."""
    if not isinstance(include_transcripts, bool) or not isinstance(include_studio, bool):
        msg = "pyxa: include_transcripts and include_studio must be booleans."
        raise TypeError(msg)
    if not isinstance(boundaries, str):
        msg = "pyxa: boundaries must be a string."
        raise TypeError(msg)
    if boundaries not in ("none", "planes", "footprints", "both"):
        msg = "pyxa: boundaries must be 'none', 'planes', 'footprints' or 'both'."
        raise ValueError(msg)
    _check_level(image_level, "image_level")
    _check_level(label_level, "label_level")
    needs_mosaic = image_level is not None or label_level is not None
    if mosaic_path is not None:
        if not isinstance(mosaic_path, str | Path):
            msg = "pyxa: mosaic_path must be a filesystem path."
            raise TypeError(msg)
        if not needs_mosaic:
            msg = "pyxa: mosaic_path requires image_level or label_level."
            raise ValueError(msg)
    region = _region(path, path_policy)
    return PyxaLayout(
        region.root,
        bind_counts(region.file("cell_by_gene")),
        bind_metadata(region.file("cell_metadata")),
        bind_transcripts(region.file("cell_assigned_gene")) if include_transcripts else None,
        bind_studio(region.file("pyxa_studio")) if include_studio else None,
        region.file("segmentation_geometries", ".parquet") if boundaries != "none" or label_level is not None else None,
        region.mosaic(mosaic_path, image_level=image_level, label_level=label_level) if needs_mosaic else None,
    )
