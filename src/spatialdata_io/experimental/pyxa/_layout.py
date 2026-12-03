"""Discover one versioned Pyxa RNA region and bind its selected artifacts.

The flat export puts the following files in one directory::

    cell_by_gene_v1.csv                    # wide expression matrix
    cell_metadata_v1.csv                   # cell identities and paired centroids
    cell_assigned_gene_v1.csv              # optional molecules
    pyxa_studio_v1.csv                     # optional filtered analysis
    segmentation_geometries_v1.parquet     # optional cell-by-plane WKB
    mosaic_3d.ome.zarr[.zip]                # optional registered mosaic volume

The instrument layout places the first five files in ``ag_output/`` and the
mosaic in ``Region/mosaic/``. The numeric filename suffix identifies the selected
export revision. The header and artifact role determine how to read each table.
Discovery rejects competing table roots, multiple candidates or different
versions among selected roles, and competing image stores. An explicit
``mosaic_path`` selects the store by filesystem kind and may resolve outside the dataset when
given as an absolute path.

CSV sources carry their parsed headers and Arrow projections. Every read
requires counts and cell metadata. Requested shapes and labels use the same
plane geometry artifact. Images and labels can select different native
levels of one mosaic store.
"""

from __future__ import annotations

import errno
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from spatialdata_io.experimental.pyxa._schemas import (
    bind_counts,
    bind_metadata,
    bind_studio,
    bind_transcripts,
)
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
_MOSAIC = ReaderErrorContext("pyxa", "mosaic")
_MOSAIC_NAME = "mosaic_3d.ome.zarr"
_REQUIRED_ROLES = ("cell_by_gene", "cell_metadata")
_ARTIFACT_SUFFIXES = {
    "cell_by_gene": ".csv",
    "cell_metadata": ".csv",
    "cell_assigned_gene": ".csv",
    "pyxa_studio": ".csv",
    "segmentation_geometries": ".parquet",
}
_VERSIONED_NAME = re.compile(r"(?P<role>[a-z_]+)_(?P<version>v[0-9]+)(?P<suffix>\.csv|\.parquet)")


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
    format_version: str
    counts: TabularSource
    metadata: TabularSource
    transcripts: TabularSource | None
    studio: TabularSource | None
    geometry: ArtifactFile | None
    mosaic: MosaicSource | None


@dataclass(frozen=True, slots=True)
class _VersionedArtifact:
    """A logical vendor filename and its named export profile."""

    role: str
    path: Path
    version: str


def _versioned_artifacts(entries: tuple[Path, ...]) -> tuple[_VersionedArtifact, ...]:
    """Match whole vendor filenames for known roles and their prescribed extensions."""
    candidates: list[_VersionedArtifact] = []
    for path in entries:
        match = _VERSIONED_NAME.fullmatch(path.name)
        if match is not None and _ARTIFACT_SUFFIXES.get(match["role"]) == match["suffix"]:
            candidates.append(_VersionedArtifact(match["role"], path, match["version"]))
    return tuple(candidates)


@dataclass(frozen=True, slots=True)
class _Region:
    """One resolved table directory and its deterministic, nonrecursive listing."""

    root: DatasetRoot
    tables: Path
    entries: tuple[Path, ...]
    artifacts: tuple[_VersionedArtifact, ...]

    def selected_files(self, roles: tuple[str, ...]) -> tuple[str, dict[str, ArtifactFile]]:
        """Resolve selected roles from one supported export profile."""
        selected: dict[str, _VersionedArtifact] = {}
        for role in roles:
            matches = [source for source in self.artifacts if source.role == role]
            if len(matches) > 1:
                raise ReaderFormatError(
                    context=ReaderErrorContext("pyxa", role),
                    path=self.tables,
                    expected="one versioned artifact for the selected role",
                    found=f"competing artifacts {[source.path.name for source in matches]}",
                )
            if matches:
                selected[role] = matches[0]

        versions = {source.version for source in selected.values()}
        if len(versions) > 1:
            raise ReaderFormatError(
                context=_LAYOUT,
                path=self.tables,
                expected="the same export profile for all selected artifacts",
                found=f"mixed versions in {[source.path.name for source in selected.values()]}",
            )
        if not versions:
            pattern = f"{roles[0]}_v<digits>{_ARTIFACT_SUFFIXES[roles[0]]}"
            reason = _LAYOUT.describe_failure(found="no selected RNA artifacts", expected=pattern)
            raise FileNotFoundError(errno.ENOENT, reason, str(self.tables))

        version = versions.pop()
        files = {
            role: require_metadata_file(
                self.root,
                selected[role].path
                if role in selected
                else self.tables / f"{role}_{version}{_ARTIFACT_SUFFIXES[role]}",
                context=ReaderErrorContext("pyxa", role, version),
            )
            for role in roles
        }
        return version, files

    def mosaic(self, override: str | Path | None, *, image_level: int | None, label_level: int | None) -> MosaicSource:
        """Bind both requested levels to the same resolved mosaic store."""
        path, storage = self._mosaic_path(override)
        return MosaicSource(path, storage, self.root.path_policy, image_level=image_level, label_level=label_level)

    def _mosaic_path(
        self, override: str | Path | None
    ) -> tuple[ArtifactDirectory | ArtifactFile, Literal["directory", "zip"]]:
        """Resolve an override by filesystem kind or find the mosaic for the selected layout."""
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
    """Choose the flat or instrument table root from evidence of required artifacts."""
    root = normalize_dataset_root(path, context=_LAYOUT, path_policy=path_policy)
    entries = list_directory(root.path, context=_LAYOUT)
    flat = _versioned_artifacts(entries)
    tables = root.path / "ag_output"
    if tables not in entries:
        return _Region(root, root.path, entries, flat)

    # Optional backups do not identify a second export. Only a required RNA
    # role is evidence that two table roots compete.
    instrument_entries = list_directory(require_metadata_directory(root, tables, context=_LAYOUT), context=_LAYOUT)
    instrument = _versioned_artifacts(instrument_entries)
    if any(source.role in _REQUIRED_ROLES for source in flat):
        if any(source.role in _REQUIRED_ROLES for source in instrument):
            raise ReaderFormatError(
                context=_LAYOUT,
                path=root.path,
                expected="one flat or instrument export",
                found="flat tables alongside ag_output tables",
            )
        return _Region(root, root.path, entries, flat)
    return _Region(root, tables, instrument_entries, instrument)


def _check_level(level: int | None, option: str) -> None:
    """Reject invalid native level indices before opening any artifacts."""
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
    roles = list(_REQUIRED_ROLES)
    if include_transcripts:
        roles.append("cell_assigned_gene")
    if include_studio:
        roles.append("pyxa_studio")
    if boundaries != "none" or label_level is not None:
        roles.append("segmentation_geometries")

    version, files = region.selected_files(tuple(roles))
    return PyxaLayout(
        region.root,
        version,
        bind_counts(files["cell_by_gene"], version=version),
        bind_metadata(files["cell_metadata"], version=version),
        bind_transcripts(files["cell_assigned_gene"], version=version) if include_transcripts else None,
        bind_studio(files["pyxa_studio"], version=version) if include_studio else None,
        files.get("segmentation_geometries"),
        region.mosaic(mosaic_path, image_level=image_level, label_level=label_level) if needs_mosaic else None,
    )
