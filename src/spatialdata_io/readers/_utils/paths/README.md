# Reader path boundary

This private package provides deterministic local-filesystem primitives for
`spatialdata-io` readers. It centralizes canonical path representation,
containment, artifact-kind validation, deterministic candidate ordering, and
ambiguity handling without interpreting any vendor format.

Generic reader errors live in `spatialdata_io.readers._utils.errors`. The image,
table, and path packages share that error boundary.

## Responsibilities

Use `paths.artifacts` to validate inputs and `paths.discovery` to list and
select candidates. These modules own

- canonical existing dataset roots and their path policy;
- required and optional regular-file and directory validation;
- distinct caller and dataset (metadata) path-origin rules;
- deterministic directory listing, without macOS AppleDouble (`._*`)
  companions, and unique selection;
- precise standard path exceptions and contextual format failures; and
- metadata-only filesystem work with no content loading.

A reader owns:

- filenames, suffixes, patterns, recursion, pairing, and directory meanings;
- version detection and required-artifact policy;
- filename-derived identifiers and other lexical semantics;
- interpretation of file contents, coordinates, geometry, and transformations;
- resource ownership after validation; and
- its immutable version-specific layout representation.

The package supports local `str` and `Path` values only. URLs, fsspec stores,
generic discovery callbacks, vendor manifests, and layout base classes are
outside this boundary.

## Canonical and kind-marked path representation

The validation functions return allocation-free nominal types around ordinary
absolute `Path` objects:

```python
ArtifactFile = NewType("ArtifactFile", Path)
ArtifactDirectory = NewType("ArtifactDirectory", Path)


@dataclass(frozen=True, slots=True)
class DatasetRoot:
    path: ArtifactDirectory
    path_policy: PathPolicy  # Literal["strict", "relaxed"]
```

`ArtifactFile` records successful regular-file validation and
`ArtifactDirectory` records successful directory validation. Both remain `Path`
subtypes to static type checkers and are the identical `Path` objects at
runtime: no wrapper object, copying, or conversion is introduced.
`DatasetRoot` pairs the canonical root directory with the path policy chosen
for one reader call. It is the single representation of that policy: every
root-relative validator reads it from the root, so readers never pass the
policy to helpers. Use `root.path` wherever a directory path is needed.

Only this package's validation functions construct these values. Reader code
imports them for annotations and stores returned values; it must not call the
`NewType` constructors to relabel an unvalidated `Path`.

Dataset validators of a strict root and the root-free validators return the
canonical resolved target. This gives path-backed delayed tasks one stable
source spelling and prevents a validated symlink alias from later being
redirected elsewhere. Caller file validators and relaxed dataset validators preserve
the given final name, using the resolved parent where the origin rules below
allow it. Readers that derive
scientific identifiers from a candidate's lexical filename must record that
identifier before validation or store it separately from the canonical I/O
path.

The marker records validation at the reader boundary; it does not pin the
filesystem entry or guarantee that another process cannot replace or remove it
later. Downstream consumers still own their ordinary open/read error behavior.
Repeating a kind check cannot remove that time-of-check/time-of-use limitation.

Aliases remain distinct during candidate discovery. Two names pointing at one
target can still make a vendor layout ambiguous; canonicalization happens only
after the reader selects and validates one candidate.

## Path policy

A public reader exposes `path_policy: Literal["strict", "relaxed"] = "strict"`
and passes it once to `DatasetRoot.open()` or `DatasetRoot.open_input()`.
Each validates the policy before any
filesystem access (`TypeError` for a non-string, `ValueError` for another
value) and stores it in the returned `DatasetRoot`. The two policies apply
to every artifact discovered under that root.

- `"strict"`: the artifact must resolve, symlinks followed, to a target inside
  the dataset root; otherwise `ReaderFormatError` is raised and its message
  names the relaxed policy.
- `"relaxed"`: the artifact may be a symlink whose target lies anywhere, as in
  git-annex and DVC datasets.

Lexical containment applies in both modes, and kind checks, missing and
dangling targets behave identically in both modes. The exact rules per origin
are listed below.

Libraries that resolve symlinks themselves still read the target. In
particular, tifffile opens linked files of a multi-file OME-TIFF beside the real
path of the opened file, so the shared TIFF inspection checks linked files
there and rejects a scattered set instead of reading zero-filled data.

## Dataset, caller, and root-free paths

Every path under a dataset root, whether a reader-owned name, a discovered
entry, or a value read from metadata, uses `root.file()`,
`root.directory()`, `root.optional_file()`, or
`root.optional_directory()`:

```python
from spatialdata_io.readers._utils.errors import ReaderErrorContext
from spatialdata_io.readers._utils.paths.artifacts import (
    ArtifactFile,
    DatasetRoot,
)

context = ReaderErrorContext(reader="example", artifact="counts")
root: DatasetRoot = DatasetRoot.open("dataset", context=context, path_policy="strict")
counts: ArtifactFile = root.file("counts.h5", context=context)
```

Use `require_file(path, context=context)` for a standalone input. It expands
`~` and returns the canonical file. Choose any suffix-dependent parser
before validation. Use `require_directory()` for a standalone directory
such as an archive extraction target. Neither operation applies containment.

For a reader that accepts a dataset or one direct file, use
`root, override = DatasetRoot.open_input(path, context=context, path_policy=path_policy)`.
A directory returns `None` for the override. A direct file makes its parent
the root. Assign its role in the reader, then pass the override to
`root.caller_file()`. A relative file stays relative to its parent.

### Files

| Origin | Lexical check | Target in strict mode | Returned path |
| --- | --- | --- | --- |
| Dataset entry or metadata, including absolute references | Inside root | Inside root | Canonical in strict mode, staged name in relaxed mode |
| Relative caller file | Inside root | Inside root | Resolved parent and supplied filename |
| Absolute caller file | Unrestricted | Anywhere | Resolved parent and supplied filename |

Only caller paths expand `~`. Relaxed mode permits external symlink targets
while retaining lexical checks. For dataset entries beneath an external
symlink, keeping the parent spelling under the root lets readers look up
siblings. Otherwise relaxed mode resolves the parent and keeps the filename.

### Directories

For a project folder such as a mask directory, list the returned folder
and validate each selected entry with its owner.

```python
owner, folder = root.caller_directory(mask_directory, context=masks)
files = {
    entry.name: owner.file(entry, context=masks)
    for entry in list_directory(folder, context=masks)
    if entry.name.endswith(".tiff")
}
```

A relative folder keeps the project as owner. An absolute folder establishes
its own root at the resolved target. A listed entry is always a dataset
path, even when the listing returns an absolute path.

For an independent analysis or store, every child belongs to the selected
directory. Choose the root operation by origin. Both inherit the policy and
reuse the validated target.

```python
analysis = root.caller_root(vpt_directory, context=vpt)
counts = analysis.file("cell_by_gene.csv", context=matrix)
store = root.subroot(manifest.store, context=mosaic)
header = store.file("zarr.json", context=mosaic)
```

The relative VPT override must first satisfy the original dataset policy.
An absolute override may live elsewhere. A discovered or metadata-named
store always goes through dataset containment.

## Reader layouts and downstream consumers

Reader-owned frozen layouts should retain the most precise returned type:

```python
from dataclasses import dataclass

from spatialdata_io.readers._utils.paths.artifacts import (
    ArtifactDirectory,
    ArtifactFile,
    DatasetRoot,
)


@dataclass(frozen=True, slots=True)
class ExampleLayout:
    root: DatasetRoot
    counts_h5: ArtifactFile
    matrix_directory: ArtifactDirectory | None
    morphology: ArtifactFile
```

The values are directly consumable by APIs that accept `Path` or
`os.PathLike[str]`; callers do not unwrap or reconstruct them:

```python
from spatialdata_io.readers._utils.counts.h5 import read_10x_h5
from spatialdata_io.readers._utils.image.tiff.metadata import inspect_tiff
from spatialdata_io.readers._utils.image.tiff.read import read_tiff
from spatialdata_io.readers._utils.image.tiff.selection import select_level

counts, obs, var = read_10x_h5(layout.counts_h5, context=context)
metadata = inspect_tiff(layout.morphology, context=context)
selection = select_level(metadata, 0, 0, context=context)
image = read_tiff(selection, context=context)
```

The markers do not change execution semantics. TIFF metadata inspection remains
bounded and eager, TIFF pixels remain lazy and native-chunked, PNG/JPEG pixel
decoding remains delayed, and count-table sparsity is owned by the count/table
boundaries rather than this path package.

## Optional artifacts

Optional means that only the final path component may be absent. Its parent must
resolve to an existing directory and satisfy the root's policy. This makes
malformed layouts explicit:

- lexically escaping path: raise `ReaderFormatError`, even when absent;
- absent leaf under a parent that resolves outside a strict root: raise `ReaderFormatError`;
- absent leaf under a valid directory: return `None`;
- missing or dangling parent: raise `FileNotFoundError`;
- dangling leaf symlink: raise `FileNotFoundError`;
- wrong or unsupported existing kind: raise the corresponding contextual error.

Readers should validate an optional directory before looking for optional files
inside it. A caller-provided override is required whenever it is not `None`; an
invalid supplied override is never silently skipped.

## Files and directories in discovery

Discovery is intentionally kind-agnostic. Readers may find files, directories,
or both, then apply their format meaning after deterministic selection:

```python
from spatialdata_io.readers._utils.paths.discovery import (
    list_directory,
    require_unique_path,
)

candidate = require_unique_path(
    (path for path in list_directory(root.path, context=layout_context) if path.name.startswith("analysis-")),
    context=layout_context,
    search_path=root.path,
)
analysis_directory = root.directory(candidate, context=layout_context)
```

`list_directory()` is the only way readers list a directory. It lists inside
its own error handling, so a failure carries reader and directory context
(since Python 3.13 `Path.iterdir()` lists eagerly, before a caller could wrap
its iteration), returns the entries sorted by POSIX spelling, and leaves out
macOS AppleDouble companions (`._<name>`) in every reader. Other hidden
entries are listed; readers decide whether they matter. With
`recursive=True` it walks subdirectories and raises if one cannot be listed,
instead of skipping it silently like `Path.rglob()`. A reader that ignores
hidden paths passes `enter_hidden_directories=False`: subdirectories whose
name starts with `.` are then listed but not entered, so an unreadable cache or
`.git` directory cannot fail its read. Hidden files are listed either way.

Use `root.unique_file(candidates, context=context)` to select and validate
one required file when the dataset root is the search location. Use
`require_unique_path()` or `optional_unique_path()` to retain the logical name
or report a more specific search location. These selectors consume the
filtered iterable once and leave kind checks to the caller. Ambiguities report every candidate in deterministic lexical order.

## Errors

`ReaderErrorContext` identifies the reader, semantic artifact, and optional
already-detected format version. `ReaderFormatError` records that context plus
the found state, expected contract, and optional path. Both are defined in the
shared errors module because table and other non-path utilities use the same
diagnostic contract.

Missing and wrong-kind paths use `FileNotFoundError`, `NotADirectoryError`, or
`IsADirectoryError` with meaningful `errno` and `filename` attributes.
For a missing source established by the layout, use
`raise context.missing(path, found=..., expected=...)`.
Ambiguity, containment escape, unsupported filesystem entries, and declared
format violations use `ReaderFormatError`. Preserved exceptions receive a note;
converted exceptions retain their original cause.

`RasterFormatError` also lives in the shared errors module but remains a
specialized type for malformed encoded raster storage. Low-level table
representation functions continue to use precise `TypeError` and `ValueError`
contracts rather than wrapping programmer or array-contract failures in a
reader-layout exception.

## Performance and resources

Opening an independent root resolves and checks the directory once.
Caller files and relaxed dataset paths also resolve the parent to retain the
selected spelling. Optional paths use `lstat` to distinguish a missing leaf
from a dangling link. Direct input classification uses one preliminary
`stat`. Directory validators never scan directory contents.

Creating an artifact marker is an identity call with no wrapper allocation.
The type follow-up adds no filesystem access, file opening, content loading, or
copying.

Unique selectors necessarily snapshot candidate names once. `list_directory()`
sorts the listing directly and returns one immutable tuple. These operations
never store file contents, open handles, or reader state. The package opens no artifact and has no NumPy, SciPy,
AnnData, Dask, Arrow, Scanpy, SpatialData, or raster-library dependency.

## Extension policy

Add a capability only when at least two concrete readers demonstrate the same
filesystem safety or representation contract. Extensions must remain
vendor-neutral, precisely typed, independently tested, and content-free. Do not
add vendor branches, callback discovery, generic resource management,
per-artifact containment switches beside the root's path policy, or a universal
layout schema.
