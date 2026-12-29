# Path validation and discovery

[Shared utilities](../README.md) · [Reader guide to resolving artifacts](../../../../../docs/development/implementation/contracts.md#resolve-artifacts)

[discovery.py](discovery.py) selects names. [artifacts.py](artifacts.py)
validates their targets. Keeping those steps separate preserves the
identity of staged inputs. Two names can identify different samples or
make a selection ambiguous even when they point to the same file.

## Discovery order

`list_directory()` returns a tuple sorted by POSIX path spelling.
Recursive discovery uses `Path.walk()` and filters listed names separately
from the directories it enters. AppleDouble entries (`._*`) are omitted
at every depth. Symlinked directories are listed without descending into
them. With `enter_hidden_directories=False`, the same applies to hidden
directories. Hidden files remain visible in visited directories. A failed
directory listing propagates the filesystem error.

The unique selectors consume the filtered iterable once and preserve the
original paths. Multiple matches raise `ReaderFormatError` listing all
candidates in lexical order. For zero matches the optional selector returns
`None` and the required selector raises `FileNotFoundError` with the search
location in `filename`. Only `DatasetRoot.unique_file()` combines selection
with a file check.

## Validated paths

`DatasetRoot` pairs a resolved directory with its symlink policy.
`ArtifactFile` and `ArtifactDirectory` are `NewType` markers on absolute
`Path` objects. Validation establishes the kind at discovery time without
opening the artifact. A task that opens it later can still encounter a
missing or replaced file.

Both policies check the normalized spelling of dataset paths against the
root before resolving links. Strict mode also checks the resolved target.
Relaxed mode permits external symlink targets. Only caller inputs expand
`~`. An absolute path from a manifest is still a dataset path.

| File origin | Lexical containment | Target in strict mode | Returned path |
| --- | --- | --- | --- |
| Dataset entry or metadata | Inside root | Inside root | Resolved target in strict mode, staged name in relaxed mode |
| Relative caller override | Inside root | Inside root | Resolved parent and supplied filename |
| Absolute caller override | Unrestricted | Anywhere | Resolved parent and supplied filename |
| Standalone `require_file()` | Unrestricted | Anywhere | Resolved target |

For a relaxed dataset path, the parent normally resolves before the final
name is appended. If the parent resolves outside the root, the entire
staged spelling survives so sibling lookups remain under the root.
A decoder may resolve links itself. For example, linked OME-TIFF members
must be available beside the real TIFF file. See the
[TIFF metadata checks](../image/README.md#tiff-and-ome-metadata).

`open_input()` classifies the supplied path before opening the root. A
relative direct file such as `sample/counts.h5` yields the resolved
`sample` root and the override `counts.h5`, avoiding a second `sample/`
prefix. An absolute direct file retains its absolute override.

## Directory ownership

The owner determines which root constrains a discovered child, even if a
directory listing supplies an absolute path. New roots inherit the policy.

| Directory operation | Owner of children |
| --- | --- |
| `directory()` or relative `caller_directory()` | Original dataset root |
| Absolute `caller_directory()` | New root at the resolved target |
| `subroot()` or relative `caller_root()` | New root after checking the directory against the original dataset |
| Absolute `caller_root()` | New root at the resolved target, which may be external |

The standalone `require_directory()` checks the resolved kind without
establishing a dataset root.

## Missing entries and failures

Optional validation uses `lstat()` so a dangling link remains distinguishable
from a missing leaf. Only an absent final entry under a valid parent returns
`None`. The parent must resolve to a directory and pass containment even
when the leaf is absent.

| Condition | Failure |
| --- | --- |
| Missing required entry, missing parent or dangling link | `FileNotFoundError` |
| Directory in place of a file | `IsADirectoryError` |
| File in place of a directory | `NotADirectoryError` |
| Special file or containment violation | `ReaderFormatError` |

Filesystem errors retain their native path fields. A missing component
encountered during resolution remains available as the cause of the
failure for the requested path.
