# Shared utilities, errors and warnings

The reader decides what the export means. Shared utilities validate and
decode the storage they receive. Import each operation from its module
under `spatialdata_io.readers._utils`, including for experimental readers.

## Choose a shared utility

| Task | Module and entry point | Decision left to the reader |
| --- | --- | --- |
| [Select outputs](../readers.md#choose-how-callers-select-outputs) | `elements.select_elements()` | Defaults, evidence of presence, dependencies and incompatible options |
| [Find files](#resolve-artifacts) | `paths.artifacts.DatasetRoot`, `paths.discovery` | Filenames, aliases, precedence and sample identity |
| [Read declarations](#read-metadata-and-attach-provenance) | `metadata.json`, `metadata.hdf5`, `provenance` | Version, units and fields safe to publish |
| [Read images and labels](rasters.md#choose-a-raster-source) | `image.options.make_raster_options()`, `image.tiff`, `image.png`, `image.jpeg`, `image.zarr` | Selection, channels, coordinates and model |
| [Build polygons](rasters.md#polygonal-outputs) | `geometry.geojson`, `geometry.policy` | Ownership and consequences of dropping invalid shapes |
| [Read text or points](tables.md#tabular-sources-and-execution) | `csv.header`, `csv.streams`, `csv.blocks`, `csv.records`, `points` | Arrow types, projection, nulls and feature vocabulary |
| [Decode counts](tables.md#expression-annotation-storage-and-linkage) | `counts.h5`, `counts.mtx`, `table.counts`, `table.sparse` | Identities, feature selection, aggregation and scaling |
| [Finish a table](tables.md#choose-the-table-target) | `table.h5ad`, `table.owned`, `table.annotations`, `table.membership`, `table.linkage` | Row order, target, region and instance IDs |
| [Handle names](#element-and-annotation-names) | `names` | Reserved keys and which imported names may change |
| [Report a problem](#errors-and-warnings) | `errors` | Whether the promised result is still valid |

(artifact-paths-errors-and-provenance)=
## Resolve artifacts

Open the root once in `discover_layout()` with
`DatasetRoot.open(path, context=context, path_policy=path_policy)`.
If the input can also be a direct scan or table, use `DatasetRoot.open_input()`.
It returns the root and an optional filename for `root.caller_file()`.
Pass its validated `ArtifactFile` and `ArtifactDirectory` results directly
to builders. [See a working layout](rasters.md#resolve-the-input).

| Where the path came from | Method on the root |
| --- | --- |
| A required filename, discovered entry or manifest reference | `file()` or `directory()` |
| A genuinely optional companion | `optional_file()` or `optional_directory()` |
| An explicit file override, including with `elements="all"` | `caller_file()` |
| A caller-selected project folder | `owner, folder = root.caller_directory(...)` |
| A caller-selected independent analysis or store | `caller_root()` |
| An independent store discovered in the dataset | `subroot()` |

List a project folder with `list_directory(folder, context=context)`.
Validate its entries with `owner.file(entry, context=context)`. A relative
override keeps the project as owner. An absolute override makes the selected
directory the owner. An independent store always owns its children.

Only a missing final component is optional. Check an optional parent
directory first. A dangling link, wrong kind or broken required reference
must fail. Relative overrides start at the dataset root. Only absolute
caller overrides can name external paths directly. Both policies reject
lexical escapes. `"relaxed"` permits external symlink targets.
[Path rules](../../user-guide/spatialdata/paths.md)

For patterns, call `paths.discovery.list_directory()`, filter the sorted
names for the requested sample and role, then use `root.unique_file()` for
a required file from a dataset-wide search. Use `require_unique_path()` or
`optional_unique_path()` when the logical path matters or the search needs
a different location for diagnostics. Both reject ambiguity. Validate the
selected kind with the root. Preserve any sample, channel or encoding inferred from
the logical name before resolution. A staged link may point to a hash
without a suffix. See `readers/curio/_layout.py`.

## Errors and warnings

Import `ReaderErrorContext`, `ReaderFormatError`, `add_reader_context`
and `warn_user` from `spatialdata_io.readers._utils.errors`. Create a
`ReaderErrorContext(reader, artifact, detected_version=version)` for each
artifact role. Omit the version when unknown. Report the path, the observed value
and the specific requirement. Keep examples of offending rows bounded.
Use `raise context.error(path, found=..., expected=...)` to construct and
raise a `ReaderFormatError`. Omit the path when no file is involved.
When the reader determines that a required artifact is missing, use
`raise context.missing(path, found=..., expected=...)`. It supplies
`FileNotFoundError` with `errno.ENOENT` and the filename. Chain any
underlying failure with `from error`.

| Situation | Action |
| --- | --- |
| Wrong public argument type | Raise `TypeError` naming the parameter. |
| Invalid option value or combination | Raise `ValueError` before I/O when knowable from the arguments. Give a valid choice. |
| Missing, inaccessible or wrong-kind path | Preserve the filesystem exception, including `errno` and `filename`. The path helpers already add context. |
| Ambiguous layout, containment violation, malformed field, conflicting IDs or missing dependency of a detected product | Raise `ReaderFormatError`. Chain a translated parser error with `from error`. |
| A decoder already reports a precise failure | Preserve it, including `RasterFormatError` for encoded raster failures. Where needed call `add_reader_context(error, context=context, path=path)` in the handler and use a bare `raise`. |
| A documented fallback still produces a valid result | Use `warn_user()` if the caller needs to know what changed. State the affected input, consequence and remedy when available. |
| An unrequested product or an absent optional companion | Skip it quietly. Leave unrelated payloads unopened. |

[ISS](../../readers/iss.md) rejects an explicit table request without its
mask before discovery. With `elements="all"`, only discovery can tell
whether a table exists. Here is the check in `_layout.py` when the mask
is absent, using `ReaderErrorContext("iss", "dataset layout")`.

```{literalinclude} ../../../src/spatialdata_io/experimental/iss/_layout.py
:language: python
:start-at: if table is not None:
:end-before: if image is None:
:dedent: 8
```

Missing physical spacing still permits a valid pixel result. In
`_rasters.py`, ISS reports exactly which frame the caller receives.

```{literalinclude} ../../../src/spatialdata_io/experimental/iss/_rasters.py
:language: python
:start-at: if frame == "image_pixels"
:end-before: segmentation = None
:dedent: 4
```

`warn_user()` emits a `UserWarning` at the first caller outside the package.
Summarize repeated issues once. If a message reports completed work, such
as combining duplicate counts, emit it after successful assembly. Avoid
blanket exception handlers, global warning filters and runtime assertions
for external inputs. Document `Raises` and `Warns` and
[test both the diagnostic and the result](../testing.md#test-errors-and-warnings).

## Read metadata and attach provenance

Use `metadata.json.read_json_object(path, context=context, max_bytes=limit)`
when the reader sets a file size limit. Omit `max_bytes` to read the whole
file. For embedded text or UTF-8 bytes, enforce any size limit in the
container before reading and pass the result to `metadata.json.parse_json_object()`.
Both functions parse eagerly and require a top-level object with unique keys
and finite numbers. Use
`metadata.hdf5.decode_hdf5_text()` for scalar UTF-8 attributes and a safe
loader for YAML. Validate vendor keys and units in the reader.

Own each open resource with a context manager. Materialize small declarations
while the store is open. Lazy tasks retain paths and immutable selections,
open their own handles and close them on failure as well as success.

Call `provenance.set_reader_provenance(result.attrs, reader="my_format", format_version=version)`
after assembly. This records `spatialdata_io_reader`,
`spatialdata_io_software_version` and, when known, `spatialdata_io_format_version`.
Pass `None` for an unknown format version. Keep producer releases and sample
IDs in reader-specific metadata. Select publishable fields explicitly.
Exclude commands, paths, credentials and checksums requiring full reads.
Document how unknown summary fields are handled. [Xenium metadata](../../readers/xenium.md#metadata)

## Element and annotation names

Choose [stable keys](../readers.md#name-the-returned-elements) first.
Use `names.validate_element_name()` for caller names. For file-derived
display names that may change, `names.sanitize_element_name()` reports
the original and replacement. Reserve reader-owned names and check
`names.colliding_element_names()` before constructing elements.

For imported annotations use `names.sanitize_column_names()` and
`names.sanitize_uns_keys()` where allowed. Preserve palette associations
and exact scientific identifiers. Never use a repaired display name to
match source populations.

## Decide when to share code

Keep vendor conventions local. If two entry points share a file format,
give that format one owner, as in `readers._akoya` for QPI and
`readers._explorer` for registration. Extend `_utils` only when two
concrete consumers need the same inputs, errors and ownership rules.
Test the shared contract independently before adopting it. See the
module docstrings, package READMEs and corresponding suites under
`tests/unit/readers/_utils/` and `tests/integration/readers/_utils/`.
