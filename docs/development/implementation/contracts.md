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

## Resolve artifacts

In `discover_layout()`, call `DatasetRoot.open()` once with the input path
and the selected path policy.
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

List a project folder with `list_directory()`. Validate each selected
entry with the owning root's `file()` or `directory()` method. A relative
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

### Explain the failure where it is detected

A validator knows the requirement and the offending value. A reader knows
which artifact supplied that value. Keep those responsibilities separate.
For example, a scale validator needs the field name and the number. The
operation reading the scale file knows its path and the producer release.
Keep versions that determine a schema or appear in provenance on the
source metadata. Never recover them from an error.

| Situation | Action |
| --- | --- |
| Wrong argument type or invalid option | Raise `TypeError` or `ValueError` naming the parameter. Check before I/O where possible. |
| Missing, inaccessible or wrong-kind path | Preserve the filesystem exception and its `errno`, `filename` and any `filename2`. For a required file missing from a search, supply `errno.ENOENT` and the search location. |
| Ambiguous layout, containment violation, malformed field or conflicting identities | Raise `ReaderFormatError`. State the requirement and give a bounded example of the problem. |
| Known parser failure | Translate at the failing call with `raise ... from error` when the reader can give a more useful explanation. Keep essential details in the new error even if the cause is unavailable on another worker. |
| A decoder reports a precise failure | Preserve the exception, including `RasterFormatError` for malformed raster storage. Keep caller-supplied axis or index errors distinct from malformed file metadata. |
| A documented fallback still produces a valid result | Use `warn_user()` when callers need to know the consequence or remedy. |
| Unrequested product or absent optional companion | Leave unrelated payloads unopened and skip quietly. |

Import the format exceptions and `warn_user()` from
`spatialdata_io.readers._utils.errors`. Handle failures by type and
documented attributes. The two format exceptions are independent
`ValueError` subclasses that take an ordinary message. Wording and note
order can change.

### Identify the source once

At the operation that knows which input failed, add any missing reader,
artifact, path and known version details with `error.add_note(...)` and
use a bare `raise`. Keep the scope tight enough to identify the source
unambiguously. Preserve existing notes. A native filesystem exception
already reports its filename. Do not copy it into its reason.

In classic Visium the JSON decoder already checks finiteness. The scale
validator needs only the mapping and the key.

```{literalinclude} ../../../src/spatialdata_io/readers/visium/_metadata.py
:language: python
:pyobject: _positive_number
```

The reader knows the selected path and any Space Ranger release learned
from the count matrix. It can identify the source even when the JSON
decoder fails before the scale validator runs.

```{literalinclude} ../../../src/spatialdata_io/readers/visium/_reader.py
:language: python
:start-at: with reading(SourceIdentity("visium", "scale factors"
:end-at: scales = read_scale_factors(layout.scale_factors)
:dedent: 8
```

`reading()` adds a note on failure and re-raises the same exception.
Keep `SourceIdentity` at the source or in a deferred task. If an existing
handler already owns the failure, use `add_source_note()` directly.
When a parser identifies its own source, end the discovery handler after
resolving the file. Wrapping both operations in the same handler can
report a malformed file twice. Keep the scope of `reading()` separate from
the lifetime of an open resource when other inputs are read inside the
same block.

A broader handler can annotate other exceptions from the same operation
if it re-raises each one unchanged. To change the exception type, catch
the specific parser failure at the operation that produced it. If the
version is learned during a read, use the value known at failure time.

A 10x MEX matrix has separate barcode, feature and matrix
files. Identify the affected member where it is read. If two files
disagree, name both roles and explain the relationship that failed.
Avoid passing both paths down to every field validator.

Include batch iteration in the scope that owns the read. A lazy partition
or raster task must identify its input when it runs, even after the reader
has returned. Carry the minimum immutable source and selection details
needed by the task. For a Zarr failure the task can identify the store,
array and slice while the failing lookup identifies the member.

[ISS](../../readers/iss.md) illustrates the distinction between an invalid
option and incomplete data. Reject an explicit table request without its
mask before discovery. With `elements="all"`, discovery may instead find
a table whose mask is missing. Report that input failure against the table.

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
blanket error conversion, global warning filters and runtime assertions
for external inputs. Document `Raises` and `Warns` and
[test both the diagnostic and the result](../testing.md#test-errors-and-warnings).

## Read metadata and attach provenance

Pass `max_bytes` to `metadata.json.read_json_object()` when the reader
sets a file size limit. Omit `max_bytes` to read the whole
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
once after assembly. It replaces `result.attrs["spatialdata_io"]` with a fresh
record containing `reader` and the installed spatialdata-io `package_version`.
Pass a known dataset format as `format_version`. Omit it or pass `None`
when the version is unknown.
The helper returns the new record. Add `dataset`, `acquisitions` or `elements`
directly to it when the selection has additional metadata. See the
[Visium HD example](../../readers/visium_hd.md#import-metadata).
The helper preserves unrelated attributes. Generic append leaves the host
record untouched. Select publishable fields explicitly.
Exclude commands, paths, credentials and checksums requiring full reads.
Document how unknown summary fields are handled. See [Xenium metadata](../../readers/xenium.md#import-metadata).

Build [reader metadata](../readers.md#choose-where-metadata-belongs) from
the validated inputs and calculations already used for the selected products.
Keep each producer and release with the source that declares them. A file
schema version alone cannot establish the dataset format. Reserve `source`
for a nonempty object of declarations on a dataset, acquisition, element or
channel. Put reader choices and fit diagnostics on the record they describe.
For example, Visium HD records the origin of its microscope mapping in
`dataset["registration"]["transform_source"]`. Reuse the typed inputs for
calibration and linkage without reading back published JSON.

- Use string keys, lists and finite JSON values. Omit absent sections.
  Preserve zero, false and valid empty strings. Use `null` where a missing
  measurement must retain its place in a sequence.
- Preserve text identifiers exactly. For numeric identifier domains wider
  than the exact integer range of binary64, validate and sort numerically,
  then publish the whole field as decimal strings in JSON.
- Reference only emitted element keys. Identify a calibration-only source
  by its role. Associate a whole product with an acquisition only when the
  relationship is established and the acquisition record exists.
- Keep sampling evidence with its source grid. Name a single frame and its
  units only for an unambiguous mapping. Pooled tables can identify frames
  per row. Align channel annotations with the final C coordinates and
  distinguish original measurements from display names.

Compare the [reopened CLI store](../../user-guide/spatialdata/saving.md#reopen-the-store)
with an equivalent Python selection. Check generated attributes, channel
order, target frames per element and each declared position array and frame
column. AnnData can reopen a list of axis names as an array with the same
values. Check scientific expectations independently against the fixture.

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
