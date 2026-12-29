# Shared utilities, errors and warnings

Start with the [requested products](../readers.md#choose-how-callers-select-outputs).
The reader decides which files establish each product's identity, values
and calibration. Shared utilities validate paths, decode storage and check
relationships that have the same meaning across formats.

## Choose a shared utility

Import operations from their defining modules under
`spatialdata_io.readers._utils` in stable and experimental readers alike.
The [utility index](https://github.com/scverse/spatialdata-io/blob/main/src/spatialdata_io/readers/_utils/README.md)
links each package and standalone module to its source or implementation notes.

| Task | Module and entry point | Decision left to the reader |
| --- | --- | --- |
| [Select outputs](../readers.md#choose-how-callers-select-outputs) | `elements.select_elements()` | Defaults, evidence of presence, dependencies and incompatible options |
| Select names and indices | `elements.select_names()`, `elements.select_indices()` | Allowed names, index bounds and output order |
| Select feature types | `elements.select_feature_types()` | Source vocabulary, defaults, projection and final axis order |
| [Find files](#resolve-artifacts) | `paths.artifacts.DatasetRoot`, `paths.discovery` | Filenames, aliases, precedence and sample identity |
| [Read declarations](#read-metadata-and-attach-provenance) | `metadata.json`, `metadata.hdf5`, `provenance` | Version, units and fields safe to publish |
| [Read images and labels](rasters.md#choose-a-raster-source) | `image.options.make_raster_options()`, `image.tiff`, `image.png`, `image.jpeg`, `image.zarr` | Selection, channels, coordinates and model |
| [Build polygons](rasters.md#polygonal-outputs) | `geometry.geojson`, `geometry.policy` | Ownership and consequences of dropping invalid shapes |
| [Read text or points](tables.md#tabular-sources-and-execution) | `csv.header`, `csv.streams`, `csv.blocks`, `csv.records`, `points` | Arrow types, projection, nulls and feature vocabulary |
| [Decode counts](tables.md#expression-annotation-storage-and-linkage) | `counts.h5`, `counts.mtx`, `table.counts`, `table.sparse` | Identities, feature selection, aggregation and scaling |
| [Finish a table](tables.md#choose-the-table-target) | `table.h5ad`, `table.owned`, `table.annotations`, `table.membership`, `table.linkage` | Row order, target, region and instance IDs |
| [Place pixel centroids](tables.md#write-an-anndata-position-declaration) | `centroids.scale_regionprops_centroids()` | Source index convention, XY spacing and frame |
| [Handle names](#element-and-annotation-names) | `names` | Reserved keys and which imported names may change |
| [Report a problem](#errors-and-warnings) | `errors` | Whether the promised result is still valid |

## Resolve artifacts

Open the dataset once in `discover_layout()`. For a directory, use
`DatasetRoot.open(path, path_policy=path_policy)`. For readers that also
accept a direct file, use `root, override = DatasetRoot.open_input(path, path_policy=path_policy)`.
A directory gives `override=None`. A direct file makes its parent the root.
Assign the file's role and validate it with `root.caller_file(override)`.

### Choose the owner of a path

| Origin | Operation | What to check next |
| --- | --- | --- |
| Reader filename, discovered entry or manifest reference | `root.file()` or `root.directory()` | Keep the logical name if it carries identity or encoding. |
| Optional companion | `root.optional_file()` or `root.optional_directory()` | Only a missing final entry yields `None`. Check an optional parent first. |
| Explicit file override | `root.caller_file()` | Require the file even with `elements="all"`. |
| Project folder override, such as a mask directory | `owner, folder = root.caller_directory(...)` | List `folder` and validate each selected entry with `owner`. Relative overrides keep the project as owner. Absolute folders establish their own root. |
| Independent analysis or store | `root.caller_root()` for overrides, `root.subroot()` for dataset entries | Validate every member against the returned root. Both inherit the path policy. |

Relative paths start at the dataset root. Only absolute caller overrides
may directly name external paths. Both policies reject lexical escapes
from a required root. The default `"strict"` also confines resolved targets.
Use `"relaxed"` for [staged symlinks to external data](../../user-guide/spatialdata/paths.md).
Dangling links and wrong kinds fail under either policy.
The [path validation notes](https://github.com/scverse/spatialdata-io/blob/main/src/spatialdata_io/readers/_utils/paths/README.md)
show which operations preserve a staged filename.

### Preserve identity through discovery

A link named `sample_anndata.h5ad` might point to a hash with no suffix.
Derive `sample` from the staged name so the reader can find matching
reports. Two staged names can still be ambiguous even if they resolve to
the same file.

1. Call `paths.discovery.list_directory()`. It sorts entries and omits
   AppleDouble files (`._*`). Filter by the selected sample and role
   before checking uniqueness.
2. Use `root.unique_file(candidates)` for a required file when the dataset
   root is the search location. To retain the logical name or specify a
   narrower search location, use `require_unique_path()` or
   `optional_unique_path()` and then validate the selected kind with the
   root. All three reject multiple matches.
3. Store the resulting `ArtifactFile` or `ArtifactDirectory` and the
   relevant identity in the [immutable layout](../readers.md#pass-validated-inputs-to-builders).
   Pass the validated paths directly to builders.

Curio uses the primary H5AD's staged name before resolving the file.

```{literalinclude} ../../../src/spatialdata_io/readers/curio/_layout.py
:language: python
:start-at: with reading(SourceIdentity("curio", f"primary H5AD
:end-at: h5ad = root.file(primary)
:dedent: 4
```

## Errors and warnings

[Visium](../../readers/visium.md) illustrates three outcomes. Passing
`counts_source` for a preview alone raises `ValueError` before any files
are opened. An explicitly requested but missing `hires_image` raises
`FileNotFoundError`. A full-resolution OME-TIFF without usable isotropic
XY spacing still gives a result in pixels with a warning.

### Explain the failure where it is detected

Import `ReaderFormatError`, `RasterFormatError` and `warn_user` from
`errors`. Both format exceptions take a message and inherit independently
from `ValueError`. Handle failures by type and documented attributes.
Never parse messages or exception notes to decide what to do.

| Situation | Action |
| --- | --- |
| Wrong argument type or invalid option | Raise `TypeError` or `ValueError` naming the parameter. Check before I/O where possible. |
| Missing, inaccessible or wrong-kind path | Preserve the filesystem exception, `errno`, `filename` and `filename2`. For an empty required search use `FileNotFoundError(errno.ENOENT, reason, str(search_path))`. |
| Ambiguous layout, containment violation, malformed field or conflicting identities | Raise `ReaderFormatError`. Name the violated requirement and give bounded examples. |
| Known parser failure | Catch the specific error at the failing call and use `raise ... from error` when translating it. Include the essential details even if workers lose the cause. |
| Precise decoder failure | Preserve the exception, including `RasterFormatError` for malformed raster storage. Keep caller axis and index errors distinct from file errors. |
| Documented fallback with a valid result | Use `warn_user()` to explain the consequence or remedy. |
| Unrequested product or absent optional companion | Leave unrelated payloads unopened and skip quietly. |

### Identify the source once

A field validator needs the requirement and offending value. In Visium
and Visium HD, the JSON parser already checks finiteness. The shared scale validator
receives only the mapping and key.

```{literalinclude} ../../../src/spatialdata_io/readers/_spaceranger.py
:language: python
:pyobject: positive_scale
```

The operation reading the file knows the path and any Space Ranger
release learned from the matrix. Enclose parsing and validation of that
source in `reading(SourceIdentity(...), path)`.

```{literalinclude} ../../../src/spatialdata_io/readers/visium/_reader.py
:language: python
:start-at: with reading(SourceIdentity("visium", "scale factors"
:end-at: scales = read_scale_factors(layout.scale_factors)
:dedent: 8
```

`reading()` adds a source note and re-raises the same exception. It avoids
repeating filenames supplied by the OS. Keep the scope narrow enough to
identify one operation.

- **Existing handler.** Use `add_source_note(error, identity, path)` and
  a bare `raise`. Use `error.add_note()` for additional context and preserve
  earlier notes. A broad catch may only annotate
  and re-raise unchanged. Supply the version already known at failure time.
- **Several inputs.** End the discovery handler before calling a parser
  that identifies its own source. In a 10x MEX triplet name the failing
  member. For a mismatch, identify both roles and explain the relationship.
  An open resource may outlive its diagnostic scope.
- **Batches and deferred tasks.** Cover iteration as well as opening.
  Carry immutable source and selection details into the task so a deferred
  failure identifies its input. For Zarr include the store, array and
  selection while the failing lookup identifies the member.

### Warn about a usable result

[MACSima](../../readers/macsima.md) warns when it pads planes to a common
grid. The zeros outside each acquired plane are padding.

```{literalinclude} ../../../src/spatialdata_io/readers/macsima/_images.py
:language: python
:start-at: if padding:
:end-before: return Alignment(scale, positions, padding)
:dedent: 4
```

`warn_user()` sends a `UserWarning` to the first caller outside the package.
Summarize repeated issues once. Report completed work, such as combining
duplicate counts, only after successful assembly. Avoid global warning
filters and runtime assertions for external inputs. Document `Raises`
and `Warns` and [test the diagnostic and result](../testing.md#test-errors-and-warnings).

## Read metadata and attach provenance

### Read bounded declarations

| Source | Operation |
| --- | --- |
| JSON file | `metadata.json.read_json_object(path, max_bytes=limit)` bounds the read. Omitting `max_bytes` loads the whole file. |
| Embedded JSON | Bound the member read in its container, then pass text or UTF-8 bytes to `metadata.json.parse_json_object()`. |
| Scalar HDF5 text attribute | `metadata.hdf5.decode_hdf5_text(value, attribute=name)` requires nonempty UTF-8 text. Interpret arrays of IDs in the reader. |
| YAML | Use a safe loader inside the reader's file context manager. |

Both JSON operations require a top-level object with unique keys at every
level and finite numbers. Validate vendor keys, units and versions once.
See the [metadata decoding notes](https://github.com/scverse/spatialdata-io/blob/main/src/spatialdata_io/readers/_utils/metadata/README.md)
for byte limits and HDF5 text representations.

Use a context manager for each open resource.
Materialize small declarations while the store is open. Lazy tasks keep
paths and immutable selections, then open and close their own handles on
success and failure.

### Publish the import record

After assembly, call `provenance.set_reader_provenance(result.attrs, reader="my_format", format_version=version)`
once. The helper replaces only `result.attrs["spatialdata_io"]` and returns
the fresh record with `reader`, `package_version` and a known dataset
`format_version`. Omit the version or pass `None` when unknown. Generic
append preserves the existing record.

Add `dataset`, `acquisitions` and `elements` directly to the returned record
when applicable. Build [reader metadata](../readers.md#choose-where-metadata-belongs)
from the same validated facts that drove the import.
Keep calibration, linkage and version decisions independent of published
JSON and diagnostic notes.

| Fact | Where it belongs |
| --- | --- |
| Selected declarations, producer release or file schema | A nonempty `source` on the dataset, acquisition, element or channel that supplied them. A file version alone cannot establish the dataset format. |
| Reader choices and fit diagnostics | The owning record. For example, [Visium HD](../../readers/visium_hd.md#import-metadata) records `dataset["registration"]["transform_source"]`. |
| Sampling, frame and units | The source grid. Name a single frame only for an unambiguous mapping. Pooled tables may need [per-row frames](tables.md#write-an-anndata-position-declaration). |
| Element and channel identity | Use emitted keys. Associate an acquisition only when established and recorded. Identify calibration-only sources by role. Align channel annotations to final C order and keep original measurements distinct from display labels. |

Publish selected fields only. Exclude commands, private paths, credentials,
secrets and checksums requiring full reads. Document how unfamiliar
summary fields are handled, as in [Xenium](../../readers/xenium.md#import-metadata).

Use string keys, lists and finite JSON values. Omit absent sections.
Preserve zero, false and valid empty strings. Use `null` to keep a missing
measurement's place. Preserve text IDs exactly. For numeric IDs whose
domain exceeds binary64's exact integer range, validate and sort numerically,
then publish the entire field as decimal strings.

Compare the [reopened CLI store](../../user-guide/spatialdata/saving.md#reopen-the-store)
and Python selection against the fixture. Verify attributes, channel order,
element frames, position arrays and frame columns. AnnData can reopen a
list of axis names as an array with the same values.

## Element and annotation names

Choose [stable keys](../readers.md#name-the-returned-elements) and reserve
reader-owned names before building elements. Use `names.validate_element_name()`
for caller names. For repairable file-derived names, `names.sanitize_element_name()`
reports the original and replacement. Check `names.colliding_element_names()`
after repair and before construction.

Use `names.sanitize_column_names()` for individual headers. For a complete
[imported H5AD](tables.md#import-an-h5ad), `table.h5ad.sanitize_h5ad_names()`
repairs both axes and top-level `uns` keys while tracking palette associations.
Always match populations by the original identifiers.

An exact match in `reserved` keeps its name. Before adding a field such
as `region`, reject existing keys that would be overwritten. See
`validate_destinations()` in `readers/curio/_schemas.py` for checks on
`obs` and `uns`.

## Decide when to share code

Keep vendor conventions local. If two entry points share a file format,
give that format one owner, as in `readers._akoya` for QPI and
`readers._explorer` for registration. Extend `_utils` only when two
concrete consumers need the same inputs, errors and ownership rules.
Test the shared contract independently before adopting it. The
[utility index](https://github.com/scverse/spatialdata-io/blob/main/src/spatialdata_io/readers/_utils/README.md#change-a-utility)
links to the shared test suites. [Verify each affected reader](../testing.md#verify-a-reader-change)
after adoption.
