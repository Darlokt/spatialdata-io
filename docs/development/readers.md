# Reader design

Use this reference when deciding what a reader should accept and return.
For a first implementation, follow [Add a reader](add-reader.md).
The [Xenium example](reader-workflow.md) traces one selection from Python
through the CLI to a reopened store.

| Decision | Where to start |
| --- | --- |
| What can a caller request? | [Option order](#public-python-api), [output selection](#choose-how-callers-select-outputs) and [CLI equivalents](#match-the-cli-to-the-python-reader) |
| What will downstream code see? | [Element keys](#name-the-returned-elements) and [metadata locations](#choose-where-metadata-belongs) |
| Which code should change? | [Module responsibilities](#implement-one-path-from-layout-to-result), [version differences](#bind-format-differences-at-discovery) and [shared utilities](implementation/contracts.md#choose-a-shared-utility) |
| How will people find and use it? | [Examples and guides](#document-the-public-contract) and [registration](#expose-document-and-verify-the-reader) |

## Establish the format contract

For each supported layout, record the files, producer, format version,
encodings and evidence for units and identity. Distinguish vendor guarantees,
observations from a particular export and reader policy. If sources disagree,
pin the export, check the disputed field and write a fixture that distinguishes
the interpretations. State what you could verify only on synthetic data.

Before changing an existing reader, capture current values, order, dtypes,
axes, transforms, links, selection and failure behavior for each affected
mode. [Choose fixtures](testing.md#choose-cases-that-distinguish-behavior)
that distinguish deliberate corrections from unintended changes.

## Make a breaking change

Replace the old interface in one change. Update Python names, CLI options,
selectors, output keys and all uses in code, tests, benchmarks and docs.
Keep support for documented vendor layouts. Skip deprecation periods,
aliases, wrappers and migrations for older spatialdata-io releases.

For example, move a metadata field by updating its writer and every lookup.
Verify the new value and absence of the old key in Python and after reopening
the store. Avoid fallback reads and duplicate writes. Record the replacement
in the [changelog](../project/changelog.md). Show only current usage elsewhere.

## Public Python API

A dataset reader takes `path: str | Path` first, then keyword-only options,
and returns one `SpatialData`. The caller decides when to write it. Use
concrete types, `Literal` choices and `collections.abc.Sequence`. A standalone
operation such as `xenium_explorer_selection()` can have a narrower return type.

### Name and order options

Use this order in the signature, docstring and CLI help for a new reader.
Include only options relevant to the format.

| In order | Names and defaults |
| --- | --- |
| Input | `path` names a dataset root. If individual scans are accepted, document where to find companions. |
| Output | `elements=None` selects the standard result. [Selection rules](#choose-how-callers-select-outputs) |
| Dataset | `dataset_id`, `regions`, `bin_sizes`. Define units, valid subsets and order. |
| Source | `fullres_image_file`, `counts_source`. Use `str \| Path \| None = None` for optional path overrides. |
| Scientific interpretation | `bin_geometry`, `he_alignment`. Name the representation or registration method. |
| Expression and annotations | `feature_types`, `make_var_names_unique=True` where symbols may repeat, `analysis=False` for opt-in annotations. |
| Linkage and geometry | `table_target` names the annotated element. Use `invalid_geometries: Literal["keep", "drop", "raise"] = "keep"` for polygons. |
| Raster interpretation | `data_axes`, `tiff_series`, `tiff_level`. Use zero-based indices for stored TIFF selections. |
| Raster representation | `scale_factors`, `chunks`. Import defaults from `spatialdata_io._raster_defaults`. |
| Filesystem | `path_policy: Literal["strict", "relaxed"] = "strict"`. [Path rules](../user-guide/spatialdata/paths.md) |

Use a singular name for one choice and a plural for a sequence.
Use `_id` for identity, `_file` and `_directory` for path kinds and
`_source` for alternatives such as a counts file or matrix directory.
Pair `fullres_image_file` with the key `fullres_image`. Use `snake_case`
for reader-defined values, preserving vendor literals such as
`"Gene Expression"`. Reserve flags for behavior. Give each product
one selector and keep storage decoder settings private.

For readers that support both planes and volumes, allow a CZYX tuple
and use `chunks=None` for rank-specific defaults.
[See how to apply the raster options](implementation/rasters.md#assemble-the-result).

::::{dropdown} MACSima signature for selectable images

```{literalinclude} ../../src/spatialdata_io/readers/macsima/_reader.py
:language: python
:start-at: def macsima(
:end-at: ) -> SpatialData:
```
::::

### Choose how callers select outputs

First decide what the caller can request independently.

| Product | How to expose it |
| --- | --- |
| Fixed result | Omit `elements`. [Curio](../readers/curio.md) always returns a table and circles. |
| Individual elements | Use the exact keys. In [Xenium](../readers/xenium.md#selecting-elements), `elements=("table", "cell_circles"), table_target="cell_circles"` selects both. Document any unlinked mode such as `table_target=None`. |
| Fixed pair | Give the pair one selector. In [Visium](../readers/visium.md#selecting-elements), `spots` returns both `table` and `spot_circles`. |
| Repeated family | Give the family one selector and a separate parameter. [Visium HD](../readers/visium_hd.md) uses `bins` and `bin_sizes`. Document the key pattern at each resolution. |

For selectable products, expose
`elements: Sequence[Element] | Literal["all"] | None = None`.
Define `Element` in `_layout.py` using a direct assignment, as in
[MACSima](../readers/macsima.md#selecting-elements).

```python
from typing import Literal, get_args

from spatialdata_io.readers._utils.elements import select_elements

Element = Literal["fullres_image", "nuclei_image"]
selected = select_elements(("nuclei_image",), get_args(Element))
```

In the reader, pass the caller's `elements` as the first argument.
The assignment lets `get_args(Element)` return the literal choices.
The `type Element = ...` syntax wraps them in an alias and leaves this
call with no choices. Keep the three selection modes distinct.

| Caller passes | Helper returns | Required behavior |
| --- | --- | --- |
| Nothing or `None` | `None` | Require the standard products. Include documented companions when present. |
| `"all"` alone | `"all"` | Discover products within the selected sources. Require every dependency of each present product. Reject an empty result. |
| A sequence | A `frozenset` | Replace defaults. Require every named product and emit keys in deterministic format order. |

The helper rejects other bare strings, non-string members, empty sequences,
duplicates, unknown names and mixed modes. Reject incompatible options and
selections missing a required table target before I/O. Honor explicit overrides during discovery.

Separate evidence that a product exists from files needed to read it.
For example, Xenium Parquet and CSV transcripts need matrix axes even
without a table. [Explorer archives](../readers/xenium.md#explorer-archives)
supply their own vocabulary.
The matrix alone cannot establish that a table is available. The reader
also needs the [cells file](reader-workflow.md#follow-the-inputs).

### Name the returned elements

Keep keys stable across samples and subsets. Put dataset identity in
metadata and coordinate frames. Use the actual emitted key in the table
region and check [name collisions](implementation/contracts.md#element-and-annotation-names)
before construction.

| Product | Keys |
| --- | --- |
| Primary expression table | `table` |
| Distinct expression populations | `cell_table`, `nucleus_table` |
| Segmentation masks | `cell_labels`, `nucleus_labels` |
| Polygons | `cell_boundaries`, `nucleus_boundaries` |
| Circles | `cell_circles`, `spot_circles` |
| Transcript points | `transcripts` |
| Original image and previews | `fullres_image`, `hires_image`, `lowres_image` |
| Staining modalities | `he_image`, `if_image` |

Keep the specific key even when selecting one of several tables. For
other modalities choose a precise name such as `morphology_focus`. For
repeated products document a deterministic discriminator, for example
`square_008um` and `square_008um_table`.

### Choose where metadata belongs

Store each fact once. For import metadata, start at
`record = sdata.attrs["spatialdata_io"]`. Include only the sections that
apply to the selection. [Build the import record](implementation/contracts.md#read-metadata-and-attach-provenance)
after assembly.

| Fact | Location |
| --- | --- |
| Reader, package version and reliably detected dataset format version | `record["reader"]`, `record["package_version"]`, optional `record["format_version"]` |
| Sample, library and run identities or run summaries | `record["dataset"]` |
| Calibration shared by several products | `record["acquisitions"][acquisition_id]` |
| Decisions and diagnostics for one product | `record["elements"][key]` using the final key, including any prefix |
| Measurement annotations in channel order | Image record's `channels`, as in [MACSima](../readers/macsima.md#import-metadata) |
| Current grid, ordered channel labels and spatial mappings | Native axis coordinates and SpatialData transformations |
| Cell, feature or event annotations | `obs`, `var`, points or shapes columns aligned to the corresponding rows |
| Stored positions and their interpretation | Table `obsm` and `uns["spatialdata_io_positions"]` |
| Table targets and instance IDs | Table `uns["spatialdata_attrs"]` and the referenced `obs` columns |

Keep table-specific reports with the table. For example, [Curio](../readers/curio.md#output)
records the sample ID on the dataset and the optional analysis reports in
the bead table's `uns`. Document which fields depend on selection and which
remain available [when the table is saved separately](../user-guide/spatialdata/saving.md#inspect-import-metadata).

## Match the CLI to the Python reader

Define `my_format_command` in `src/spatialdata_io/_cli/commands/my_format.py`.
Use `@click.command(name="my-format")` and decorators from `_cli/_common.py`
in the order below. Use kebab-case for names and leave values such as
`cell_circles` unchanged. Give every option help text and show effective
defaults, including omitted sequences and flags that default to off.

| Python input | Click declaration or translation |
| --- | --- |
| Dataset and destination | `@dataset_io_options` requires `--input/-i` and `--output/-o`. Use `@scan_io_options` for a file or directory. |
| `elements` | `@elements_option` takes the product names in `Element` order and `help_text`. Omission gives `None`, `--elements all` gives the scalar and repeated names give a tuple. |
| Other sequences | Repeat a typed option with `multiple=True, default=()`. Use `click.Choice` for fixed vocabularies. Translate omission where needed and preserve order and duplicates. |
| Optional path override | Use `type=Path` without testing existence in the working directory. |
| Meaningful `None` | Use an explicit sentinel. For readers that allow an unlinked table, include `none` in the choices for `--table-target` and use `callback=table_target_callback`. |
| Behavior | Use `is_flag=True, show_default="off"` for opt-in flags. For default-on behavior pair `--make-var-names-unique/--no-make-var-names-unique`. |
| Raster options | `@scale_factors_option` maps `none` to `()` and supports `auto` or repeated integers. `@chunks_option` accepts a scalar or repeated sizes in axis order. |
| Writer options | Include `@raster_compressor_option` for rasters and `@shapes_geometry_encoding_option` for shapes, in that order. |
| Path policy | Put `@path_policy_option` last. |

Import the reader inside the command to keep help lightweight. Leave
scientific validation and discovery in the reader.

1. Declare the reader arguments that Click can forward unchanged in a
   `TypedDict` with `closed=True` under `TYPE_CHECKING`. Accept them as
   `**options: Unpack[_ReaderOptions]` and call `result = reader(input_path, **options)`.
   Include the defaults. Small commands like Curio can name every argument directly.
2. Bind values that still need translation as separate keyword-only parameters.
   For example, MACSima passes `regions=regions or None` alongside `**options`.
3. Bind [writer options](../reference/cli.md#output-encoding) as keyword-only
   parameters using `RasterCompressor | None` and `ShapesGeometryEncoding | None`
   from `_cli/_common.py` as applicable. Pass them by name only to
   `result.write(output_path, ...)`. Omitted options pass `None` so SpatialData
   chooses the encoding.

See `_cli/commands/dbit.py` for a command with both writer options and
`_cli/commands/macsima.py` for repeated selectors.
[Test the command against the Python result](testing.md#verify-a-cli-conversion).

::::{dropdown} Example command for Curio with a writer-only encoding option

```{literalinclude} ../../src/spatialdata_io/_cli/commands/curio.py
:language: python
:start-at: @click.command
```
::::

### Run unattended

Resolve staged inputs independently of the working directory. Never prompt,
download or change inputs. Report failures on stderr with a nonzero exit
status. A failed write can leave a partial store, so [publish only after
success](reader-workflow.md#run-a-workflow-task).

- Click reports syntax errors. The shared `__main__.py` handles filesystem
  and format errors with their [source notes](implementation/contracts.md#errors-and-warnings).
- Classify errors by type and native attributes such as `filename`. Never
  parse messages or notes to choose a recovery action.
- Show a translated `ReaderFormatError` once. Preserve its cause for Python
  callers. For a raster error, show any direct cause once alongside the
  decoder's explanation. Keep unexpected tracebacks.

## Implement one path from layout to result

Keep a small reader in one module if the steps are easy to follow.
When splitting a package, start with the public call and layout. Add a
module only for a distinct parser, calculation or resource lifetime.
Keep format decisions local. Avoid reader base classes, registries,
catch-all options objects and reader-local utility modules.

| Owner | Responsibility |
| --- | --- |
| `__init__.py` | Export intentional public operations. |
| `_reader.py` | Validate options, call `discover_layout()` once, coordinate shared reads and product builders, assemble `SpatialData` and attach provenance. |
| `_layout.py` | Define selectable products. Normalize the root, identify the format and resolve selected artifacts with their logical names, roles, encodings and schema. |
| `_metadata.py`, `_version.py` | Parse bounded declarations into typed values. Map versions to layout families when their meanings differ. |
| `_schemas.py` | Declare Arrow types, field roles, required and optional columns, extra-column policy and semantic validation. |
| `_counts.py` | Handle multiple expression encodings, projections or roles. Keep a single simple read in `_tables.py`. |
| `_tables.py` | Align rows, expression and annotations. Finalize the owned AnnData and link once to the finished target. |
| `_images.py`, `_labels.py` or `_rasters.py` | Interpret grids, channels and models. Delegate raster access to [shared image utilities](implementation/rasters.md). |
| `_geometry.py` | Build shapes, reconcile owners and apply the [drop policy](implementation/rasters.md#polygonal-outputs). |
| `_transcripts.py` | Project point fields and construct lazy transcript partitions. |
| `_transforms.py` | Own calibration, registration and numerical coordinate maps. |

### Pass validated inputs to builders

1. Filter names for the selected sample, region or plane before resolving
   candidates. Include dependencies such as calibration and identity.
   For example, Visium HD images and segmentation need the native 2 µm
   grid. A [reduced export](../readers/visium_hd.md#reduced-deposits) can
   still supply bins alone. [Resolve the necessary files](implementation/contracts.md#resolve-artifacts)
   and leave unrelated payloads unopened.
2. Return a frozen, slotted layout with validated paths and small typed
   facts. Use separate records for alternatives with different requirements.
   In `readers/visium/_layout.py`, `OriginalOnly` requires a microscope
   image. `SpatialLayout` requires Space Ranger scale factors and can
   include spots and previews.
   Keep open resources, frames, Dask collections and elements out of layouts.
3. Pass each builder only its inputs. Parse a shared source once. Validate
   a field at its parser and relationships where inputs meet. For example,
   check barcode spelling in the schema and match barcodes to positions
   during alignment. Keep the path and producer release at the operation
   that [identifies the failing input](implementation/contracts.md#errors-and-warnings).
   A barcode validator needs the identifiers and their rules.
   [Reconcile identities before filtering](implementation/tables.md#check-identities-before-filtering).
4. Finish filtering and [linkage](implementation/tables.md#choose-the-table-target)
   before assembly. [Attach provenance](implementation/contracts.md#read-metadata-and-attach-provenance)
   and return the result. Keep writes in the caller.

### Bind format differences at discovery

Read the declaration once from the artifact that owns it. Separate the
producer release, dataset format and individual storage encodings. A
filename pattern may establish a layout while leaving its release unknown.
Preserve the producer's spelling. Compare run IDs where selected sources
must come from the same acquisition.

Bind version-dependent types and interpretations to selected sources during
discovery. Builders consume those normalized facts. For example, Xenium
families can map a cell to its label by integer ID, a stored mask value or
a polygon ordinal. See [Xenium layouts](../readers/xenium.md#bundle-families).
Accept compatible minor versions and producer releases. Warn on an
unfamiliar format major when the selected data establish the layout and
meaning independently. Reject it when interpreting the data would require
guessing. Check required fields, types and relationships in every version.
[Test version changes independently of structural changes](testing.md#distinguish-format-versions).

## Document the public contract

Use NumPy-style sections in the public function docstring. Include
`Parameters` in signature order, `Returns` with keys and links, `Raises`,
`Warns` where applicable, `Notes`, `References` and `Examples`.
Describe the layout, units, axes, order, dtypes, ownership, assumptions
and deferred work. Give each public operation [executable examples](testing.md#test-public-api-examples)
that import it and show a small, stable result.

### Write a reader guide

Start with the task someone can complete with their files. See
[Visium](../readers/visium.md) for linked spots and previews or
[Curio](../readers/curio.md) for a fixed result with optional analysis.

1. **Input** identifies the path to pass, the files needed for the example
   and anything users must check themselves, such as units or segmentation identity.
2. **Quick conversion** gives matching Python and CLI tabs writing a new
   store. The default read is fine here. Name the resulting keys and
   explain any departure from the defaults.
   Link to [reopening the store](../user-guide/spatialdata/saving.md#reopen-the-store).
3. **Inspect the result** prints a small, meaningful result. Explain how
   to interpret it. A known landmark or an ID lookup can reveal a wrong
   axis order or table target.

[Test both tabs and the inspection](testing.md#test-a-reader-guide) with the
same fixture. Organize the rest around the choices the reader offers.
Combine sections when one table can answer several questions.

- Map defaults, explicit selections and discovery to required files,
  output keys, types and units. For readers with `elements`, show at least one
  matching explicit selection in Python and on the CLI. Start commands
  with `python -m spatialdata_io` in a `bash` block.
- For AnnData, explain what `X` measures, row and feature order, useful
  `obs` and `var` fields, positions and links. Describe coordinate frames,
  calibration and transform direction where users need them.
- Put warnings beside the choices they affect. Explain what loads into memory,
  which reads are deferred and when a crop can decode a whole image.
  Link to [selection](../user-guide/spatialdata/selection.md),
  [paths](../user-guide/spatialdata/paths.md) and
  [raster options](../user-guide/spatialdata/rasters.md) where applicable.
  Describe any differences here.
- Include tested versions, a file tree for each layout and manufacturer
  references. Keep uncommon input restrictions in a short, clearly titled
  dropdown. Give a substantial standalone workflow its own linked page.
  Leave implementation details to the developer guides.

### Write module docstrings

Include a NumPy-style module docstring in private modules too. Name the
artifacts and decisions owned there. Explain how source axes or identifiers
reach the output, which reads are deferred and who closes resources.
Cite the relevant specification or release in `References`. Distinguish
observed behavior and policy from documented guarantees. A re-exporting
initializer needs only a short summary.

## Expose, document and verify the reader

| Where | Change |
| --- | --- |
| Reader package | Import the function from `_reader.py` in `__init__.py` and list it in `__all__`. |
| Stable reader | Under `src/spatialdata_io/`, use `readers/my_format/`. In the root `__init__.py` update `_LAZY_IMPORTS`, `__all__` and the `TYPE_CHECKING` imports. |
| Experimental reader | Use `experimental/my_format/`. Import and list it in `experimental/__init__.py` only. Include “experimental” in short CLI help. |
| CLI | Import the command and call `cli.add_command(my_format_command)` in `_cli/__init__.py`. The CLI reference is generated. |
| Tests | Add the name to `STABLE` or `EXPERIMENTAL` in `tests/_readers.py` and declare its pytest marker in `pyproject.toml`. [Check registration](testing.md#check-reader-registration). |
| Documentation | Add `my_format` or `experimental.my_format` to the appropriate autosummary in `docs/reference/api.md`. Add `docs/readers/my_format.md`, a row in `docs/readers/index.md` and a Readers toctree entry in `docs/index.md`. |

For experimental guides, use the same badge in the title and directory
link, for example `` # Pyxa {bdg}`Experimental` `` and
`` [Pyxa {bdg}`Experimental`](pyxa.md) ``. Use the bare guide path in the
toctree to inherit the badge. Expand abbreviations with the MyST
`` {abbr}`ROI (region of interest)` `` role.

Declare any new direct imports in `pyproject.toml`.
[Verify the reader](testing.md#verify-a-reader-change) and
[build the docs](contributing.md#building-the-docs-locally).

## Add a converter

Converters live under `src/spatialdata_io/converters/`. Document the
source and target models, ownership, mutation, axes, frames, attachments,
linkage and information loss. Test each supported direction for values,
identity and persistence.
