# Reader design

Use [Add a reader](add-reader.md) for the steps from fixture to pull request.
This page defines the [Python interface](#public-python-api),
[module responsibilities](#implement-one-path-from-layout-to-result),
[CLI](#match-the-cli-to-the-python-reader) and [documentation](#document-the-public-contract).
See [shared utilities](implementation/contracts.md) for the functions to call.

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

Do not maintain backward compatibility with earlier spatialdata-io releases.
Remove superseded Python names, CLI options,
selectors and output keys in the same change that updates their callers,
tests, benchmarks and documentation. Do not add a deprecation period,
aliases or compatibility wrappers. Continue to test each supported vendor
layout.

For example, when a metadata field moves, write it once at its new location.
Update every lookup directly. Verify the value and the absence of the old key
in Python and after reopening the Zarr store. Do not add fallback reads or
migration tools for earlier spatialdata-io outputs.

Show only the current usage in guides, help and examples. Record removals
and replacements in the [changelog](../project/changelog.md).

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

For example, here is the ISS signature with the shared planar raster defaults.
Readers supporting both planar and volumetric data can also accept a
four-tuple and default to `None` for rank-specific chunks.
[Raster example](implementation/rasters.md#assemble-the-result)

```{literalinclude} ../../src/spatialdata_io/experimental/iss/_reader.py
:language: python
:start-at: def iss(
:end-at: ) -> SpatialData:
```

### Choose how callers select outputs

Omit the selector for one fixed result, as in [Curio](../readers/curio.md).
For independent products, declare `Element` in `_layout.py` and expose
`elements: Sequence[Element] | Literal["all"] | None = None`.
For example, [ISS](../readers/iss.md#selecting-elements) defines
`Element = Literal["fullres_image", "cell_labels", "table"]`.

Call `select_elements(elements, get_args(Element))` using
`readers._utils.elements` and `typing.get_args`. Keep the three results
distinct until the reader has applied its defaults and dependencies.

| Caller passes | Helper returns | What the reader must do |
| --- | --- | --- |
| Nothing or `None` | `None` | Require the documented standard products and include the documented companions when present. |
| `"all"` alone | `"all"` | Discover available products within the selected acquisition and source modes. Require dependencies of each present product. Reject an empty result. |
| A sequence | A `frozenset` | Replace defaults. Require every named product and emit keys in deterministic format order. |

The helper rejects other bare strings, non-string members, empty sequences,
duplicates, unknown names and mixed modes. Before I/O, reject incompatible
options and explicit sequences missing a selectable table target.
During discovery, honor every explicit override. A missing dependency of
a detected product is an [error](implementation/contracts.md#errors-and-warnings).

- **Individual outputs** use their exact key. For Xenium,
  `elements=("table", "cell_circles"), table_target="cell_circles"`
  selects both. Document any unlinked mode such as `table_target=None`.
- **Fixed pairs** have one product name. In [Visium](../readers/visium.md#selecting-elements),
  `spots` returns both `table` and `spot_circles`.
- **Families** have one selector and a separate parameter. In
  [Visium HD](../readers/visium_hd.md), `bins` selects the family and
  `bin_sizes` selects resolutions. List the resulting key patterns.

Define evidence of presence separately from dependencies. For example,
Xenium transcripts need matrix axes even if the table is omitted. Reading
the axes neither selects the table nor proves one exists.
[Trace the selected sources](reader-workflow.md#follow-the-inputs)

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

Give each fact one owner. For example, an image transform maps pixels into
a coordinate system. Reader metadata can explain which calibration or
registration produced that mapping. A table can store positions independently
of the target its rows annotate.

| Fact | Owner |
| --- | --- |
| Reader, package version and known dataset format version | [Shared provenance](implementation/contracts.md#read-metadata-and-attach-provenance) in `sdata.attrs["spatialdata_io"]` |
| Sample, library and run identities, selected source declarations and run summaries | Dataset metadata in `sdata.attrs` |
| Calibration shared by several products | Acquisition metadata for the corresponding source grid |
| Processing decisions and diagnostics for one product | Metadata associated with its final element key, including any prefix |
| Current grid, ordered channel labels and spatial mappings | Native axis coordinates and SpatialData transformations |
| Measurement annotations in C order | `channels` on the image's import record, as in [MACSima](../readers/macsima.md#import-metadata) |
| Cell, feature or event annotations | `obs`, `var`, points or shapes columns aligned to the corresponding rows |
| Stored positions and their interpretation | Table `obsm` and `uns["spatialdata_io_positions"]` |
| Table targets and instance IDs | Table `uns["spatialdata_attrs"]` and the referenced `obs` columns |

Keep table-specific reports with the table. For example, [Curio](../readers/curio.md#output)
records the sample ID on the dataset and the optional analysis reports in
the bead table's `uns`. Document which fields depend on selection and which
remain available [when the table is saved separately](../user-guide/spatialdata/saving.md#inspect-import-metadata).

## Implement one path from layout to result

Start with `_reader.py` and `_layout.py` in the reader package. Split out
a parser, calculation or resource lifetime when it needs a distinct owner.
Keep simple operations together. Avoid a base class, registry, catch-all
options object or local utility module.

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
   For example, Visium HD needs native 2 µm positions even for a 16 µm read.
   Leave unselected payloads unopened. [Resolve artifacts](implementation/contracts.md#resolve-artifacts)
2. Return a frozen, slotted layout with validated paths and small typed
   facts. Use separate records for alternatives with different requirements.
   In `experimental/iss/_layout.py`, `ImageOnly` requires an image and
   `SegmentedField` requires a mask. Only the latter can carry a table.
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
a polygon ordinal. See [Xenium layouts](../readers/xenium.md).
Require a particular release only when the format evidence warrants it.
[Test version changes independently of structural changes](testing.md#distinguish-format-versions).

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
| Meaningful `None` | Use an explicit sentinel. Xenium accepts `--table-target none` for an unlinked table and defaults to `cell_labels`. |
| Behavior | Use `is_flag=True, show_default="off"` for opt-in flags. For default-on behavior pair `--make-var-names-unique/--no-make-var-names-unique`. |
| Raster options | `@scale_factors_option` maps `none` to `()` and supports `auto` or repeated integers. `@chunks_option` accepts a scalar or repeated sizes in axis order. |
| Writer options | Include `@raster_compressor_option` for rasters and `@shapes_geometry_encoding_option` for shapes, in that order. |
| Path policy | Put `@path_policy_option` last. |

Import the reader inside the command to keep help lightweight. Forward
typed reader arguments, including defaults. Leave scientific validation
and discovery in the reader. Pass the destination and [writer options](../reference/cli.md#output-encoding)
only to `result.write()`. Here is the Curio command definition.
For selectable outputs, see `_cli/commands/iss.py`.

```{literalinclude} ../../src/spatialdata_io/_cli/commands/curio.py
:language: python
:start-at: @click.command
```

### Run unattended

Support staged inputs in arbitrary working directories. Never prompt,
download or change inputs. Propagate read and write failures with an
actionable diagnostic and a nonzero exit status. Click handles syntax errors.
The shared `__main__.py` reports filesystem and format errors with their
source notes on stderr. Decide how to handle failures by exception type
and native attributes such as `filename`. Never parse a message or note
to choose a recovery action. A translated `ReaderFormatError` carries
the complete explanation. Show it once and leave its cause available to
Python callers. For a raster error, show any direct cause once alongside
the decoder's explanation. Preserve unexpected tracebacks. Publish stores
only after success because failed writes can leave partial output.
[Scripted example](reader-workflow.md#run-a-workflow-task)

## Document the public contract

Use NumPy-style sections in the public function docstring. Include
`Parameters` in signature order, `Returns` with keys and links, `Raises`,
`Warns` where applicable, `Notes`, `References` and `Examples`.
Describe the layout, units, axes, order, dtypes, ownership, assumptions
and deferred work. Give each public operation [executable examples](testing.md#test-public-api-examples)
that import it and show a small, stable result.

### Write a reader guide

Start with the task someone can complete with their files. See
[ISS](../readers/iss.md) for a linked table and mask or
[Curio](../readers/curio.md) for a fixed result with optional analysis.

1. **Input** identifies the path to pass, the files needed for the example
   and anything users must check themselves, such as units or segmentation identity.
2. **Quick conversion** gives matching Python and CLI tabs writing a new
   store. Name the resulting keys and say how the example differs from defaults.
   Link to [reopening the store](../user-guide/spatialdata/saving.md#reopen-the-store).
3. **Inspect the result** prints a small, meaningful result. Explain how
   to interpret it. A known landmark or an ID lookup can reveal a wrong
   axis order or table target.

Arrange the remaining material around the choices this reader offers.
Combine sections when a single table can answer several questions.

- Map defaults, explicit selections and discovery to required files,
  output keys, types and units. Show an explicit selection in Python and
  on the CLI. Start commands with `python -m spatialdata_io` in a `bash` block.
- For AnnData, explain what `X` measures, row and feature order, useful
  `obs` and `var` fields, positions and links. Describe coordinate frames,
  calibration and transform direction where users need them.
- Put warnings beside the choices they affect. Explain what loads into memory,
  which reads are deferred and when a crop can decode a whole image.
  Link to [shared guidance](../user-guide/spatialdata/index.md) for common
  options and describe any differences here.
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
`` {abbr}`ISS (In situ sequencing)` `` role.

Declare any new direct imports in `pyproject.toml`.
[Verify the reader](testing.md#verify-a-reader-change) and
[build the docs](contributing.md#building-the-docs-locally).

## Add a converter

Converters live under `src/spatialdata_io/converters/`. Document the
source and target models, ownership, mutation, axes, frames, attachments,
linkage and information loss. Test each supported direction for values,
identity and persistence.
