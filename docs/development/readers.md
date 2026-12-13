# Reader design

Start with [Add a reader](add-reader.md) for a first contribution.
Use this guide to design the Python API, command, package and documentation
for a dataset reader. [Follow a Xenium selection](reader-workflow.md) from
a script to a linked table on disk. Each [reader guide](../readers/index.md)
lists the selections its implementation supports.

## Establish the format contract

1. Link the vendor specification, release notes or another public description of
   the layout in the issue or pull request. Record producer versions, required
   and optional artifacts, supported encodings and the evidence for coordinates
   and units.
2. For an existing reader, capture the current output with deterministic
   fixtures before refactoring. Include each affected layout and mode, and
   check axes, dtypes, values, order, identifiers, transforms, table linkage,
   optional products and failure behavior. Document and test intentional
   scientific corrections.
3. Use a small synthetic fixture for each supported layout or version. Add
   independently verified real data where it can establish behavior the
   synthetic fixture cannot. [Testing workflows](testing.md)

When a specification, a producer implementation and an existing reader disagree,
record which producer and export each describes. Where a real artifact is
available, check the disputed behavior against it. Keep a small fixture that
distinguishes the interpretations and state which behavior has been verified
only on synthetic input. A directory layout can identify the parser to use while
leaving the producer release unknown. For example, FCS 3.1 identifies a cell
table's encoding. A CODEX Processor version needs its own evidence.

When published exports are the available specification, pin the export and
any producer script used to interpret it. Identify which facts the files
establish and which choices the reader makes. For example, two Pyxa outlines
can contain the same voxel centre. The sample demonstrates the overlap.
Assigning the voxel to the highest label ID is the reader's policy.
[Experimental readers](add-reader.md#experimental-readers)

## Public Python API

A dataset reader takes `path: str | Path` first, accepts the remaining
parameters by keyword only and returns one `SpatialData`. Python callers
choose when to write it. A scan reader can take a directory or a single file.
Document how to find adjacent files for each input kind. An independent
artifact with its own inputs and return type merits its own operation, such
as `xenium_explorer_selection()` or [`generic()`](../readers/generic.md).

Use this order in the signature, parameter documentation and CLI help.
Include only relevant options. Expose meaningful choices with concrete
types, `Literal` values and typed sequences. Keep decoder settings internal.

| In order | Parameters | Meaning and defaults |
| --- | --- | --- |
| Input | `path` | Local dataset root or documented single input. |
| Output selection | `elements` | `None` selects the standard outputs. The scalar `"all"` discovers available products. A sequence requires the named products. |
| Dataset selection | `dataset_id`, `regions`, `bin_sizes` | Identity and subsets of the acquisition. Specify units, valid values and ordering. |
| Source selection | `counts_source`, `fullres_image_file` | Explicit artifacts. Resolve relative paths against the dataset root. |
| Format interpretation | `bin_geometry`, `he_alignment` | Scientific choices such as representation or registration method. |
| Expression and annotations | `feature_types`, `make_var_names_unique`, `analysis` | Define the feature population and order. Default name disambiguation to `True` where repeated symbols are allowed. Use `analysis=False` for opt-in annotations. |
| Linkage and geometry | `table_target`, `invalid_geometries` | Name the annotated element. For polygons, default to `"keep"` and define the effects of `"drop"` and `"raise"` on entities and linked rows. |
| Raster interpretation | `data_axes`, `tiff_series`, `tiff_level` | Explicit axis string and zero-based TIFF selections when the format permits them. |
| Raster representation | `scale_factors`, `chunks` | Use `DEFAULT_SCALE_FACTORS` and the applicable shared chunk default. [Raster conventions](../user-guide/spatialdata/rasters.md) |
| Filesystem policy | `path_policy` | Dataset roots default to `"strict"`. Allow `"relaxed"` for external symlink targets. [Path rules](../user-guide/spatialdata/paths.md) |

Use singular names for individual choices and plural names for sequences.
Use `_id` for identifiers, `_file` and `_directory` for specific path kinds
and `_source` for an artifact with several storage forms. Use lowercase
`snake_case` for reader choices. Preserve vendor spellings such as
`"Gene Expression"`. A boolean describes a behavior such as adding
annotations. A plane, level or resolution option refines a selected product.

### Choose how callers select outputs

Expose `elements: Sequence[Element] | Literal["all"] | None = None` when products can be
selected independently. Declare the reader's closed vocabulary with
`Literal`. A reader with one fixed result needs no selector. Give each
product one way to select it.

| Selection unit | Contract |
| --- | --- |
| Individual element | Use its exact output key, for example `cell_labels`. |
| Inseparable linked product | Give the pair one name and list both output keys. In [classic Visium](../readers/visium.md#selecting-elements), `spots` returns `table` and `spot_circles`. |
| Parameterized family | Name the family once, for example `bins`. Select resolutions with `bin_sizes` and document the key pattern for each geometry and table. |

Specify the **required** and **when present** parts of the standard
selection. Use `readers._utils.elements.select_elements()` to preserve the
three modes. The scalar `"all"` discovers products within the chosen
acquisition and source modes. Document the evidence for each product.
A shared dependency such as a feature vocabulary alone cannot establish
a table. Resolve archive roles and occupied planes during their normal
read. Skip absent products and reject an empty result, broken required
references and inconsistent populations. Keep explicit overrides binding.

An explicit sequence replaces the defaults. Reject other bare strings,
`"all"` inside a sequence, empty sequences, duplicates, unknown names
and incompatible options before I/O. Require every requested product. A missing dependency
of a present product is an error. Return each promised key once, in
deterministic order independent of the order of selection.

In a sequence, include a selectable table target explicitly. During discovery,
require the chosen target whenever its table is present. A linked product
with a fixed target includes that target by definition. Document any
choice that permits an unlinked table and how to request it. Resolve only
dependencies of selected products, including calibration and identity.
A broken unrelated file cannot invalidate a selection.

For example, these [Xenium selections](../readers/xenium.md#output) share
one discovery and assembly path.

```python
from spatialdata_io import xenium

standard = xenium("outs")
available = xenium("outs", elements="all")
mask = xenium("outs", elements=("cell_labels",))
cells = xenium("outs", elements=("table", "cell_circles"), table_target="cell_circles")
```

Resolve the sources needed for the selection without adding extra outputs.
Xenium points need feature names and barcodes even when the caller omits
`table`. Discovery represents this with a `PointsSource` carrying the
transcript and count paths. A `TableSource` carries the cells and count
paths plus any requested analysis and transcripts. This lets both outputs
[share the original matrix axes](implementation/tables.md#check-identities-before-filtering).

### Name the returned elements

Use stable keys for a single dataset. Keep the sample identifier in metadata
and in coordinate frame names where needed. A workflow should be able to
look up the same key across samples and after a Zarr round trip.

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

Use precise names for other modalities, such as `morphology_focus`.
Choose keys for the whole format. Selecting one table from a multi-table
dataset keeps its specific key. For repeated products in the same object,
use a documented, deterministic discriminator such as `square_008um` and
`square_008um_table`. Check [name collisions](implementation/contracts.md#element-and-annotation-names)
before construction. Use the actual target key in the table region and
verify the instance IDs after filtering.

## Implement one path from layout to result

Keep stable readers under `src/spatialdata_io/readers/<reader>/`. The
corresponding command lives in `src/spatialdata_io/_cli/commands/<reader>.py`
and the guide in `docs/readers/<reader>.md`. Mirror the responsibilities
below in [unit and integration tests](testing.md#organize-reader-tests).

Keep the public function short. Validate options, discover the layout once,
read bounded metadata, build requested elements, link completed tables,
assemble `SpatialData` and attach provenance.

| Module | Responsibility |
| --- | --- |
| `__init__.py` | Export the public reader and any intentional public operations. |
| `_reader.py` | Validate public options and orchestrate products, dependencies and assembly. |
| `_layout.py` | Normalize the root, detect the format version and resolve artifacts. Pair version-specific sources with their encoding and column types. |
| `_metadata.py` | Read bounded acquisition declarations into typed values. Xenium's experiment, panels and metrics have distinct parsers. Keep pixel decoding and element construction with their product owners. |
| `_version.py` | Map format declarations to families. Explain how to recognize inputs without a version field. |
| `_schemas.py` | Declare tabular types and roles, required and optional fields, nullability, duplicate and additional-column policy, and reader-owned column validation. |
| `_counts.py` | When several count encodings or projections share a contract, resolve their axes, feature selection and vendor scaling here. Use the shared decoders for supported 10x formats. |
| `_tables.py` | Read annotations, align observation rows and expression, build the owned AnnData and link the finished table. Keep simple count handling here when it needs no separate module. |
| `_images.py`, `_labels.py` | Interpret image channels, masks, axes and raster models. Delegate storage and lazy reads to the shared raster utilities. |
| `_geometry.py` | Build shapes, interpret ownership and apply geometry policy. |
| `_transcripts.py` | Project point fields and construct lazy transcript partitions. |
| `_transforms.py` | Own registration, calibration and numerical coordinate maps. |

Use a frozen, slotted layout with validated paths. Give mutually exclusive
versions or modes separate records when their required artifacts differ.
Pass each builder only the facts it needs. Keep live resources and computed
data out of the layout. Validate options once and carry normalized values
through the call.

Split modules where a schema, calculation or resource lifetime needs a
distinct owner. Bounded position scans or sparse aggregation may justify
`_positions.py` or `_aggregation.py`. A small reader can stay in one module.
Keep the data flow visible in ordinary function calls. Avoid a registry,
base class, copy of the full options object or catch-all helper module.

When filenames identify regions, planes or product types, apply the selection
before resolving candidate paths or inspecting their contents. Test this by
placing a broken file in an unselected group and reading a selected group.
Keep calibration dependencies explicit. For example, Visium HD needs the
native 2 µm positions even for a 16 µm read. Stereo-seq can calibrate a
registered image from a GEF only after establishing that they share a sample.
[Visium HD](../readers/visium_hd.md) · [Stereo-seq](../readers/stereoseq.md#coordinates-and-transformations)

Discovery resolves ambiguity before expensive reads and gives all products the
same view of the dataset. A schema test can then validate a column role without
loading a raster or constructing a SpatialData object. Validate cross-artifact
relationships where the inputs meet. For example, a schema can validate barcode
spelling, while table assembly can check that every expression barcode has a
position. Linking the completed table after filtering and target construction
keeps each declared region and identifier aligned with the result. In the
[Pyxa reader](../readers/pyxa.md), the count table always targets one XYZ point
per metadata cell. Its slice polygons and transcripts carry repeated cell IDs
as annotations. See [choosing a table target](implementation/tables.md#choose-the-table-target)
when several elements represent the same cells.

Use the [implementation contracts](implementation/contracts.md#choose-a-shared-utility) to
choose the right decoder and validation boundary. Keep coordinate meaning,
feature roles, identity and geometry filtering in the reader. Generic image
and GeoJSON entry points build a single element directly and need no dataset
layout object. The Generic converter shares reader validation and construction
with Python reads. Only the converter checks destinations and persists elements.

[Follow the Xenium workflow](reader-workflow.md) for a complete example.

### Bind format differences at discovery

Read the version from the artifact that declares it. An ROI manifest, a nested
store and an AnnData slot can each have a different version. The analysis
software release identifies the producer. Keep those meanings separate in
provenance and errors. A working example from one release establishes a
tested version. An exact release gate needs additional evidence that the
version changes how the reader must interpret the input.

Xenium illustrates discovery across multiple format families.
`_metadata.py` reads `experiment.xenium`. Its `Experiment` carries both
the declared format version and the family selected by `_version.py`.
`_layout.py` binds each selected artifact to its encoding and its family's
column types. Integer cell IDs, encoded cell IDs and indexed polygon sets
need different interpretations. A wrong choice can attach valid counts to
the wrong cell. Element builders receive the resolved sources once.
[Xenium layouts and identifiers](../readers/xenium.md)

| Xenium family | How a cell maps to its mask label |
| --- | --- |
| Integer cell IDs | The cell ID itself is the label. |
| Encoded cell IDs | The cells archive supplies the corresponding `seg_mask_value`. |
| Indexed polygon sets | The label is the polygon's one-based ordinal within its set. Its `cell_index` identifies the owner. |

Keep a producer label in the spelling the source provides, including release
suffixes. If multiple files must come from the same run, compare the relevant
identifiers across the selected files. Two artifact types in one run can
legitimately declare different encoding versions. For example, a Space Ranger
count matrix and an HD feature slice each carry a version for their own HDF5
structure. [Visium HD](../readers/visium_hd.md)

For a single known structure, a changed version label can use the existing
parser when the artifact roles, units, encodings and ID conventions still
apply. Pyxa discovers the numeric suffix of its RNA files. Atera reads its
manifest version. Both record the input they actually read. Describe any
scientific conventions that the files leave implicit, and identify which
versions have vendor examples. Add a family parser when a second meaning is
established. [Pyxa export](../readers/pyxa.md) · [Atera layout](../readers/atera.md)

## Match the CLI to the Python reader

Map Python `snake_case` to CLI `kebab-case` for commands and option names.
For example, `visium_hd` becomes `visium-hd` and `table_target` becomes
`--table-target`. Keep values such as `cell_circles` unchanged. Map `path`
to `--input` (`-i`) and require a destination with `--output` (`-o`).

Define the Click command in `src/spatialdata_io/_cli/commands/` and register
it with `cli.add_command()` in `_cli/__init__.py`. Import the scientific reader
inside the command so `--help` stays lightweight. Reuse the input, output,
path and raster decorators in `_cli/_common.py`. Give each option help text
and show its effective default.

Keep the command responsible for translating CLI syntax to typed Python
arguments. Let the reader validate combinations and interpret the dataset.
For example, the following command selects the same outputs as the
`cells` example above.

```bash
python -m spatialdata_io xenium -i outs -o cells.zarr \
    --elements table --elements cell_circles --table-target cell_circles
```

| Python contract | Click representation |
| --- | --- |
| Output selection | Use `elements_option` with the reader’s product names. Omission passes `None`, `--elements all` alone passes the scalar, and repeated names pass a tuple. |
| A sequence of fixed product names | Use a repeatable `click.Choice` with `multiple=True, default=()`. Translate omission to `None` when that selects the reader default. Forward explicit values in order so duplicates remain detectable. |
| A vocabulary defined by the input | Accept literal values and check them against the source in the reader. For Xenium, `--feature-types all` must appear alone. |
| A meaningful `None` distinct from omission | Give it an explicit spelling. Xenium maps `--table-target none` to an unlinked table and defaults to `cell_labels` when omitted. |
| An opt-in behavior | A flag such as `--analysis` enables it. Show the default even when the flag is off. |
| A behavior enabled by default | Offer a positive and negative flag, for example `--make-var-names-unique` and `--no-make-var-names-unique`. |
| A sequence of numbers | Repeat one typed value per option. Use `--bin-sizes 8 --bin-sizes 16` for two sizes. Reserve single tokens such as `all` for documented modes. |
| A dataset-relative override | Convert the spelling to a path without probing the working directory. Let the reader validate its kind and containment under the input root. |

Use `dataset_io_options` for directories and `scan_io_options` for scans
that can also be files. Reuse typed shared callbacks for `--scale-factors`
and `--chunks`. Pass sequences directly through repeated options. Never
require users to serialize Python objects, JSON arrays or comma-separated
lists to select products.

Pass reader arguments to the reader and output encoding options such as
`raster_compressor` and `shapes_geometry_encoding` only to `sdata.write()`.
Expose each writer option only for commands that can produce the relevant
element type. [CLI reference](../reference/cli.md#output-encoding)

### Run unattended

Commands must work in an arbitrary working directory with staged inputs,
without prompts, downloads or writes to the input. Fail with a nonzero
exit status and an actionable diagnostic on invalid requests, source errors
or write failures. A failed write can leave a partial store. Workflows
should publish the destination only on success. See the
[scripted conversion](reader-workflow.md#run-a-workflow-task).

## Document the public contract

Use NumPy-style sections in the public function docstring. After the summary,
write `Parameters` in signature order, `Returns` with element keys and links,
`Raises`, `Warns` when needed, `Notes`, `References` and `Examples`. State
the supported layouts, axes, units, dtypes, order, transformations, ownership,
deferred work and scientific assumptions where callers need them.

Write executable `>>>` examples for public readers, standalone helpers and
converters. Describe the sample, import the public function and show a
small result such as a channel name, a table key or the first two cell IDs.
Add a second example when it explains a useful choice, such as selecting
counts alone or linking them to a mask. Introduce each choice in prose and
show its outcome. Bound pixel reads and keep fixture setup in the
[integration test](testing.md#test-public-api-examples).

### Write a reader guide

Start with the technology and supported exports. Use descriptive section
headings for the page navigation. Explain file conventions
and decisions that affect interpretation, memory or failures. Keep parser
internals and implementation choices in the developer documentation.

Use these headings in the reader guide, omitting inapplicable sections.

1. **Input** identifies the required files and the path to pass. Follow it
   with **Quick conversion**. Give matching Python and command-line tabs
   that write a new store. Name the expected elements and link to
   [verification](../user-guide/spatialdata/saving.md).
2. **Output** lists element names, types and units. Under **AnnData tables**,
   give the meaning and order of `X`, `obs`, `var`, positions and linkage.
3. **Supported layouts** show one file tree per distinct layout and the
   producer versions covered by fixtures.
4. **Selecting elements** maps defaults, explicit requests and dependencies
   to keys. Include a small, explicit Python example.
5. **Coordinates and transformations** explain frames, calibration and
   transform directions.
6. **Format-specific behavior** covers scientific choices and limitations.
7. **Performance and memory** identifies eager allocations, lazy sources,
   chunk behavior and any whole-frame reads.
8. **CLI examples** show additional selections and their Python equivalents.
   Write each command once in a `bash` block starting with
   `python -m spatialdata_io`. Sphinx adds the pip, uv, Pixi and conda tabs.
9. **References** link the specifications and relevant manufacturer pages.

### Write module docstrings

Every new or substantially changed reader implementation module, including
private modules and shared reader utilities, must have a NumPy-style module
docstring. Start with a one-line summary. Follow it with enough detail for a
maintainer to trace the input through the decisions the module owns to its
output. A package initializer that only re-exports an entry point can name
that entry point and its scope.

Use Xenium's `_version.py`, `_cells.py` and `_transcripts.py` as examples.
The version docstring identifies the manifest fields and the runs that
omit them. The cell-store and transcript docstrings describe how source IDs,
array order and physical coordinates reach the output. Cite the manufacturer
where it defines a field or distinguishes two plausible interpretations.
Link directly to the relevant specification or release page in the module's
`References` section. Identify the applicable version for historical layouts.
Distinguish documented behavior from observations on example files and from
policies chosen by the reader.
[Xenium formats and identifiers](../readers/xenium.md)

- **Layout and schema.** Name the actual artifacts, fields or version markers.
  Explain how the reader identifies alternatives and handles ambiguity. Use a
  short file tree or an example record when the distinction depends on names.
- **Scientific meaning.** State how source axes, units, identifiers and order
  map to the result. Explain the evidence for a coordinate transform or table
  linkage. For example, a polygon ordinal in the Xenium cells archive
  identifies a segmentation instance. The transcript cell ID refers to the
  assigned cell. Explain how each maps to the returned identifiers.
- **Execution and ownership.** Identify what is read eagerly, what is deferred,
  which selections bound a read, and who owns any resource needed later.
  For example, the TIFF task reopens its file and can read several contiguous
  one-row strips in one operation.

The public reader function documents the complete caller-facing contract.
Keep each module docstring focused on that module's decisions. When those
decisions change, update the docstring in the same change and verify its
claims against the implementation and the fixtures for the affected formats.

## Expose, document and verify the reader

- **Stable Python API.** Re-export the function and list it in `__all__`
  in the reader package. Add the public name and module path to
  `_LAZY_IMPORTS` in `src/spatialdata_io/__init__.py`, add its name to
  the root `__all__`, and add the typed import in the `TYPE_CHECKING`
  block. Preserve the public import path when restructuring a reader.
- **Experimental Python API.** Place the reader under
  `src/spatialdata_io/experimental/` and export it from that namespace.
  Follow the example of `spatialdata_io.experimental.iss`. Document and
  test its explicit artifact layout.
- **CLI.** Check the [command mapping](#match-the-cli-to-the-python-reader)
  with `python -m spatialdata_io` followed by the command name and `--help`.
  [Check command registration and alignment](testing.md#check-reader-registration).
- **Documentation.** Add a NumPy-style docstring and list the function in the
  appropriate autosummary block in `docs/reference/api.md`. List the guide in
  `docs/readers/index.md` and in the alphabetical Readers toctree in
  `docs/index.md`. Describe the expected file
  trees, reader options, products, coordinate and linkage semantics, deferred
  work and failure behavior. Show how a user can query or save the returned
  data. Put fixture download instructions and benchmark procedures in the
  developer guides. Sphinx generates the CLI reference from the
  registered command, so keep Click help and the guide's CLI examples
  consistent with the reader.
- **Reader badges.** Append a Sphinx Design badge to the guide title and the
  link text in the reader directory, for example
  `` # Pyxa {bdg}`Experimental` `` and
  ``[Pyxa {bdg}`Experimental`](pyxa.md)``. Use the bare guide path in the
  toctree so the sidebar inherits the badge. For an uppercase abbreviation,
  use the `` {abbr}`ISS (In situ sequencing)` `` role for the name in both places.
- Declare new direct runtime imports in `pyproject.toml`. Check source, tests,
  CLI, docs and packaging for usages before removing a dependency.
- Run the [checks for a reader change](testing.md#verify-a-reader-change)
  and [build the documentation](contributing.md#building-the-docs-locally).

## Add a converter

Converters live under `src/spatialdata_io/converters/`. Define the source and
target models, mutation and ownership rules, and how the conversion treats
axes, coordinate frames, attachments and table linkage. Use the same tests
for numeric values, identity and persistence as appropriate. Document any
information the target representation cannot carry.
