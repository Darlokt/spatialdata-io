# Add or update a reader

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
[Experimental readers](../contributing_io.md#experimental-readers)

## Bind format differences at discovery

Read the version from the artifact that declares it. An ROI manifest, a nested
store and an AnnData slot can each have a different version. The analysis
software release identifies the producer. Keep those meanings separate in
provenance and errors. A working example from one release establishes a
tested version. An exact release gate needs additional evidence that the
version changes how the reader must interpret the input.

Use Xenium as the reference for a reader with multiple format families.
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

## Use the common reader parameters

Every dataset reader takes `path` (a local `str` or `Path`) as its first argument
and returns a `SpatialData` object. Put optional selections in keyword
arguments. For example, `visium("outs", fullres_image_file="slide.tif")` resolves
the image relative to `outs`, regardless of the process's working directory.
A scan reader can also accept an individual file. Define which adjacent
artifacts participate in that case, which directory anchors relative overrides,
and how an explicit scan choice interacts with directory discovery. The CLI
must accept the same input kinds (`scan_io_options` for file or directory,
`dataset_io_options` for a directory) and write to `--output`. Python callers
choose whether and where to call `sdata.write()`.

| Option | Where it applies | Convention |
| --- | --- | --- |
| `path_policy` | Dataset directories | Default to `"strict"`. Explicit absolute file overrides may be external. Discovered artifacts and relative overrides must resolve inside the root unless the caller selects `"relaxed"` for symlinked data. [Path rules](../user/paths.md) |
| `scale_factors`, `chunks` | Raster outputs | Use the shared defaults and repeatable CLI options for the supported selections. A reader can generate levels from a selected native grid and preserve its base chunks, as Atera and Pyxa do. [Raster options](../user/rasters.md) |
| `invalid_geometries` | Readers with polygonal shapes | Default to `"keep"`. Define which linked rows or elements `"drop"` removes. `"raise"` identifies invalid geometries. |
| `include_*` or product selections | Optional format products | Use booleans for independent switches and explicit names for format choices, such as `bin_sizes` or `z_layers`. Discover only the artifacts needed for the selected products and their dependencies. |
| `data_axes`, `tiff_series`, `tiff_level` | Formats that permit an explicit raster selection | Accept the applicable options directly. Describe source axes as a string and TIFF selections as zero-based indices. |

Keep a derived element on the dataset reader when it uses the same region's
artifacts and belongs in the returned `SpatialData`. One optional level can
express both inclusion and resolution. In Pyxa, `label_level=None` omits
labels and `label_level=0` samples the finest grid. It needs the mosaic
registration even when the caller omits the image. A separate entry point
fits an independently usable artifact with its own inputs and return type,
such as `xenium_explorer_selection()` for an exported selection file.

Use a format-specific identifier only where the source or output needs one,
such as Stereo-seq's `sample_id`. Keep generic single-file reads separate:
`generic(path, ...)` returns **one element** and has no dataset-root
`path_policy`. [Generic files](../readers/generic.md)

## Implement one path from layout to result

Keep the public function short. Validate options, discover the layout once,
read bounded metadata, build requested elements, link completed tables,
assemble `SpatialData` and attach provenance.

| Module | Responsibility |
| --- | --- |
| `__init__.py` | Export the public reader and any intentional public operations. |
| `_reader.py` | Validate public options and orchestrate products, dependencies and assembly. |
| `_layout.py` | Normalize the root, detect the format version and resolve artifacts. Pair version-specific sources with their encoding and column types. |
| `_metadata.py` | Read bounded acquisition declarations into typed values. Xenium's experiment, panels and metrics have distinct parsers. Keep pixel decoding and element construction with their product owners. |
| `_version.py` | Interpret format declarations where compatibility or family selection has its own rules. Xenium maps documented major versions to families, including its legacy unversioned case. |
| `_schemas.py` | Declare tabular types and roles, required and optional fields, nullability, duplicate and additional-column policy, and reader-owned column validation. |
| `_tables.py` | Open table sources, project fields, build expression, align annotations and prepare the owned AnnData. |

Use a frozen, slotted layout with validated paths. Give mutually exclusive
versions or modes separate records when their required artifacts differ. Keep
parsing and model construction in product modules that accept the validated
paths and the facts they need. Introduce modules such as `_images.py`,
`_labels.py`, `_transcripts.py` and `_geometry.py` for products with distinct
contracts. A small reader can keep discovery and assembly in one module.
Split when a source schema, coordinate transform or resource lifetime needs
independent testing. Several producer releases can use the same parser.
Introduce a version-specific parser when required artifacts or their meaning change.

When filenames identify regions, planes or product types, apply the selection
before resolving candidate paths or inspecting their contents. Test this by
placing a broken file in an unselected group and reading a selected group.
Keep calibration dependencies explicit. For example, Visium HD needs the
native 2 µm positions even for a 16 µm read. Stereo-seq can calibrate a
registered image from a GEF only after establishing that they share a sample.
[Visium HD](../readers/visium_hd.md) · [Stereo-seq](../readers/stereoseq.md#coordinates-and-geometry)

Discovery resolves ambiguity before expensive reads and gives all products the
same view of the dataset. A schema test can then validate a column role without
loading a raster or constructing a SpatialData object. Validate cross-artifact
relationships where the inputs meet. For example, a schema can validate barcode
spelling, while table assembly can check that every expression barcode has a
position. Linking the completed table after filtering and target construction
keeps each declared region and identifier aligned with the result. In the
[Pyxa reader](../readers/pyxa.md), the count table always targets one XYZ point
per metadata cell. Its slice polygons and transcripts carry repeated cell IDs
as annotations. See [choosing a table target](tables.md#choose-the-table-target)
when several elements represent the same cells.

Use the [implementation contracts](contracts.md#choose-a-shared-utility) to
choose the right decoder and validation boundary. Keep coordinate meaning,
feature roles, identity and geometry filtering in the reader. Generic image
and GeoJSON entry points build a single element directly and need no dataset
layout object.

For a walkthrough of a single-library reader, see [How the Visium reader works](visium-walkthrough.md). For version-specific input trees and their effects on element identity, see [Xenium](../readers/xenium.md).

## Write module docstrings

Every new or substantially changed reader implementation module, including
private modules and shared reader utilities, must have a NumPy-style module
docstring. Start with a one-line summary. Follow it with enough detail for a
maintainer to trace the input through the decisions the module owns to its
output. A package initializer that only re-exports an entry point can name
that entry point and its scope.

Use Xenium's `_version.py`, `_cells.py` and `_transcripts.py` as examples.
The version docstring identifies the manifest fields and the older runs that
omit them. The cell-store and transcript docstrings describe how source IDs,
array order and physical coordinates reach the output. Cite the manufacturer
where it defines a field or distinguishes two plausible interpretations.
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
- **CLI.** Add the Click command under
  `src/spatialdata_io/_cli/commands/`. Import the command in
  `src/spatialdata_io/_cli/__init__.py` and register it with
  `cli.add_command()`. Keep the scientific reader import inside the command
  so CLI help can load independently. Reuse the shared input/output, path
  and raster options from `_cli/_common.py` where applicable. Match the
  reader's option names, types, defaults, cardinality and selections, and
  pass the result to `write()` for dataset-to-Zarr commands. Check options
  with `python -m spatialdata_io` followed by the command name and `--help`.
- **Documentation.** Add a NumPy-style docstring and list the function in the
  appropriate autosummary block in `docs/api.md`. Add its guide to the
  appropriate toctree in `docs/readers/index.md`. Describe the expected file
  trees, reader options, products, coordinate and linkage semantics, deferred
  work and failure behavior. Show how a user can query or save the returned
  data. Put fixture download instructions and benchmark procedures in the
  developer guides. Sphinx generates the CLI reference from the
  registered command, so keep Click help and the guide's CLI examples
  consistent with the reader.
- Declare new direct runtime imports in `pyproject.toml`. Check source, tests,
  CLI, docs and packaging for usages before removing a dependency.
- Run the [checks for a reader change](testing.md#verify-a-reader-change)
  and [build the documentation](../contributing.md#building-the-docs-locally).

## Add a converter

Converters live under `src/spatialdata_io/converters/`. Define the source and
target models, mutation and ownership rules, and how the conversion treats
axes, coordinate frames, attachments and table linkage. Use the same tests
for numeric values, identity and persistence as appropriate. Document any
information the target representation cannot carry.
