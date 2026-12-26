# Reader implementation guides

For a new format, start with [Add a reader](../add-reader.md). To try a
complete example in one Python session, [build a mask reader](rasters.md#write-a-small-mask-reader)
and check a crop without downloading data.

```{toctree}
:hidden:

Shared utilities, errors and warnings <contracts>
Rasters and geometry <rasters>
Tables and points <tables>
```

## Change a reader

| If you need to… | Start here |
| --- | --- |
| Fix a bug | [Capture the failing case](../testing.md#choose-cases-that-distinguish-behavior), then [locate the module that owns the decision](../readers.md#implement-one-path-from-layout-to-result). |
| Support another export version | [Identify the version during discovery](../readers.md#bind-format-differences-at-discovery) and [test each layout](../testing.md#distinguish-format-versions). |
| Add a product | Define [selection and dependencies](../readers.md#choose-how-callers-select-outputs), [element keys](../readers.md#name-the-returned-elements) and the [matching CLI options](../readers.md#match-the-cli-to-the-python-reader). |
| Replace a public option or key | [Update consumers and remove the old interface](../readers.md#make-a-breaking-change). |
| Share code between readers | [Check existing utilities](contracts.md#choose-a-shared-utility) and [establish a common contract](contracts.md#decide-when-to-share-code). |

## Implement reader outputs

1. **Find the inputs.** [Resolve files and overrides](contracts.md#resolve-artifacts),
   [read declarations](contracts.md#read-metadata-and-attach-provenance)
   and [identify the source of a failure](contracts.md#errors-and-warnings).
2. **Build the selected elements.** Choose the relevant guide below.
3. **Assemble the result.** [Check names](contracts.md#element-and-annotation-names),
   [link tables to final targets](tables.md#choose-the-table-target)
   and [attach provenance](contracts.md#publish-the-import-record).

| Output | Implementation |
| --- | --- |
| Image or labels | [Choose a decoder](rasters.md#choose-a-raster-source), [interpret axes](rasters.md#interpret-axes-and-scale) and [register grids](rasters.md#register-grids). |
| Polygons | [Check ownership](tables.md#check-identities-before-filtering) and [apply the geometry policy](rasters.md#polygonal-outputs). |
| Transcript points | [Project the source fields](tables.md#tabular-sources-and-execution) and [preserve lazy partitions](tables.md#keep-point-records-lazy). |
| AnnData | [Read expression](tables.md#expression-annotation-storage-and-linkage), [align observations](tables.md#check-identities-before-filtering) and [declare positions](tables.md#write-an-anndata-position-declaration). |

## Check your change

[Run focused checks](../testing.md#verify-a-reader-change), including
[a bounded crop](rasters.md#verify-a-bounded-image-read) for rasters.
[Reopen the CLI store](../reader-workflow.md#check-the-stored-result)
and work through the [submission checklist](../add-reader.md#before-opening-a-pull-request).
