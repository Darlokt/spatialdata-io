# Reader implementation guides

For a new format, start with [Add a reader](../add-reader.md).
To see the code for one complete Python read, [build a mask reader](rasters.md#write-a-small-mask-reader).

```{toctree}
:hidden:

Shared utilities, errors and warnings <contracts>
Rasters and geometry <rasters>
Tables and points <tables>
```

## Implement reader outputs

| Task | Guide |
| --- | --- |
| Resolve files and report failures | [Choose a utility](contracts.md#choose-a-shared-utility), [handle paths](contracts.md#resolve-artifacts), [raise or warn](contracts.md#errors-and-warnings), [record provenance](contracts.md#read-metadata-and-attach-provenance) |
| Load images or masks | [Choose a source](rasters.md#choose-a-raster-source), [interpret axes](rasters.md#interpret-axes-and-scale), [register grids](rasters.md#register-grids), [check lazy reads](rasters.md#verify-a-bounded-image-read) |
| Build shapes or points | [Validate polygons](rasters.md#polygonal-outputs), [project transcripts](tables.md#keep-point-records-lazy), [check ownership](tables.md#check-identities-before-filtering) |
| Assemble an AnnData table | [Parse counts](tables.md#expression-annotation-storage-and-linkage), [link rows](tables.md#choose-the-table-target), [declare coordinates](tables.md#write-an-anndata-position-declaration) |

## Change a reader

- For an API or output change, [update callers and remove the old interface](../readers.md#make-a-breaking-change).
- For a new vendor format version, [identify what changed](../readers.md#bind-format-differences-at-discovery)
  and [test each layout](../testing.md#distinguish-format-versions).
- For a new output, [define its selection](../readers.md#choose-how-callers-select-outputs),
  [name the result](../readers.md#name-the-returned-elements) and [match the CLI](../readers.md#match-the-cli-to-the-python-reader).
- For a bug, [reproduce the failure](../testing.md#choose-cases-that-distinguish-behavior)
  and [find the responsible module](../readers.md#implement-one-path-from-layout-to-result).

## Check your change

[Run focused checks](../testing.md#verify-a-reader-change) and
[review the submission checklist](../add-reader.md#before-opening-a-pull-request).
