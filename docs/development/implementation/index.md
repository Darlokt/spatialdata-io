(development)=
# Reader implementation guides

Start by [setting up a checkout](../contributing.md#installing-dev-dependencies).
If you are [adding a reader](../add-reader.md), try an existing offline
test and use its fixture as a starting point.

```{toctree}
:hidden:

Shared utilities <contracts>
Rasters and geometry <rasters>
Tables and points <tables>
```

## Change a reader

| I need to… | Start here |
| --- | --- |
| Support a new export version | [Identify what changed](../readers.md#bind-format-differences-at-discovery) and [test each layout](../testing.md#choose-cases-that-distinguish-behavior). |
| Add an output or option | [Define its selection](../readers.md#choose-how-callers-select-outputs), [name the result](../readers.md#name-the-returned-elements) and [match the CLI](../readers.md#match-the-cli-to-the-python-reader). |
| Trace a conversion | [Follow a Xenium selection](../reader-workflow.md) from synthetic input to a reopened Zarr store. |
| Fix a reader bug | [Reproduce the failure](../testing.md#choose-cases-that-distinguish-behavior) and [find the responsible module](../readers.md#implement-one-path-from-layout-to-result). |
| Update a guide | [Document the public contract](../readers.md#document-the-public-contract) and [preview the site](../contributing.md#building-the-docs-locally). |

## Implement reader outputs

Use [the shared utilities](contracts.md) for file discovery, errors, metadata and
provenance. Consult [rasters and geometry](rasters.md) for lazy pixel access,
transformations and invalid polygons. Use [tables and transcript points](tables.md)
for sparse counts, Arrow schemas, AnnData positions and region linkage.

## Check your change

Run [offline tests and coverage](../testing.md#verify-a-reader-change). If you
need a real export, [download or register a dataset](../datasets.md).
Use the [submission checklist](../add-reader.md#before-opening-a-pull-request)
before opening a pull request.
