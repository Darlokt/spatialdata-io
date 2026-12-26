# Selecting elements

Decide which measurements and spatial objects you need. Check the
[reader guide](../../readers/index.md) for the exact selectors, required files
and resulting keys. One selector can create several elements. For example,
Visium `spots` returns both a table and spot circles.

## Defaults, explicit selections and discovery

| Goal | Python | CLI |
| --- | --- | --- |
| Use the reader's defaults | Omit `elements` | Omit `--elements` |
| Require specific products | `elements=("table", "cell_labels")` | `--elements table --elements cell_labels` |
| Discover available products | `elements="all"` | `--elements all` |

The explicit example uses Xenium names. Curio and Generic have fixed
outputs and do not accept `elements`.

- **Defaults** can include both required and optional products. A missing
  required file fails the read.
- **An explicit sequence** replaces the defaults. Every requested product
  must be available. In Python, use `("cell_labels",)` for a single choice.
  On the CLI, repeat the flag once per product.
- **Discovery** looks within the selected sources. It can read a partial
  dataset and can also add derived products. Missing dependencies of a
  present product, ambiguous matches and malformed files still fail.
  Explicit overrides, feature filters and opt-in analyses still apply.
  Use the scalar `"all"` alone.

Use explicit selections in [automated conversions](../automation.md) when
downstream steps depend on fixed outputs.

## Limit memory use on large datasets

Start with one region, bin size or image level if the reader supports it.
Choose products explicitly when discovery would include large optional files.
Check **Performance and memory** in the [reader guide](../../readers/index.md)
before expanding the selection.

- Counts and geometries can occupy memory as soon as the read finishes.
  Smaller image chunks won't shrink these tables or polygons.
- Images and masks load on demand. [Estimate the uncompressed size](rasters.md#estimate-image-size)
  before loading a full plane. [Writing the store](saving.md) reads the
  selected data and generates any requested pyramid levels.

Before converting a batch, measure memory and disk usage on one sample.
Allow space for the [output and intermediate files](rasters.md#choose-image-chunks-and-pyramid-levels).
Keep the original export until you have [verified the store](saving.md).

## Keep a table and its target together

In the [Xenium example](../../getting-started/first-conversion.md#get-the-experiment), the default
table target is the cell mask. If you want circles instead, request them
and set the target. This selection uses the cell measurements and count
matrix without reading the segmentation mask.

::::{tab-set}
:::{tab-item} Python
:sync: python

```python
from spatialdata_io import xenium

sdata = xenium(
    "mouse-ileum",
    elements=("table", "cell_circles"),
    table_target="cell_circles",
)
sdata.write("circles.zarr")
```
:::
:::{tab-item} Command line
:sync: cli

```bash
python -m spatialdata_io xenium -i mouse-ileum -o circles.zarr \
    --elements table --elements cell_circles --table-target cell_circles
```
:::
::::

The result contains `tables["table"]` linked to `shapes["cell_circles"]`
by cell ID. Circles represent centres and sizes. Use boundaries or masks
when you need the actual cell extent.

For an unlinked table, Atera, seqFISH and Xenium accept
`elements=("table",), table_target=None` or `--elements table --table-target none`.
Other formats can have fixed pairs. [Check the link after writing](saving.md#check-a-linked-table).
