# Working with large datasets

Estimate the size of the products you plan to read. A small compressed
export can expand into a large count table, many polygons or a stack of
image planes.

## Limit the first read

1. [Select only the products you need](selection.md). Avoid discovery if a
   directory includes large optional products. Restrict regions, bin sizes
   or image levels when the reader offers those choices.
2. Check **Performance and memory** in the [reader guide](../../readers/index.md).
   Expression tables and geometries can occupy memory as soon as the reader
   returns. Changing image chunks does not reduce their size.
3. Inspect image dimensions, channels and dtype before loading pixels.
   For a 20,000 × 20,000 plane of 16-bit integers, the pixels alone take
   800 MB. Four such channels take 3.2 GB before temporary arrays.

For a [base array](rasters.md#select-the-base-array) called `image`,
inspect `image.sizes`, `image.dtype` and `image.chunks` without loading
pixels. Use `image.nbytes / 2**30` for the uncompressed size of that
level in GiB. Peak memory also depends on how many chunks and temporary
arrays the operation needs at once.

## Read a small area

For a single-scale image, use `image.isel(c=0, y=slice(0, 256), x=slice(0, 256))`
before computing the result. For volumes, select a Z plane too. For a
pyramid, [select the native grid](rasters.md#select-the-base-array) first.
A small selection may still decode a whole compressed strip or a complete
PNG or JPEG.

## Plan the write

- [Choose chunks and pyramid levels](rasters.md) for the viewer or analysis.
  Use `scale_factors=()` or `--scale-factors none` for one resolution when
  you do not need a pyramid.
- Check free space for the output and any intermediate files. Writing
  materializes the selected lazy data and any generated levels. See
  [output encoding](../../reference/cli.md#output-encoding) for compression options.
- Start with one sample and measure memory and disk usage before increasing
  the number of parallel conversions. [Reopen the store](saving.md) for
  repeated reads. Keep the original export available until you have verified
  the conversion.
