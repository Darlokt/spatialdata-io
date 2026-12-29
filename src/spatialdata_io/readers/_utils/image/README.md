# Lazy raster I/O

[Shared utilities](../README.md) · [Reader guide to raster outputs](../../../../../docs/development/implementation/rasters.md#choose-a-raster-source)

Inspection establishes shape, dtype and axes without running pixel tasks.
A Dask graph carries validated paths and immutable selection facts. Each
task opens its source, reads a selection and releases its resources even
on failure. Readers choose the series, levels, channels, transforms and
SpatialData model.

| Source | Smallest read unit available here |
| --- | --- |
| [TIFF](tiff/read.py) | A tile, a strip or a directly addressable row, grouped into tasks as described below |
| [PNG](png.py) and [JPEG](jpeg.py) | One decoded frame |
| [Zarr](zarr.py) | One logical chunk, including the inner chunk of a shard |

## TIFF and OME metadata

[Inspection](tiff/metadata.py) records the storage shape, axes, native
chunks, dtype and sample colour for each series level. These can differ
between levels. A [selection](tiff/selection.py) binds one series and
level or one physical page to its inspected storage. The graph needs only
the index, path, shape, dtype, source identity and row access information.
The complete `ome_types` model stays with the inspected metadata and is
treated as read-only.

Three optional descriptions serve different purposes.

| Inspection option | Facts retained |
| --- | --- |
| `include_base_planes` | Physical file, image file directory (IFD), orientation and compression in logical base-plane order, including linked members. `require_top_left()` checks every plane for an absent orientation tag or value 1. |
| `include_pages` | Top-level IFDs in entry-file order. [Page metadata](tiff/_pages.py) includes description, software, resolution, position, orientation, photometric and sample tags. |
| `include_imagej_labels` | ImageJ labels in storage order when present. |

Description and software tags have a 1 MiB limit each. The ImageJ
metadata tag has a 16 MiB limit for label extraction. These checks
apply after tifffile's own IFD parsing and series discovery, which can
already read tag values. Resolutions and positions retain their source
numerators and denominators. Readers decide whether these tags establish
physical calibration.

### Logical planes and linked files

[OME validation](tiff/_ome.py) checks the declared base XYZ dimensions
against storage, retaining singleton X and Y and treating omitted Z as
one plane. Packed samples do not contribute spatial dimensions. This
check also applies when a reader selects a reduced level or supplies an
axis override. A fallback series without a verified OME association
cannot supply OME calibration.

Every logical plane must identify an available file and IFD. Inspection
checks starting Z/C/T coordinates, rejects explicit zero plane counts
and compares mapping intervals in both directions. Repeated declarations
of the same assignment are valid. Conflicting assignments, missing planes
and incompatible linked XY grids fail before graph construction.

A UUID equal to the document UUID refers to the inspected file even
after a rename. The first reference to an external UUID must supply a
filename. Later references can omit it or resolve to the same path.
Linked paths are relative to the TIFF directory. Absolute references,
parent traversal and symlinks escaping that directory fail. Tasks check
the selected planes again when reopening the file because the Zarr
decoder could otherwise fill a missing linked plane with zeros.

## TIFF read granularity

[tiff/read.py](tiff/read.py) keeps native tile chunks when the tiles
cover part of a row. Strips and full-width tiles are grouped into row
bands with a target of at most 16 MiB of decoded data. For small planes
the scheduler aims for four bands where storage boundaries allow.
`row_target` can lower the height using the output chunk size along the
physical row axis. A single indivisible segment or row can exceed either
target. Rechunking the result to span a plane can still request every band.

The task chooses a decoding path according to the inspected storage and
the requested slice.

- [Direct rows](tiff/_rows.py) can split a strip when uncompressed bytes
  are in final pixel order and the payload extent is verified. This also
  covers contiguous ImageJ stacks with several planes behind one IFD.
- [Single-tile reads](tiff/_tiles.py) can decode a local YX or interleaved
  YXS tile with the plane's offsets and JPEG tables. A series transform
  prevents this shortcut. Edge tiles are cropped to the requested extent.
- Other selections use a short-lived tifffile Zarr store. Before handing
  off byte-aligned YX, YXS or SYX strips, the task checks declared sizes
  against the actual row count, including a shorter final strip. A zero
  offset and zero length retain sparse fill semantics.

An ineligible layout can take another path. A decoding error propagates
with the selected page or level and slice. Each task compares the result
shape and dtype with the graph's expectations.

## Encoded frames and Zarr chunks

PNG and JPEG have separate header parsers. They use small buffered reads
and seek past ancillary payloads without imposing a total header size
limit. [_encoded.py](_encoded.py) checks for positive dimensions and an
addressable decoded size. Its single task memory-maps the file and checks
the decoded frame against the header. Binding the codec to the decoder
keeps Dask from treating a codec string as a key in a merged graph.
Even a small crop decodes the whole frame.

For Zarr v2 and v3, [zarr.py](zarr.py) builds a graph from the selected
array metadata without opening the store. Each task reopens the store
read-only and reads the array metadata again. ZIP tasks also reread the
central directory. Uncompressed, unencrypted ZIP members allow byte-range
access to a shard index and individual encoded chunks. Outer ZIP compression
can make those seeks expensive even when the inner chunk is small.

Directory tasks apply the store's [path policy](../paths/README.md)
to the keys they access. Missing chunks and absent directory prefixes
use the declared fill value. A missing v2 chunk with null fill has no
defined pixels and fails when selected. A dangling symlink or an existing
entry of the wrong kind also fails.

## Axes and channel identity

[Axis normalization](axes.py) checks for omitted nonsingleton axes and
requires explicit permission to insert an axis. One lazy slice removes
unused singletons and inserts missing axes at the front, preserving
singleton X and Y. This puts YX in CYX order when adding a channel.
A final transpose handles other target orders.
[Planar normalization](cyx.py) maps samples to channels and can insert
a missing C. Incompatible file axes raise `ReaderFormatError` while an
incompatible caller override raises `ValueError`.

[channels.py](channels.py) compares the declared axes with the reader's
interpretation **before** normalization loses that correspondence.
For example, reinterpreting Z as C gives positional labels even when
the file also contains OME channel records.

| Output channel axis | Correspondence |
| --- | --- |
| Declared C | `ome_channels` |
| Declared S without C | `ome_samples` |
| Declared S beside C | `samples_beside_channels` |
| Another axis reinterpreted as channels | `positional` |
| Added singleton with neither C nor S declared | `ome_channels` |
| Added singleton with C or S declared | `positional` |

For `ome_channels` and `ome_samples`, [ome.py](ome.py) uses channel
names if all are nonempty and unique, otherwise unique OME IDs. For
samples it expands each record in sample order, for example
`Channel:0:0:sample:0`. Mismatched counts or duplicate fallback IDs
fail even if a colour declaration will supply the final labels.

Declared colour takes precedence on the samples axis. The other choices
in order are matching OME identifiers and positional coordinates.

| Source | RGB | RGBA |
| --- | --- | --- |
| TIFF | RGB without extra samples or JPEG-compressed interleaved YCbCr decoded to RGB | RGB with one associated or unassociated alpha sample |
| PNG | Colour type 2 or 3 without transparency | Type 6 or type 2 or 3 with `tRNS` |
| JPEG | Three components decoded to RGB | Never |

An unspecified extra sample, a palette TIFF or grayscale with alpha
does not establish RGB(A). Channel count and dtype alone are insufficient.

## Calibration and output grids

[units.py](units.py) separates OME-XML length symbols from OME-Zarr
spatial unit names. OME physical sizes convert to positive finite
micrometres with one rounding. An absent size remains unknown. An invalid
present value fails even if another axis lacks a size. Two known sizes
for one axis must agree within a relative tolerance of `1e-12`, enough
for last-bit differences between equivalent calculations.

[Preview checks](preview.py) use width and height in that order. Each
preview contributes one pixel of rounding per axis, converted to the
current grid with the ratio of declared scales. An original image adds
no rounding allowance. Registration still uses the declared scale.

[Raster options](options.py) derive model chunks and generated levels
from the same spatial sizes. Labels omit the channel chunk. A CYX tuple
used for a volume takes its Z size from the [volume defaults](../../../_raster_defaults.py).
Automatic levels halve each axis while it exceeds 1.5 chunks, rounding
down at each step. Explicit factors apply to all spatial axes and must
leave at least one sample per axis. Labels wider than 32 bits stay at
native resolution because downsampling can round IDs.

The [bounded read checks](../../../../../docs/development/implementation/rasters.md#verify-a-bounded-image-read)
cover both source access and the resulting native grid.
