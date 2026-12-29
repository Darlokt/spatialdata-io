# CSV streams and partitions

[Shared utilities](../README.md) · [Reader guide to tabular sources](../../../../../docs/development/implementation/tables.md#tabular-sources-and-execution)

Readers specify compression, the full header and projected Arrow types.
Sequential reads and lazy partitions differ in how they find record
boundaries. Only the sequential path can support quoted multiline fields.

## Sequential streams

[streams.py](streams.py) opens the literal path. Compression comes from the
logical artifact because resolving a staged link can change its suffix.
`open_binary_stream()` also serves non-CSV data such as Matrix Market records.

The gzip decoder treats concatenated members as one stream. At a member
boundary it carries unused bytes into the next decoder, skipping zero
padding. Within a member it feeds unconsumed bytes back to the same decoder.
The buffered stream reports positions in decompressed bytes. A header-only
read can finish before the decoder checks the member trailer.

`open_csv_stream()` closes the stream and applies `csv_errors()` throughout
batch iteration. The gzip decoder reports corruption and truncation where
it encounters them. The CSV handler translates Arrow parse and Unicode
decoding failures to `ReaderFormatError`. Filesystem errors retain their
native fields.

## Header ownership

[header.py](header.py) consumes one physical line from a borrowed binary
stream and leaves it open at the first record. For a path it owns the
stream and closes it. Small reads detect bare carriage returns early,
including when a CRLF pair straddles two reads. The complete header must
fit in one Arrow block. An optional byte limit includes the decompressed
UTF-8 byte-order mark and line ending.

Arrow removes the initial byte-order mark and decodes quoted field names
before duplicate detection. For example, `id,"id"` contains two instances
of the same name. The full header stays in source order even when the
projection reorders columns.

## Lazy partitions of plain files

[blocks.py](blocks.py) uses the file size and the validated header to
construct the graph without reading data records. The default target is
8 MiB. Each task opens its own byte range and closes the file before parsing.

Adjacent ranges align their shared boundary forward to the byte after LF
or to the end of the file. The first task removes the header. A long line
belongs to one partition and can leave several following partitions empty.
A final record needs no trailing LF. Changing the target can change the
generated row labels and partition count while preserving record order
and values. Divisions remain unknown.

## Decoding complete records

[records.py](records.py) receives headerless bytes from the plain-file
tasks or from a reader that decompresses independent members. Both paths
use the same checks before Arrow projects the columns.

- LF and CRLF end physical lines. A bare CR or an odd number of double
  quotes on a line fails. The parity check catches split quoted fields
  but allows some malformed quoting. Arrow handles doubled quotes and
  quoted delimiters within a line.
- A leading U+FEFF in a data block belongs to the first field. Prepending
  a blank line in this case prevents Arrow from consuming it as a file
  marker when a partition starts there.
- Arrow checks the full record width, including skipped fields. Projected
  columns follow schema order and retain pandas Arrow dtypes even in empty
  partitions. Empty text and `NA` remain literal. An empty numeric field fails.

The Arrow parser starts with a 1 MiB block and grows it to fit longer
records. A record beyond Arrow's block size range fails. Neither the parser
default nor the Dask target caps the memory needed for one oversized record.

The [CSV tests](../../../../../tests/unit/readers/_utils/csv/) exercise
stream closure, boundary placement, projection and failures deferred until
the affected partition runs.
