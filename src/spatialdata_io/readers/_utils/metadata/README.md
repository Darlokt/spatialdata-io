# Structured metadata

This private package owns one strict JSON-object boundary for small metadata
used by reader layouts, and one strict text decoder for HDF5 attribute values:

```python
from spatialdata_io.readers._utils.metadata.hdf5 import decode_hdf5_text
from spatialdata_io.readers._utils.metadata.json import parse_json_object, read_json_object
```

`read_json_object()` consumes an `ArtifactFile` already normalized by the
shared path package. It does not resolve, stat, or revalidate the path.
Pass `max_bytes` to enforce a reader's file size limit before decoding. The
read includes at most one extra byte to detect overflow.
`parse_json_object()` applies the same contract to embedded text or UTF-8
bytes. The reader owns the container and bounds the member read. The
reader identifies the file or member if parsing fails.

## JSON contract

Files and embedded bytes must contain strict UTF-8 without a byte-order mark.
The parser requires a top-level object and returns newly owned plain
dictionaries. It rejects duplicate decoded keys at every level, `NaN`,
`Infinity`, `-Infinity`, overflowing floats such as `1e400` and integers
outside the finite float range.

Parsing is eager. Without a limit, `read_json_object()` consumes the whole
file. It closes the stream on success and failure, preserves I/O exceptions
and raises `ReaderFormatError` for malformed content. The reader that
selected the file adds the source note around parsing and field validation.

## HDF5 text attributes

`decode_hdf5_text(value, /, *, attribute)` turns one attribute
value, as h5py returns it, into nonempty UTF-8 text:

- `bytes` and `numpy.bytes_` (fixed-length strings) are decoded strictly;
- `str` and `numpy.str_` (variable-length strings) are first re-encoded with
  `surrogateescape`, because h5py decodes them with that handler: invalid
  UTF-8 such as `b"\xff"` arrives as `"\udcff"` and is rejected rather than
  accepted as text;
- a 0-d array is unwrapped to its element;
- any other value, invalid UTF-8 and empty text raise `ReaderFormatError` with
  the attribute name. The store owner identifies the file. NUL characters
  are allowed.

The caller reads the attribute while it owns the open store; the decoder
never opens files. Multi-element arrays (for example 10x `library_ids`) and
the meaning of the text stay with the reader.

## Ownership boundaries

Readers retain artifact discovery, required keys, nested
schema validation, numeric ranges, units, and format-version interpretation.
The package does not open HDF5 or Zarr stores (it only decodes attribute values a reader already read), build GeoJSON geometry, read YAML,
remote streams or arbitrary JSON arrays. It contains no
vendor conditions, model construction, raster or tabular work, schema callback,
cache, or universal size limit.
