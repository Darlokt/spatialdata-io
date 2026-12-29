# Structured metadata

[Shared utilities](../README.md) · [Reader guide to metadata and provenance](../../../../../docs/development/implementation/contracts.md#read-metadata-and-attach-provenance)

## JSON objects

[json.py](json.py) uses the same parser for embedded text, UTF-8 bytes
and files. A file read with `max_bytes` requests at most one extra byte to
detect overflow before decoding. Without a limit the entire file is read.
The file closes on success and failure. For embedded metadata, the
container owner bounds the read and closes the store.

The parser accepts a top-level object and returns newly owned plain
dictionaries. It rejects a byte-order mark and decodes bytes as strict
UTF-8. Duplicate decoded names fail at every nesting level, including
names that differ only in their escape spelling.

Numbers must fit the finite float range. The parser rejects `NaN`,
`Infinity`, `-Infinity`, overflowing floats such as `1e400` and integers
outside that range. Integers retain their original Python integer values.
A later conversion to float64 can still lose precision.

## HDF5 text attributes

[hdf5.py](hdf5.py) accepts a scalar attribute already read by the store
owner. A zero-dimensional array is unwrapped first.

| Attribute representation | UTF-8 check |
| --- | --- |
| `bytes` or `numpy.bytes_` | Decode strictly. |
| `str` or `numpy.str_` | Require text that can be encoded as strict UTF-8. |

For example, h5py's `surrogateescape` handling can expose the stored byte
`0xff` as the lone surrogate `\udcff`. Both representations fail the
UTF-8 check. Invalid UTF-8, empty text and nonscalar arrays raise
`ReaderFormatError` naming the attribute. NUL characters are allowed in
these attributes. [10x field decoding](../counts/README.md) applies its
own restrictions to expression annotations.
