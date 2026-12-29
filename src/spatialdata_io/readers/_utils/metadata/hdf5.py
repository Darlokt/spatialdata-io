r"""Decode one HDF5 attribute value as strict, nonempty UTF-8 text.

10x and other producers store text attributes either as fixed-length byte
strings, which h5py returns as ``numpy.bytes_``, or as variable-length strings,
which h5py returns as ``str``. h5py decodes variable-length strings with the
``surrogateescape`` error handler, so invalid UTF-8 arrives as a ``str``
holding lone surrogates (``b"\xff"`` becomes ``"\udcff"``)::

    stored                     h5py returns         result
    b"spaceranger-2.1.0" (S)   np.bytes_(...)       "spaceranger-2.1.0"
    "spaceranger-2.1.0" (vlen) "spaceranger-2.1.0"  "spaceranger-2.1.0"
    b"\xff" (vlen)             "\udcff"             ReaderFormatError
    0-d string array           np.ndarray, ndim 0   its element, as above

The decoder checks text and byte strings against the same strict UTF-8
contract. The reader owns the open HDF5 store, reads the attribute and
interprets its value, including any arrays such as ``library_ids``.
"""

from __future__ import annotations

import numpy as np

from spatialdata_io.readers._utils.errors import ReaderFormatError


def decode_hdf5_text(value: object, /, *, attribute: str) -> str:
    """Return an HDF5 attribute value as strict, nonempty UTF-8 text.

    Parameters
    ----------
    value
        Attribute value as returned by h5py: ``bytes``, ``numpy.bytes_``,
        ``str``, ``numpy.str_``, or a 0-d array of one of these.
    attribute
        Attribute name, used in error messages.

    Returns
    -------
    str
        The decoded text.

    Raises
    ------
    ReaderFormatError
        If the value is not text, is not valid UTF-8 (including lone
        surrogates from h5py's ``surrogateescape`` decoding), or is empty.
    """
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value[()]
    try:
        if isinstance(value, bytes):
            text = value.decode("utf-8")
        elif isinstance(value, str):
            text = str(value)  # pyrefly: ignore[unnecessary-type-conversion] - Convert numpy.str_ to built-in str.
            text.encode("utf-8")  # Reject lone surrogates left by h5py.
        else:
            message = f"Expected UTF-8 text. Found attribute {attribute!r} with value type {type(value).__name__}."
            raise ReaderFormatError(message)
    except UnicodeError as error:
        message = f"Expected UTF-8 text. Found non-UTF-8 bytes in attribute {attribute!r}."
        raise ReaderFormatError(message) from error
    if not text:
        message = f"Expected nonempty text. Found empty attribute {attribute!r}."
        raise ReaderFormatError(message)
    return text
