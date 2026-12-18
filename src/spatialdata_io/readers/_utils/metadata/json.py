"""Implement strict JSON-object parsing for private reader layouts.

The module owns only the strict JSON contract: UTF-8 text, a top-level object,
unique object names and numbers that are finite as floats. Readers retain
artifact discovery, schema validation, version semantics, and interpretation
of metadata values.
"""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING, Never, cast

from spatialdata_io.readers._utils.errors import (
    ReaderFormatError,
)

if TYPE_CHECKING:
    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile

# SpatialData stores reader attributes as JSON. Tuples and non-string keys
# would change representation when the store is reopened.
# Compatibility TODO (SpatialData)
# Use its JSONValue type once every supported version exports it from a public module.
type JsonValue = dict[str, JsonValue] | list[JsonValue] | str | int | float | bool | None

_EXPECTED = "a UTF-8 JSON object with unique names and finite numbers"
_DUPLICATE_NAME = "a duplicate object name"
_NUMBER_OVERFLOW = "a number outside the finite float range"
_NONSTANDARD_NUMBER = "a nonstandard non-finite numeric constant"
_JSON_VALUE_KINDS: dict[type[object], str] = {
    type(None): "null",
    bool: "boolean",
    int: "number",
    float: "number",
    str: "string",
    list: "array",
}


class _JsonContentError(ValueError):
    """Strict-JSON violation raised by a decoder hook and reported as ``ReaderFormatError``."""

    found: str

    def __init__(self, found: str) -> None:
        """Store the description of the offending content."""
        self.found = found
        super().__init__(found)


def _plain_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Build a plain dictionary from object pairs, rejecting duplicate names."""
    result: dict[str, object] = {}
    for name, value in pairs:
        if name in result:
            raise _JsonContentError(_DUPLICATE_NAME)
        result[name] = value
    return result


def _finite_float(value: str) -> float:
    """Parse a JSON float, rejecting a literal that overflows to infinity."""
    result = float(value)
    if not math.isfinite(result):
        raise _JsonContentError(_NUMBER_OVERFLOW)
    return result


def _finite_integer(value: str) -> int:
    """Parse a JSON integer, rejecting one outside the finite float range."""
    # Readers compare and convert numbers as floats; an integer beyond the
    # float range would otherwise surface later as a bare OverflowError.
    result = int(value)
    try:
        float(result)
    except OverflowError:
        raise _JsonContentError(_NUMBER_OVERFLOW) from None
    return result


def _reject_nonstandard_constant(_value: str) -> Never:
    """Reject the ``NaN`` and ``Infinity`` literals that strict JSON does not define."""
    raise _JsonContentError(_NONSTANDARD_NUMBER)


def parse_json_object(text: str | bytes, /) -> dict[str, object]:
    """Parse JSON text as an owned JSON object.

    Use this for JSON embedded in another container, such as an HDF5
    attribute; use :func:`read_json_object` for a JSON file.

    Parameters
    ----------
    text
        Decoded JSON text or strict UTF-8 bytes from the container.

    Returns
    -------
    dict[str, object]
        A newly owned plain dictionary. Nested JSON objects are plain
        dictionaries as well.

    Raises
    ------
    ReaderFormatError
        If the text is not strict JSON, contains duplicate object names, a
        non-finite number or an integer beyond the float range, exceeds parser
        limits, or does not have a top-level object.

    Notes
    -----
    The function does not validate or coerce vendor-specific keys and values.
    """
    if isinstance(text, bytes):
        # json.loads would also accept UTF-16, UTF-32 and byte-order marks.
        try:
            text = text.decode("utf-8")
        except UnicodeDecodeError as error:
            message = f"Expected {_EXPECTED}. Found content that is not valid UTF-8."
            raise ReaderFormatError(message) from error
    try:
        parsed: object = json.loads(
            text,
            object_pairs_hook=_plain_object,
            parse_constant=_reject_nonstandard_constant,
            parse_float=_finite_float,
            parse_int=_finite_integer,
        )
    except _JsonContentError as error:
        message = f"Expected {_EXPECTED}. Found {error.found}."
        raise ReaderFormatError(message) from error
    except json.JSONDecodeError as error:
        message = f"Expected {_EXPECTED}. Found malformed JSON at line {error.lineno}, column {error.colno}."
        raise ReaderFormatError(message) from error
    except RecursionError as error:
        message = f"Expected {_EXPECTED}. Found JSON nesting beyond the parser limit."
        raise ReaderFormatError(message) from error
    except ValueError as error:
        # Python's integer-string conversion limit.
        message = f"Expected {_EXPECTED}. Found a JSON numeric value beyond the parser limit."
        raise ReaderFormatError(message) from error

    if type(parsed) is not dict:
        message = f"Expected {_EXPECTED}. Found a top-level JSON {_JSON_VALUE_KINDS[type(parsed)]}."
        raise ReaderFormatError(message)

    # ``object_pairs_hook`` constructs every JSON object with this exact type;
    # typeshed necessarily types the dynamic decoder result as ``Any``.
    return cast("dict[str, object]", parsed)


def read_json_object(
    path: ArtifactFile,
    /,
    *,
    max_bytes: int | None = None,
) -> dict[str, object]:
    """Read one validated regular file as an owned JSON object.

    Parameters
    ----------
    path
        Canonical regular file previously validated by the shared path
        boundary. The path is borrowed and is not resolved or kind-checked
        again.
    max_bytes
        Optional positive file size limit including whitespace. Read at most
        one extra byte to detect overflow before UTF-8 decoding.

    Returns
    -------
    dict[str, object]
        A newly owned plain dictionary independent of the closed source file.
        Nested JSON objects are plain dictionaries as well.

    Raises
    ------
    ReaderFormatError
        If the file exceeds the limit, is not strict UTF-8 JSON or violates the contract of
        :func:`parse_json_object`.
    OSError
        If opening, reading, or closing the file fails. The original exception
        is preserved.

    Notes
    -----
    Parsing is eager because reader layout and version decisions need the
    metadata immediately. By default the whole file is read.
    """
    return parse_json_object(_read_bytes(path, max_bytes))


def _read_bytes(path: ArtifactFile, max_bytes: int | None) -> bytes:
    """Close the file and let the parser release the raw buffer before building the object."""
    if max_bytes is not None and max_bytes <= 0:
        message = "max_bytes must be positive"
        raise ValueError(message)
    with path.open("rb") as source:
        data = source.read() if max_bytes is None else source.read(max_bytes + 1)
    if max_bytes is not None and len(data) > max_bytes:
        message = f"Expected at most {max_bytes} bytes. Found an oversized JSON document."
        raise ReaderFormatError(message)
    return data
