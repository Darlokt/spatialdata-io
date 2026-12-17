"""Attach versioned descriptions of reader and converter coordinate snapshots."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict

if TYPE_CHECKING:
    from anndata import AnnData

POSITIONS_KEY = "spatialdata_io_positions"


class CoordinateDescription(TypedDict):
    """Describe established XY semantics; source interpretation stays reader-owned."""

    axes: list[Literal["x", "y"]]
    units: Literal["micrometer", "pixel", "grid", "unknown"]
    position: str
    calibration: NotRequired[dict[str, str]]


class FixedFrame(CoordinateDescription):
    """Identify one frame without allocating a constant observation column."""

    frame: str


class RowFrames(CoordinateDescription):
    """Reference observation-aligned categorical frame identifiers."""

    frame_key: str


type PositionDescriptions = dict[str, FixedFrame | RowFrames]


class PositionsMetadata(TypedDict):
    """Declare project-owned snapshot semantics, independently of table linkage."""

    schema_version: Literal[1]
    coordinates: PositionDescriptions


def set_position_metadata(table: AnnData, descriptions: PositionDescriptions) -> None:
    """Replace the position declaration on an owned table, clearing it when empty.

    The producer supplies the complete descriptions of its aligned ``obsm``
    arrays and transfers ownership of the mapping. Coordinates and table
    linkage are left untouched.
    """
    if not descriptions:
        table.uns.pop(POSITIONS_KEY, None)
        return
    metadata: PositionsMetadata = {"schema_version": 1, "coordinates": descriptions}
    table.uns[POSITIONS_KEY] = metadata
