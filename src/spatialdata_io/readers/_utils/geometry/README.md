# Polygon construction and topology

[Shared utilities](../README.md) · [Reader guide to polygonal outputs](../../../../../docs/development/implementation/rasters.md#polygonal-outputs)

An open ring is malformed input. A closed ring that crosses itself can
be constructed and then classified as invalid. This distinction lets a
reader preserve the source topology under `invalid_geometries="keep"`
without silently closing a ring.

## Constructing mixed GeoJSON geometries

[geojson.py](geojson.py) consumes Polygon and MultiPolygon objects from
the [strict JSON decoder](../metadata/README.md). Every polygon needs a
shell. Each ring must contain at least four XY pairs with equal first and
last vertices. The decoder guarantees finite numbers. The ring check
also rejects booleans and numeric strings before conversion to float64,
where integers beyond 2⁵³ can lose precision.

The constructor checks closure before calling Shapely, which could
otherwise close a ring implicitly. It flattens the vertices once and
records offsets for rings, polygon parts and geometries. One vectorized
call builds the MultiPolygons in source order, preserving holes and part
order. Only rows declared as Polygon are unwrapped. A MultiPolygon with a
single part therefore retains its type. Structural errors identify the
geometry's position.

## Classifying topology

[policy.py](policy.py) computes the inverse of `shapely.is_valid` on a
one-dimensional array of present, nonempty geometries. The mask stays in
source order. For `"raise"`, positional lookup against aligned identifiers
reports the total invalid count and up to ten examples, even when index
labels differ from row offsets.

Readers check missing geometries and unknown owners before filtering.
Only the reader can determine whether dropping a polygon also removes
other shapes or table rows belonging to its owner.
