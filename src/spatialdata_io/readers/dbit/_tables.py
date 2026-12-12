"""Read the prepared map and eager H5AD and link its rows to observed squares.

The headerless axis map binds the B-then-A prefix of each observation to a
grid centre. The full ID, including any suffix, links the row to its square.
The owned table retains H5AD order and any imported positions move to
``spatial_source``. Only ``X`` and the optional ``counts`` layer become CSR arrays.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import anndata as ad
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

from spatialdata_io._positions import POSITIONS_KEY, PositionsMetadata
from spatialdata_io.readers._utils.csv.header import csv_errors
from spatialdata_io.readers._utils.csv.streams import open_csv_stream
from spatialdata_io.readers._utils.errors import ReaderFormatError, add_reader_context
from spatialdata_io.readers._utils.names import sanitize_column_names, sanitize_uns_keys
from spatialdata_io.readers._utils.table.annotations import prepare_anndata_dataframe
from spatialdata_io.readers._utils.table.linkage import parse_linked_table
from spatialdata_io.readers._utils.table.membership import TableLinkage
from spatialdata_io.readers._utils.table.owned import normalize_owned_anndata
from spatialdata_io.readers.dbit._geometry import make_grid
from spatialdata_io.readers.dbit._layout import BARCODE_CONTEXT, TABLE_CONTEXT
from spatialdata_io.readers.dbit._schemas import (
    BARCODE_TYPES,
    MAX_ROWS,
    OBS_COLUMNS,
    ORDINAL_DTYPE,
    UNS_KEYS,
    decode_barcodes,
    spot_ordinals,
    validate_annotations,
    validate_table,
)

if TYPE_CHECKING:
    import geopandas as gpd

    from spatialdata_io.readers._utils.paths.artifacts import ArtifactFile
    from spatialdata_io.readers._utils.table.owned import SparseDuplicateSummary
    from spatialdata_io.readers.dbit._images import ImageGrid
    from spatialdata_io.readers.dbit._layout import SpotsLayout
    from spatialdata_io.readers.dbit._schemas import Barcodes

SQUARES = "spot_squares"


def read_barcodes(path: ArtifactFile) -> Barcodes:
    """Read at most 100 axis records, each fitting one 4 KiB CSV block.

    The headerless TSV contains a position label and an eight-base DNA
    sequence per row. Stop on the first batch exceeding the combined
    axis limit, before constructing the sequence lookups.
    """
    with (
        open_csv_stream(path, compressed=False, context=BARCODE_CONTEXT) as stream,
        csv_errors(context=BARCODE_CONTEXT, path=path),
        pacsv.open_csv(
            stream,
            read_options=pacsv.ReadOptions(column_names=BARCODE_TYPES.names, use_threads=False, block_size=4096),
            parse_options=pacsv.ParseOptions(delimiter="\t", newlines_in_values=True),
            convert_options=pacsv.ConvertOptions(
                column_types=BARCODE_TYPES,
                include_columns=BARCODE_TYPES.names,
                null_values=[],
                strings_can_be_null=False,
            ),
        ) as reader,
    ):
        batches: list[pa.RecordBatch] = []
        total = 0

        for batch in reader:
            total += batch.num_rows
            if total > MAX_ROWS:
                raise ReaderFormatError(
                    context=BARCODE_CONTEXT,
                    path=path,
                    found=f"at least {total} rows",
                    expected=f"at most {MAX_ROWS} axis records",
                )
            batches.append(batch)

    return decode_barcodes(pa.Table.from_batches(batches, schema=BARCODE_TYPES), path)


def _read_h5ad(path: ArtifactFile) -> ad.AnnData:
    """Read an owned table and annotate AnnData decoding errors with the source path."""
    try:
        return ad.read_h5ad(path)
    except Exception as error:
        add_reader_context(error, context=TABLE_CONTEXT, path=path)
        raise


def read_spots(
    layout: SpotsLayout,
    *,
    spot_inset: float,
    aligned_image: ImageGrid | None,
) -> tuple[ad.AnnData, gpd.GeoDataFrame, int, list[SparseDuplicateSummary]]:
    """Return the linked table, squares, full map side and any sparse duplicate summaries.

    The H5AD belongs to this read. Preserve its observation order and any
    source coordinates while adding grid centres in cell units. Optional
    image alignment affects only the transformations on the squares.
    """
    barcodes = read_barcodes(layout.barcode_positions)
    side = len(barcodes.a)

    path = layout.table
    table = _read_h5ad(path)
    obs, var = validate_table(table, path, side)

    obs_names, var_names, keys = list(obs.columns), list(var.columns), list(table.uns)
    obs.columns = sanitize_column_names(obs_names, source="dbit: the H5AD obs", reserved=OBS_COLUMNS)
    var.columns = sanitize_column_names(var_names, source="dbit: the H5AD var")
    sanitize_uns_keys(table, source="dbit: the H5AD uns", reserved=UNS_KEYS)

    ordinals = spot_ordinals(obs.index, barcodes, path, layout.barcode_positions)
    obs["array_B"], obs["array_A"] = (pd.Series(axis, index=obs.index, dtype=ORDINAL_DTYPE) for axis in ordinals)
    obs["spot_id"] = pd.Series(obs.index, index=obs.index, dtype=pd.ArrowDtype(pa.string()))
    obs["region"] = pd.Categorical([SQUARES] * len(obs))

    palette_keys = keys, list(table.uns)
    validate_annotations(obs, "obs", obs_names, palette_keys, path)
    validate_annotations(var, "var", var_names, palette_keys, path)

    frame = f"dbit_{layout.dataset_id}_grid"
    squares, centres = make_grid(
        obs.index, ordinals, frame=frame, side=side, spot_inset=spot_inset, aligned_image=aligned_image
    )
    if "spatial" in table.obsm:
        table.obsm["spatial_source"] = table.obsm.pop("spatial")
    table.obsm["spatial_grid"] = centres
    positions: PositionsMetadata = {
        "schema_version": 1,
        "coordinates": {
            "spatial_grid": {
                "axes": ["x", "y"],
                "units": "grid",
                "frame": frame,
                "position": "spot centres (B - 0.5, A - 0.5)",
            }
        },
    }
    table.uns[POSITIONS_KEY] = positions

    prepare_anndata_dataframe(obs, context=TABLE_CONTEXT)
    prepare_anndata_dataframe(var, context=TABLE_CONTEXT)
    duplicates: list[SparseDuplicateSummary] = []
    normalize_owned_anndata(
        table,
        context=TABLE_CONTEXT,
        path=path,
        expression_layers=("counts",) if "counts" in table.layers else (),
        duplicate_sums=duplicates,
    )

    linked = parse_linked_table(
        table,
        TableLinkage((SQUARES,), "region", "spot_id"),
        context=TABLE_CONTEXT,
        path=path,
        expected_instance_ids={SQUARES: squares.index},
    )
    return linked, squares, side, duplicates
