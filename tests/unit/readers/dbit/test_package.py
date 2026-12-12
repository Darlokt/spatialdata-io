"""DBiT package exports and explicit public signature."""

from __future__ import annotations

import importlib
import inspect

from spatialdata_io.readers.dbit import dbit


class TestPackage:
    """Preserve public imports while exposing only the supported reader contract."""

    def test_public_entry_point_and_root_identity(self) -> None:
        package = importlib.import_module("spatialdata_io.readers.dbit")
        implementation = importlib.import_module("spatialdata_io.readers.dbit._reader")
        root = importlib.import_module("spatialdata_io")

        assert "dbit" in root.__all__
        assert package.__all__ == ["dbit"]
        assert package.dbit is implementation.dbit is root.dbit

    def test_required_path_and_explicit_keyword_only_options(self) -> None:
        parameters = inspect.signature(dbit).parameters
        assert list(parameters) == [
            "path",
            "elements",
            "dataset_id",
            "table_file",
            "barcode_positions_file",
            "tissue_image_file",
            "image_alignment",
            "spot_inset",
            "data_axes",
            "tiff_series",
            "tiff_level",
            "scale_factors",
            "chunks",
            "path_policy",
        ]
        assert parameters["path"].default is inspect.Parameter.empty
        assert all(p.kind == inspect.Parameter.KEYWORD_ONLY for p in list(parameters.values())[1:])
        assert parameters["image_alignment"].default == "unregistered"
        assert parameters["spot_inset"].default == 0.125
