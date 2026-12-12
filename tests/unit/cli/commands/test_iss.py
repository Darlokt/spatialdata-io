"""ISS command syntax, typed defaults and writer-only options."""

from __future__ import annotations

from inspect import Parameter, signature
from pathlib import Path
from typing import TYPE_CHECKING, get_args

from spatialdata_io._cli.commands.iss import iss_command
from spatialdata_io.experimental import iss
from spatialdata_io.experimental.iss._layout import Element

if TYPE_CHECKING:
    from click.testing import CliRunner
    from pytest_mock import MockerFixture


def test_defaults_and_choices(tmp_path: Path, runner: CliRunner, mocker: MockerFixture) -> None:
    reader = mocker.patch("spatialdata_io.experimental.iss.iss")
    output = tmp_path / "out.zarr"
    result = runner.invoke(iss_command, ["-i", str(tmp_path), "-o", str(output)])
    assert result.exit_code == 0, result.output
    assert reader.call_args.kwargs == {
        key: value.default for key, value in signature(iss).parameters.items() if value.kind == Parameter.KEYWORD_ONLY
    }
    reader.return_value.write.assert_called_once_with(output, raster_compressor=None)
    option = next(param for param in iss_command.params if param.name == "elements")
    assert set(getattr(option.type, "choices", ())) == set(get_args(Element))
    assert option.multiple
    assert option.default == ()
    help_text = runner.invoke(iss_command, ["--help"]).output
    for name in ("raw.ome.tif", "label.ome.tif", "iss.h5ad", "--no-make-var-names-unique"):
        assert name in help_text


def test_lexical_paths_and_typed_arguments(tmp_path: Path, runner: CliRunner, mocker: MockerFixture) -> None:
    reader = mocker.patch("spatialdata_io.experimental.iss.iss")
    output = tmp_path / "out.zarr"
    result = runner.invoke(
        iss_command,
        [
            "-i",
            str(tmp_path),
            "-o",
            str(output),
            "--elements",
            "cell_labels",
            "--elements",
            "cell_labels",
            "--elements",
            "table",
            "--fullres-image-file",
            "image.tif",
            "--cell-labels-file",
            "mask.tif",
            "--table-file",
            "cells.h5ad",
            "--make-var-names-unique",
            "--no-make-var-names-unique",
            "--label-id-column",
            "Mask ID",
            "--data-axes",
            "CYX",
            "--scale-factors",
            "2",
            "--chunks",
            "1",
            "--chunks",
            "256",
            "--chunks",
            "128",
            "--raster-compressor",
            "zstd",
            "4",
            "--path-policy",
            "relaxed",
        ],
    )
    assert result.exit_code == 0, result.output
    reader.assert_called_once_with(
        tmp_path,
        elements=("cell_labels", "cell_labels", "table"),
        fullres_image_file=Path("image.tif"),
        cell_labels_file=Path("mask.tif"),
        table_file=Path("cells.h5ad"),
        make_var_names_unique=False,
        label_id_column="Mask ID",
        data_axes="CYX",
        scale_factors=(2,),
        chunks=(1, 256, 128),
        path_policy="relaxed",
    )
    reader.return_value.write.assert_called_once_with(output, raster_compressor={"zstd": 4})
