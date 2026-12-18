"""Integration workflows for strict JSON metadata."""

from __future__ import annotations

from typing import TYPE_CHECKING, assert_type

import pytest

from spatialdata_io.readers._utils.errors import ReaderFormatError, SourceIdentity, reading
from spatialdata_io.readers._utils.metadata.json import read_json_object
from spatialdata_io.readers._utils.paths.artifacts import (
    ArtifactFile,
    DatasetRoot,
    require_file,
)

if TYPE_CHECKING:
    from pathlib import Path


class TestReadJsonObject:
    def test_composes_with_validated_canonical_file_and_returns_resource_independent_data(
        self,
        tmp_path: Path,
    ) -> None:

        root = DatasetRoot.open(tmp_path, path_policy="strict")
        target = tmp_path / "metadata-target.json"
        target.write_text('{"analysis":{"version":"3.0"}}', encoding="utf-8")
        alias = tmp_path / "experiment.xenium"
        alias.symlink_to(target)
        artifact = root.file(alias)
        assert_type(artifact, ArtifactFile)

        result = read_json_object(artifact)
        assert_type(result, dict[str, object])

        assert root.path == tmp_path.resolve()
        assert artifact == target.resolve()
        target.unlink()
        assert result == {"analysis": {"version": "3.0"}}

    def test_reports_canonical_artifact_and_complete_context_after_path_composition(self, tmp_path: Path) -> None:
        context = SourceIdentity(reader="visium_hd", artifact="bin scale factors", version="3")
        target = tmp_path / "scale-target.json"
        target.write_text("[]", encoding="utf-8")
        alias = tmp_path / "scalefactors_json.json"
        alias.symlink_to(target)
        artifact = require_file(alias)

        with pytest.raises(ReaderFormatError) as raised, reading(context, artifact):
            read_json_object(artifact)

        assert any("bin scale factors" in note and "3" in note for note in raised.value.__notes__)
        assert any(str(target.resolve()) in note for note in raised.value.__notes__)
