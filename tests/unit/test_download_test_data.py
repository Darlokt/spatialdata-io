from __future__ import annotations

import hashlib
import importlib.util
import sys
import tarfile
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import pooch
import pytest
import requests

if TYPE_CHECKING:
    from types import ModuleType

    from pytest_mock import MockerFixture
    from scripts.test_data_downloader.manifest import TestDataset as TestDatasetType


SCRIPT_DIR = Path(__file__).parents[2] / "scripts" / "test_data_downloader"
SHA256 = "sha256:" + "0" * 64


def _load_module(module_name: str, module_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        msg = f"Could not import {module_path}"
        raise RuntimeError(msg)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


manifest = _load_module("manifest", SCRIPT_DIR / "manifest.py")
download_test_data = _load_module("downloader", SCRIPT_DIR / "downloader.py")


def _make_dataset(  # noqa: PLR0913 -- fixture options mirror the dataset fields varied by these tests.
    key: str = "example",
    *,
    group: str = "group",
    url: str | None = None,
    extracted_dir: str | None = None,
    source: str = "example",
    test_path: str = "",
    doi: str = "",
) -> TestDatasetType:
    return download_test_data.TestDataset(
        key=key,
        group=group,
        extracted_dir=key if extracted_dir is None else extracted_dir,
        source=source,
        test_path=test_path,
        url="" if doi else url or f"https://example.com/{key}.zip",
        known_hash="" if doi else SHA256,
        doi=doi,
    )


class TestFetchDataset:
    def test_uses_dataset_manifest_module(self) -> None:
        assert download_test_data.TestDataset.__module__ == "manifest"
        assert all(isinstance(dataset, manifest.TestDataset) for dataset in download_test_data.DATASETS)

    def test_fetches_archive_with_pooch_registry_and_unzip(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        dataset = _make_dataset()
        seen_create: dict[str, object] = {}
        seen_fetch: dict[str, object] = {}

        class Manager:
            def fetch(self, file_name: str, processor: object | None = None) -> None:
                seen_fetch.update(file_name=file_name, processor=processor)

        def create(**kwargs: object) -> Manager:
            seen_create.update(kwargs)
            return Manager()

        monkeypatch.setattr(download_test_data.pooch, "create", create)

        download_test_data._fetch_dataset(dataset, tmp_path, tmp_path / dataset.extracted_dir)

        archive_name = f"{dataset.key}.zip"
        assert seen_create == {
            "path": tmp_path,
            "base_url": "",
            "registry": {archive_name: dataset.known_hash},
            "urls": {archive_name: dataset.url},
            "retry_if_failed": download_test_data.DOWNLOAD_RETRIES,
        }
        assert seen_fetch["file_name"] == archive_name
        processor = seen_fetch["processor"]
        assert isinstance(processor, pooch.Unzip)
        assert processor.extract_dir == dataset.extracted_dir

    def test_loads_hashes_and_fetches_all_files_from_doi_registry(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        dataset = _make_dataset("doi", doi="10.5281/zenodo.123")
        fetched: list[str] = []
        registry_loaded = False

        class Manager:
            def __init__(self) -> None:
                self.registry: dict[str, str] = {}

            @property
            def registry_files(self) -> list[str]:
                return list(self.registry)

            def load_registry_from_doi(self) -> None:
                nonlocal registry_loaded
                registry_loaded = True
                self.registry = {
                    "first.tif": "md5:" + "0" * 32,
                    "second.tif": "md5:" + "1" * 32,
                }

            def fetch(self, file_name: str) -> None:
                assert self.registry[file_name].startswith("md5:")
                fetched.append(file_name)

        def create(**kwargs: object) -> Manager:
            assert kwargs == {
                "path": tmp_path / dataset.extracted_dir,
                "base_url": "doi:10.5281/zenodo.123/",
                "registry": {},
                "retry_if_failed": download_test_data.DOWNLOAD_RETRIES,
            }
            return Manager()

        monkeypatch.setattr(download_test_data.pooch, "create", create)

        download_test_data._fetch_dataset(dataset, tmp_path, tmp_path / dataset.extracted_dir)

        assert registry_loaded
        assert fetched == ["first.tif", "second.tif"]

    def test_rejects_empty_doi_registry(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        dataset = _make_dataset("doi", doi="10.5281/zenodo.123")

        class Manager:
            registry_files: tuple[str, ...] = ()

            def load_registry_from_doi(self) -> None:
                return None

        def create(**_kwargs: object) -> Manager:
            return Manager()

        monkeypatch.setattr(download_test_data.pooch, "create", create)

        with pytest.raises(ValueError, match="contains no files"):
            download_test_data._fetch_dataset(dataset, tmp_path, tmp_path / dataset.extracted_dir)

    def test_fetches_and_installs_independently_hashed_assets(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        first = tmp_path / "downloaded-counts.h5"
        first.write_bytes(b"counts")
        second = tmp_path / "downloaded-spatial.tar.gz"
        payload = tmp_path / "tissue_positions.csv"
        payload.write_text("positions", encoding="utf-8")
        with tarfile.open(second, "w:gz") as archive:
            archive.add(payload, arcname="spatial/tissue_positions.csv")
        assets = (
            manifest.DatasetAsset("https://example.com/counts.h5", SHA256, "filtered_feature_bc_matrix.h5"),
            manifest.DatasetAsset("https://example.com/spatial.tar.gz", SHA256, ".", extract=True),
        )
        dataset = manifest.TestDataset(
            key="assets",
            group="group",
            extracted_dir="assets",
            source="source",
            assets=assets,
        )
        extracted = tmp_path / "staged"
        extracted.mkdir()
        seen_create: dict[str, object] = {}

        class Manager:
            def fetch(self, file_name: str, *, downloader: None) -> str:
                assert downloader is None
                return str(first if file_name == "asset-0" else second)

        def create(**kwargs: object) -> Manager:
            seen_create.update(kwargs)
            return Manager()

        monkeypatch.setattr(download_test_data.pooch, "create", create)

        download_test_data._fetch_dataset(dataset, tmp_path, extracted)

        assert seen_create["registry"] == {"asset-0": SHA256, "asset-1": SHA256}
        assert seen_create["urls"] == {
            "asset-0": "https://example.com/counts.h5",
            "asset-1": "https://example.com/spatial.tar.gz",
        }
        assert (extracted / "filtered_feature_bc_matrix.h5").read_bytes() == b"counts"
        assert (extracted / "spatial" / "tissue_positions.csv").read_text(encoding="utf-8") == "positions"


class TestFilePrefix:
    """Check HTTP boundaries independently of any public dataset."""

    @pytest.mark.parametrize(
        ("status", "headers", "reason"),
        [
            (200, {"Content-Range": "bytes 0-3/10"}, "HTTP 206"),
            (206, {}, "HTTP 206"),
            (206, {"Content-Range": "bytes 1-4/10"}, "HTTP 206"),
            (206, {"Content-Range": "bytes 0-3/3"}, "HTTP 206"),
            (206, {"Content-Range": "bytes 0-3/10", "Content-Length": "10"}, "Content-Length"),
            (206, {"Content-Range": "bytes 0-3/10", "Content-Encoding": "gzip"}, "unencoded"),
        ],
    )
    def test_invalid_headers_stop_before_body(
        self, tmp_path: Path, mocker: MockerFixture, status: int, headers: dict[str, str], reason: str
    ) -> None:
        response = mocker.MagicMock(status_code=status, headers=headers)
        response.__enter__.return_value = response
        mocker.patch.object(requests, "get", return_value=response)

        with pytest.raises(ValueError, match=reason):
            download_test_data._fetch_prefix("https://example.com/data", str(tmp_path / "out"), None, size=4)
        response.iter_content.assert_not_called()
        response.__exit__.assert_called_once()

    @pytest.mark.parametrize("body", [b"data", b"dat", b"data!", b"oops"])
    def test_only_exact_verified_prefix_replaces_a_download(
        self, tmp_path: Path, mocker: MockerFixture, body: bytes
    ) -> None:
        url = "https://example.com/full.csv"
        digest = "sha256:" + hashlib.sha256(b"data").hexdigest()
        asset = manifest.DatasetAsset(url, digest, "field.csv", prefix_bytes=4)
        dataset = manifest.TestDataset(
            key="fields", group="test", extracted_dir="fields", source="test", assets=(asset,)
        )
        target = tmp_path / "fields/field.csv"
        target.parent.mkdir()
        target.write_bytes(b"old")
        response = mocker.MagicMock(status_code=206, headers={"Content-Range": "bytes 0-3/10"})
        response.__enter__.return_value = response
        response.iter_content.return_value = [body[:2], body[2:]]
        get = mocker.patch.object(requests, "get", return_value=response)
        mocker.patch.object(download_test_data, "DOWNLOAD_RETRIES", 0)

        if body == b"data":
            download_test_data.download_dataset(dataset, tmp_path, force=True)
            assert target.read_bytes() == body
        else:
            with pytest.raises(download_test_data.DatasetDownloadError):
                download_test_data.download_dataset(dataset, tmp_path, force=True)
            assert target.read_bytes() == b"old"
        get.assert_called_once_with(
            url, headers={"Range": "bytes=0-3", "Accept-Encoding": "identity"}, stream=True, timeout=60
        )
        response.__exit__.assert_called_once()


class TestDatasetManifest:
    def test_manifest_is_valid(self) -> None:
        manifest.validate_datasets()

    def test_stomics_demos_are_disabled_pending_permission(self) -> None:
        keys = {dataset.key for dataset in manifest.DATASETS}
        assert keys.isdisjoint({"stereoseq_mouse_eyeball", "stereoseq_mouse_kidney_saw7"})
        assert {"stereoseq_saw6_square", "stereoseq_saw7_1_square"} <= keys

    def test_rejects_non_boolean_artifact_permission(self, tmp_path: Path) -> None:
        path = tmp_path / "manifest.toml"
        path.write_text(
            '[[datasets]]\nkey = "a"\ngroup = "a"\nextracted_dir = "a"\n'
            'source = "example"\ndoi = "10.0000/example"\ninclude_in_artifact = "false"\n'
        )
        with pytest.raises(ValueError, match=r"include_in_artifact.*boolean"):
            manifest.load_datasets(path)

    def test_returns_dataset_by_key(self) -> None:
        dataset = manifest.get_dataset("seqfish")

        assert dataset.extracted_dir == "seqfish-2-test-dataset"
        assert dataset.known_hash.startswith("sha256:")

    def test_reports_unknown_dataset_key(self) -> None:
        with pytest.raises(KeyError, match="Unknown test dataset key 'missing'"):
            manifest.get_dataset("missing")

    def test_can_filter_datasets_by_group(self) -> None:
        datasets = manifest.datasets_by_group("macsima")

        assert {dataset.key for dataset in datasets} == {"macsima_omap10", "macsima_omap23"}
        assert all(dataset.doi for dataset in datasets)

    def test_loads_archive_dataset_from_toml(self, tmp_path: Path) -> None:
        manifest_path = tmp_path / "datasets.toml"
        manifest_path.write_text(
            f"""
[[datasets]]
key = "example"
group = "group"
extracted_dir = "example"
source = "example source"
opt_in = true
test_path = "nested"
url = "https://example.com/example.zip"
known_hash = "{SHA256}"
""",
            encoding="utf-8",
        )

        datasets = manifest.load_datasets(manifest_path)

        assert datasets == (
            manifest.TestDataset(
                key="example",
                group="group",
                extracted_dir="example",
                source="example source",
                test_path="nested",
                url="https://example.com/example.zip",
                known_hash=SHA256,
                opt_in=True,
            ),
        )

    def test_loads_doi_dataset_from_toml(self, tmp_path: Path) -> None:
        manifest_path = tmp_path / "datasets.toml"
        manifest_path.write_text(
            """
[[datasets]]
key = "example"
group = "group"
extracted_dir = "example"
source = "example source"
doi = "10.5281/zenodo.123"
""",
            encoding="utf-8",
        )

        (dataset,) = manifest.load_datasets(manifest_path)

        assert dataset.url == ""
        assert dataset.known_hash == ""
        assert dataset.doi == "10.5281/zenodo.123"

    def test_loads_multi_asset_dataset_from_toml(self, tmp_path: Path) -> None:
        manifest_path = tmp_path / "datasets.toml"
        manifest_path.write_text(
            f"""
[[datasets]]
key = "example"
group = "group"
extracted_dir = "example"
source = "example source"

[[datasets.assets]]
url = "https://example.com/counts.h5"
known_hash = "{SHA256}"
target = "filtered_feature_bc_matrix.h5"

[[datasets.assets]]
url = "https://example.com/spatial.tar.gz"
known_hash = "{SHA256}"
target = "."
extract = true
""",
            encoding="utf-8",
        )

        (dataset,) = manifest.load_datasets(manifest_path)

        assert dataset.url == ""
        assert dataset.doi == ""
        assert dataset.assets == (
            manifest.DatasetAsset("https://example.com/counts.h5", SHA256, "filtered_feature_bc_matrix.h5"),
            manifest.DatasetAsset("https://example.com/spatial.tar.gz", SHA256, ".", extract=True),
        )

    def test_rejects_duplicate_dataset_keys(self) -> None:
        first = _make_dataset("duplicate", extracted_dir="first")
        second = _make_dataset("duplicate", extracted_dir="second")

        with pytest.raises(ValueError, match="Duplicate test dataset key: 'duplicate'"):
            manifest.validate_datasets((first, second))

    def test_rejects_duplicate_extracted_dirs(self) -> None:
        first = _make_dataset("first", extracted_dir="duplicate")
        second = _make_dataset("second", extracted_dir="duplicate")

        with pytest.raises(ValueError, match="Duplicate test dataset extracted_dir: 'duplicate'"):
            manifest.validate_datasets((first, second))

    def test_rejects_empty_required_manifest_fields(self) -> None:
        dataset = _make_dataset("missing-group", group="")

        with pytest.raises(ValueError, match="Dataset 'missing-group' has empty group"):
            manifest.validate_datasets((dataset,))

    def test_rejects_test_path_outside_extracted_dir(self) -> None:
        dataset = _make_dataset("unsafe-test-path", test_path="../outside")

        with pytest.raises(ValueError, match="test_path must be a relative path"):
            manifest.validate_datasets((dataset,))

    @pytest.mark.parametrize(
        "extracted_dir",
        ["", ".", "/absolute", "../outside", "nested/directory", r"C:\outside"],
    )
    def test_rejects_unsafe_extracted_directory(self, extracted_dir: str) -> None:
        dataset = _make_dataset("unsafe-directory", extracted_dir=extracted_dir)

        with pytest.raises(ValueError, match="extracted_dir"):
            manifest.validate_datasets((dataset,))

    @pytest.mark.parametrize(("field", "value"), [("key", "Uppercase"), ("group", "has spaces")])
    def test_rejects_invalid_identifiers(self, field: str, value: str) -> None:
        values = {"key": "example", "group": "group", field: value}
        dataset = _make_dataset(**values)

        with pytest.raises(ValueError, match=field):
            manifest.validate_datasets((dataset,))

    def test_rejects_invalid_known_hash(self) -> None:
        dataset = _make_dataset("invalid-hash")
        dataset = manifest.TestDataset(
            key=dataset.key,
            group=dataset.group,
            extracted_dir=dataset.extracted_dir,
            source=dataset.source,
            url=dataset.url,
            known_hash="sha256:not-a-hash",
        )

        with pytest.raises(ValueError, match="known_hash"):
            manifest.validate_datasets((dataset,))

    @pytest.mark.parametrize(
        ("url", "known_hash", "doi"),
        [
            ("", "", ""),
            ("https://example.com/example.zip", "", ""),
            ("", SHA256, ""),
            ("https://example.com/example.zip", SHA256, "10.5281/zenodo.123"),
        ],
    )
    def test_rejects_incomplete_or_ambiguous_download_source(self, url: str, known_hash: str, doi: str) -> None:
        dataset = manifest.TestDataset(
            key="example",
            group="group",
            extracted_dir="example",
            source="example",
            url=url,
            known_hash=known_hash,
            doi=doi,
        )

        with pytest.raises(ValueError, match=r"exactly one source|requires both url and known_hash"):
            manifest.validate_datasets((dataset,))

    @pytest.mark.parametrize("target", ["", "/absolute", "../outside", r"C:\outside", r"nested\..\outside"])
    def test_rejects_unsafe_asset_target(self, target: str) -> None:
        dataset = manifest.TestDataset(
            key="example",
            group="group",
            extracted_dir="example",
            source="source",
            assets=(manifest.DatasetAsset("https://example.com/file", SHA256, target),),
        )

        with pytest.raises(ValueError, match="target"):
            manifest.validate_datasets((dataset,))

    def test_rejects_duplicate_asset_targets(self) -> None:
        asset = manifest.DatasetAsset("https://example.com/file", SHA256, "same")
        dataset = manifest.TestDataset(
            key="example",
            group="group",
            extracted_dir="example",
            source="source",
            assets=(asset, asset),
        )

        with pytest.raises(ValueError, match="duplicate asset target"):
            manifest.validate_datasets((dataset,))

    @pytest.mark.parametrize(
        ("size", "extract"), [(True, False), (0, False), (-1, False), (2.5, False), ("4", False), (4, True)]
    )
    def test_rejects_invalid_prefix(self, size: float | str, *, extract: bool) -> None:
        asset = manifest.DatasetAsset("https://example.com/file", SHA256, "file", prefix_bytes=size, extract=extract)
        dataset = manifest.TestDataset(key="test", group="test", extracted_dir="data", source="test", assets=(asset,))
        with pytest.raises(ValueError, match="prefix_bytes"):
            manifest.validate_datasets((dataset,))

    def test_rejects_non_boolean_asset_extract(self) -> None:
        dataset = manifest.TestDataset(
            key="example",
            group="group",
            extracted_dir="example",
            source="source",
            assets=(manifest.DatasetAsset("https://example.com/file", SHA256, ".", extract=1),),
        )

        with pytest.raises(ValueError, match="extract must be a boolean"):
            manifest.validate_datasets((dataset,))

    def test_rejects_manifest_without_datasets_array(self, tmp_path: Path) -> None:
        manifest_path = tmp_path / "datasets.toml"
        manifest_path.write_text("datasets = { key = 'example' }\n", encoding="utf-8")

        with pytest.raises(ValueError, match=r"\[\[datasets\]\] array"):
            manifest.load_datasets(manifest_path)

    def test_rejects_invalid_toml(self, tmp_path: Path) -> None:
        manifest_path = tmp_path / "datasets.toml"
        manifest_path.write_text("[[datasets]\n", encoding="utf-8")

        with pytest.raises(ValueError, match="Invalid dataset manifest TOML"):
            manifest.load_datasets(manifest_path)

    def test_rejects_unknown_root_manifest_field(self, tmp_path: Path) -> None:
        manifest_path = tmp_path / "datasets.toml"
        manifest_path.write_text("version = 1\ndatasets = []\n", encoding="utf-8")

        with pytest.raises(ValueError, match="unknown root field"):
            manifest.load_datasets(manifest_path)

    def test_rejects_missing_required_manifest_field(self, tmp_path: Path) -> None:
        manifest_path = tmp_path / "datasets.toml"
        manifest_path.write_text(
            f"""
[[datasets]]
key = "example"
group = "group"
extracted_dir = "example"
url = "https://example.com/example.zip"
known_hash = "{SHA256}"
""",
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="missing required field"):
            manifest.load_datasets(manifest_path)

    def test_rejects_unknown_manifest_field(self, tmp_path: Path) -> None:
        manifest_path = tmp_path / "datasets.toml"
        manifest_path.write_text(
            f"""
[[datasets]]
key = "example"
group = "group"
extracted_dir = "example"
source = "example"
url = "https://example.com/example.zip"
known_hash = "{SHA256}"
checksum = "unexpected"
""",
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="unknown field"):
            manifest.load_datasets(manifest_path)


class TestInstallAsset:
    def test_extracts_tar_below_declared_target(self, tmp_path: Path) -> None:
        payload = tmp_path / "payload.txt"
        payload.write_text("contents", encoding="utf-8")
        archive_path = tmp_path / "payload.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(payload, arcname="payload.txt")
        extracted = tmp_path / "extracted"
        extracted.mkdir()
        asset = manifest.DatasetAsset("https://example.com/payload.tar.gz", SHA256, "nested", extract=True)

        download_test_data._install_asset(archive_path, asset, extracted)

        assert not (extracted / "payload.txt").exists()
        assert (extracted / "nested" / "payload.txt").read_text(encoding="utf-8") == "contents"

    def test_rejects_tar_member_outside_staging_directory(self, tmp_path: Path) -> None:
        source = tmp_path / "payload.txt"
        source.write_text("unsafe", encoding="utf-8")
        archive_path = tmp_path / "unsafe.tar.gz"
        with tarfile.open(archive_path, "w:gz") as archive:
            archive.add(source, arcname="../outside.txt")
        extracted = tmp_path / "extracted"
        extracted.mkdir()
        asset = manifest.DatasetAsset("https://example.com/unsafe.tar.gz", SHA256, ".", extract=True)

        with pytest.raises(tarfile.OutsideDestinationError):
            download_test_data._install_asset(archive_path, asset, extracted)

        assert not (tmp_path / "outside.txt").exists()


class TestDownloadDataset:
    def test_skips_existing_dataset_without_force(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        dataset = _make_dataset("existing")
        target = tmp_path / dataset.extracted_dir
        target.mkdir()
        (target / "payload.txt").touch()

        def unexpected_fetch(_dataset: TestDatasetType, _temporary_path: Path, _extracted_path: Path) -> None:
            pytest.fail("download should have been skipped")

        monkeypatch.setattr(download_test_data, "_fetch_dataset", unexpected_fetch)

        download_test_data.download_dataset(dataset, tmp_path, force=False)

        assert "Skipping existing" in capsys.readouterr().out

    @pytest.mark.parametrize("existing", [False, True])
    def test_requires_nested_reader_directory(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, existing: bool
    ) -> None:
        dataset = _make_dataset("nested", test_path="reader-input")
        target = tmp_path / dataset.extracted_dir

        def fetch(_dataset: TestDatasetType, _temporary_path: Path, extracted_path: Path) -> None:
            (extracted_path / "README").touch()

        monkeypatch.setattr(download_test_data, "_fetch_dataset", fetch)
        if existing:
            target.mkdir()
            (target / "README").touch()
        with pytest.raises(download_test_data.DatasetDownloadError, match="reader-input"):
            download_test_data.download_dataset(dataset, tmp_path, force=False)
        assert target.exists() == existing

    def test_replaces_existing_dataset_with_force(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        dataset = _make_dataset("force")
        target = tmp_path / dataset.extracted_dir
        target.mkdir()
        (target / "old.txt").write_text("old", encoding="utf-8")

        def fetch(_dataset: TestDatasetType, _temporary_path: Path, extracted_path: Path) -> None:
            (extracted_path / "payload.txt").write_text("ok", encoding="utf-8")

        monkeypatch.setattr(download_test_data, "_fetch_dataset", fetch)

        download_test_data.download_dataset(dataset, tmp_path, force=True)

        assert not (target / "old.txt").exists()
        assert (target / "payload.txt").read_text(encoding="utf-8") == "ok"

    def test_wraps_pooch_download_errors(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        dataset = _make_dataset("error")

        def fetch(_dataset: TestDatasetType, _temporary_path: Path, _extracted_path: Path) -> None:
            msg = "403 Client Error"
            raise requests.HTTPError(msg)

        monkeypatch.setattr(download_test_data, "_fetch_dataset", fetch)

        with pytest.raises(download_test_data.DatasetDownloadError, match="error: 403 Client Error"):
            download_test_data.download_dataset(dataset, tmp_path, force=False)

    def test_failed_forced_download_preserves_existing_dataset(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        dataset = _make_dataset("existing")
        target = tmp_path / dataset.extracted_dir
        target.mkdir()
        existing = target / "existing.txt"
        existing.write_text("keep", encoding="utf-8")

        def fetch(_dataset: TestDatasetType, _temporary_path: Path, _extracted_path: Path) -> None:
            msg = "download failed"
            raise requests.HTTPError(msg)

        monkeypatch.setattr(download_test_data, "_fetch_dataset", fetch)

        with pytest.raises(download_test_data.DatasetDownloadError, match="download failed"):
            download_test_data.download_dataset(dataset, tmp_path, force=True)

        assert existing.read_text(encoding="utf-8") == "keep"

    def test_force_replaces_non_directory_destination(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        dataset = _make_dataset("file-target")
        target = tmp_path / dataset.extracted_dir
        target.write_text("old", encoding="utf-8")

        def fetch(_dataset: TestDatasetType, _temporary_path: Path, extracted_path: Path) -> None:
            (extracted_path / "payload.txt").write_text("new", encoding="utf-8")

        monkeypatch.setattr(download_test_data, "_fetch_dataset", fetch)

        download_test_data.download_dataset(dataset, tmp_path, force=True)

        assert target.is_dir()
        assert (target / "payload.txt").read_text(encoding="utf-8") == "new"

    def test_reports_download_without_expected_contents(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        dataset = _make_dataset("empty")

        def fetch(_dataset: TestDatasetType, _temporary_path: Path, _extracted_path: Path) -> None:
            return None

        monkeypatch.setattr(download_test_data, "_fetch_dataset", fetch)

        with pytest.raises(download_test_data.DatasetDownloadError, match="expected directory"):
            download_test_data.download_dataset(dataset, tmp_path, force=False)

        assert not (tmp_path / dataset.extracted_dir).exists()


class TestMain:
    def test_opt_in_data_requires_an_explicit_selector(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        default = _make_dataset("default")
        large = replace(_make_dataset("large", group="large-scans"), opt_in=True)
        attempted: list[str] = []

        def download_dataset(dataset: TestDatasetType, output: Path, *, force: bool) -> None:
            assert output == tmp_path
            assert not force
            attempted.append(dataset.key)

        monkeypatch.setattr(download_test_data, "DATASETS", (default, large))
        monkeypatch.setattr(download_test_data, "download_dataset", download_dataset)

        download_test_data.main(["--output", str(tmp_path)])
        download_test_data.main(["--output", str(tmp_path), "--dataset", "large"])
        download_test_data.main(["--output", str(tmp_path), "--group", "large-scans"])
        download_test_data.main(["--list"])

        assert attempted == ["default", "large", "large"]
        assert "large\tlarge-scans\tlarge\texample (opt-in)" in capsys.readouterr().out

    def test_artifacts_require_explicit_permission(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mocker: MockerFixture
    ) -> None:
        shared = replace(_make_dataset("shared"), include_in_artifact=True)
        direct = _make_dataset("direct")
        monkeypatch.setattr(download_test_data, "DATASETS", (shared, direct))
        download = mocker.patch.object(download_test_data, "download_dataset")
        args = ["--output", str(tmp_path), "--for-artifact"]
        download_test_data.main(args)
        download.assert_called_once_with(shared, tmp_path, force=False)
        download.reset_mock()
        with pytest.raises(SystemExit, match=r"Cannot include.*direct"):
            download_test_data.main([*args, "--dataset", "shared", "--dataset", "direct"])
        (tmp_path / "direct").mkdir()
        with pytest.raises(SystemExit, match="empty output directory"):
            download_test_data.main(args)
        download.assert_not_called()

    def test_downloads_multiple_selected_datasets(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        first = _make_dataset("first")
        second = _make_dataset("second")
        third = _make_dataset("third")
        attempted: list[str] = []

        def download_dataset(dataset: TestDatasetType, output: Path, *, force: bool) -> None:
            attempted.append(dataset.key)
            assert output == tmp_path
            assert not force

        monkeypatch.setattr(download_test_data, "DATASETS", (first, second, third))
        monkeypatch.setattr(download_test_data, "download_dataset", download_dataset)

        download_test_data.main(["--output", str(tmp_path), "--dataset", "first", "--dataset", "third"])

        assert attempted == ["first", "third"]

    def test_lists_available_datasets(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        dataset = _make_dataset("listed", group="group", extracted_dir="listed-dir", source="listed source")
        monkeypatch.setattr(download_test_data, "DATASETS", (dataset,))

        download_test_data.main(["--list"])

        assert capsys.readouterr().out == "listed\tgroup\tlisted-dir\tlisted source\n"

    def test_continues_after_failure_then_exits_nonzero(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        first = _make_dataset("first")
        second = _make_dataset("second")
        attempted: list[str] = []

        def download_dataset(dataset: TestDatasetType, output: Path, *, force: bool) -> None:
            attempted.append(dataset.key)
            assert output == tmp_path
            assert not force
            if dataset == first:
                raise download_test_data.DatasetDownloadError(dataset, "HTTP 403 Forbidden")

        monkeypatch.setattr(download_test_data, "DATASETS", (first, second))
        monkeypatch.setattr(download_test_data, "download_dataset", download_dataset)

        with pytest.raises(SystemExit) as exc_info:
            download_test_data.main(["--output", str(tmp_path)])

        assert exc_info.value.code == 1
        assert attempted == ["first", "second"]
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "Failed to download 1 dataset(s)" in captured.err
        assert "first" in captured.err
