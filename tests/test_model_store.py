from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from facerater.appearance import appearance_model_status
from facerater.appearance import fetch as fetch_module
from facerater.model_store import (
    ModelError,
    fetch_model,
    model_status,
    resolve_model_path,
    sha256_file,
)


def test_sha256_file(tmp_path: Path) -> None:
    target = tmp_path / "data.bin"
    target.write_bytes(b"facerater")
    assert sha256_file(target) == hashlib.sha256(b"facerater").hexdigest()


def test_model_status_reports_missing_file(tmp_path: Path) -> None:
    status = model_status(tmp_path / "missing.task")
    assert status["exists"] is False
    assert status["checksum_ok"] is False
    assert status["size_bytes"] is None


def test_existing_unpinned_file_reports_bad_checksum(tmp_path: Path) -> None:
    target = tmp_path / "custom.task"
    target.write_bytes(b"not the pinned model")
    status = model_status(target)
    assert status["exists"] is True
    assert status["checksum_ok"] is False
    assert status["sha256"] == hashlib.sha256(b"not the pinned model").hexdigest()
    assert status["expected_sha256"] != status["sha256"]


def test_custom_model_path_is_accepted_without_network(tmp_path: Path) -> None:
    model = tmp_path / "custom.task"
    model.write_bytes(b"not the pinned model")
    assert resolve_model_path(str(model)) == model


def test_custom_missing_model_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ModelError, match="Face model file not found"):
        resolve_model_path(str(tmp_path / "nope.task"))


def test_fetch_refuses_to_overwrite_wrong_existing_file(tmp_path: Path) -> None:
    model = tmp_path / "existing.task"
    model.write_bytes(b"corrupt")
    with pytest.raises(ModelError, match="unexpected checksum"):
        fetch_model(path=model, force=False)


def test_appearance_fetch_writes_manifests_and_verifies_checksums(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contents = {
        "medium_mnv3l_fp16.onnx": b"medium",
        "pro_dinov3_vits_fp16.onnx": b"pro",
        "config.json": b"config",
    }
    monkeypatch.setattr(
        fetch_module,
        "FILES",
        {
            name: {"sha256": hashlib.sha256(data).hexdigest()}
            for name, data in contents.items()
        },
    )

    def stub_download(url: str, path: Path, expected: str) -> bool:
        name = path.name
        path.write_bytes(contents[name])
        return True

    monkeypatch.setattr(fetch_module, "_download", stub_download)
    payload = fetch_module.fetch_appearance_models(tmp_path)
    assert len(payload["files"]) == 3
    assert len(payload["manifests"]) == 10
    assert all(Path(path).is_file() for path in payload["manifests"])

    status = appearance_model_status(tmp_path)
    assert status["ready"] is True
    assert all(item["checksum_ok"] for item in status["files"])
    assert len(status["manifests"]) == 10
