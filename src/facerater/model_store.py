"""Download and verify the pinned MediaPipe face landmarker model."""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

from . import __version__

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_FILENAME = "face_landmarker.task"
MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
MODEL_SIZE_BYTES = 3_758_596


class ModelError(RuntimeError):
    """Raised when a local model is missing, invalid, or cannot be fetched."""


def default_cache_dir() -> Path:
    """Return a per-user cache directory without adding a dependency."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        if base:
            return Path(base) / "facerater"
        return Path.home() / "AppData" / "Local" / "facerater"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "facerater"
    base = os.environ.get("XDG_CACHE_HOME")
    cache = Path(base).expanduser() if base else Path.home() / ".cache"
    return cache / "facerater"


def default_model_path() -> Path:
    return default_cache_dir() / MODEL_FILENAME


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _status(target: Path, *, url: str, expected_sha: str) -> dict[str, object]:
    exists = target.is_file()
    actual_sha = sha256_file(target) if exists else None
    return {
        "path": str(target),
        "exists": exists,
        "size_bytes": target.stat().st_size if exists else None,
        "sha256": actual_sha,
        "expected_sha256": expected_sha,
        "checksum_ok": bool(exists and actual_sha == expected_sha),
        "url": url,
    }


def model_status(path: Path | None = None) -> dict[str, object]:
    target = Path(path).expanduser() if path else default_model_path()
    return _status(target, url=MODEL_URL, expected_sha=MODEL_SHA256)


def fetch_model(path: Path | None = None, *, force: bool = False) -> dict[str, object]:
    """Download the face landmarker atomically, verifying its SHA-256."""
    target = Path(path).expanduser() if path else default_model_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and not force:
        if sha256_file(target) == MODEL_SHA256:
            return {
                "path": str(target),
                "downloaded": False,
                "checksum_ok": True,
                "sha256": MODEL_SHA256,
            }
        raise ModelError(
            f"Existing face landmarker model at {target} has an unexpected checksum. "
            "Re-run with --force to replace it."
        )

    fd, temp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".download", dir=target.parent
    )
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        request = urllib.request.Request(
            MODEL_URL,
            headers={"User-Agent": f"facerater/{__version__}"},
        )
        with (
            urllib.request.urlopen(request, timeout=60) as response,
            temp_path.open("wb") as output,
        ):
            shutil.copyfileobj(response, output, length=1024 * 256)

        size = temp_path.stat().st_size
        actual_sha = sha256_file(temp_path)
        if actual_sha != MODEL_SHA256:
            raise ModelError(
                "Downloaded face landmarker model failed checksum verification: "
                f"got {actual_sha}, expected {MODEL_SHA256}."
            )
        if size != MODEL_SIZE_BYTES:
            raise ModelError(
                f"Downloaded face landmarker model has unexpected size {size} bytes "
                f"(expected {MODEL_SIZE_BYTES})."
            )
        os.replace(temp_path, target)
    finally:
        temp_path.unlink(missing_ok=True)

    return {
        "path": str(target),
        "downloaded": True,
        "checksum_ok": True,
        "sha256": MODEL_SHA256,
    }


def resolve_model_path(model: str | None) -> Path:
    """Resolve and validate the face landmarker path without network access."""
    if model:
        path = Path(model).expanduser()
        if not path.is_file():
            raise ModelError(f"Face model file not found: {path}")
        return path
    default = default_model_path()
    if not default.is_file():
        raise ModelError(
            f"Face model not found at {default}. Run `facerater model fetch` first."
        )
    actual = sha256_file(default)
    if actual != MODEL_SHA256:
        raise ModelError(
            f"Face model at {default} failed checksum verification. "
            "Run `facerater model fetch --force` to replace it."
        )
    return default
