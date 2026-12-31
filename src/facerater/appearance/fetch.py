"""Download and verify the local ONNX attractiveness models."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Any

from .. import __version__
from ..model_store import ModelError, default_cache_dir

APPEARANCE_REPO = (
    "https://huggingface.co/Alex01837178373/fbp-distilled-onnx/resolve/main"
)

FILES = {
    "compact_rn18_fp16.onnx": {
        "sha256": "07b22a44ae0775b24997fb0b66211cc913f28ea3df9d6e163daaafb58e6d961d",
    },
    "medium_mnv3l_fp16.onnx": {
        "sha256": "3882e456de2105ed08bf6d5e2ce911515ef09489984d8969108bfbc53708df30",
    },
    "nano_mnv3s_fp16.onnx": {
        "sha256": "38e260496902185c5384e2eaeb967da5ad661d22937ef1bafe57982ddd140505",
    },
    "pro_dinov3_vits_fp16.onnx": {
        "sha256": "426a941d19824b732749e9d64741232cd611bbc2879578739e9913b3bc275f4f",
    },
    "small_mnv4s_fp16.onnx": {
        "sha256": "5092efa890103b2fe0236eee9b9f14f80403046b7bf76f58b1004345ce8d15e6",
    },
    "config.json": {
        "sha256": "18276e326cc767a0265e1586cb923c25dcd4759a2e0e94caa6953d1dcd2eb056",
    },
}
MODEL_GROUPS = {
    "compact_rn18": "compact_rn18_fp16.onnx",
    "medium": "medium_mnv3l_fp16.onnx",
    "nano_mnv3s": "nano_mnv3s_fp16.onnx",
    "pro": "pro_dinov3_vits_fp16.onnx",
    "small_mnv4s": "small_mnv4s_fp16.onnx",
}


def appearance_cache_dir() -> Path:
    return default_cache_dir() / "appearance"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_url(filename: str, metadata: dict[str, str]) -> str:
    return metadata.get("url", f"{APPEARANCE_REPO}/{filename}")


def _download(url: str, path: Path, expected_sha256: str) -> bool:
    if path.is_file() and _sha256(path) == expected_sha256:
        return False
    temporary = path.with_suffix(path.suffix + ".part")
    request = urllib.request.Request(
        url, headers={"User-Agent": f"facerater/{__version__}"}
    )
    try:
        with (
            urllib.request.urlopen(request, timeout=60) as response,
            temporary.open("wb") as handle,
        ):
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
        actual = _sha256(temporary)
        if actual != expected_sha256:
            raise ModelError(
                f"Checksum mismatch for {path.name}: expected "
                f"{expected_sha256}, got {actual}."
            )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return True


def _manifest_paths(directory: Path) -> list[Path]:
    return [
        directory / f"{group}_{dataset}.json"
        for group in MODEL_GROUPS
        for dataset in ("scut", "meb")
    ]


def _write_manifests(directory: Path) -> list[Path]:
    alignment = {
        "size": 224,
        "mode": "face_box",
        "face_box_multiplier": 2.05,
        "center_y_shift_fraction": -0.08,
        "version": "fbp-facebox-v1",
    }
    written: list[Path] = []
    for group, filename in MODEL_GROUPS.items():
        for dataset, scale in (("scut", [1, 5]), ("meb", [1, 10])):
            manifest = {
                "model_id": f"fbp_{group}_{dataset}",
                "model_version": "1.0-distilled",
                "model_path": filename,
                "group": group,
                "dataset": dataset,
                "raw_scale": scale,
                "output_kind": "distribution",
                "normalization": "zero_one",
                "input_name": "image_rgb_01",
                "score_output_name": f"{dataset}_score",
                "distribution_output_name": f"{dataset}_probs",
                "flip_tta": True,
                "alignment": alignment,
                "license_note": (
                    "MIT model card; distilled SCUT-FBP5500 + MEBeauty predictors."
                ),
            }
            path = directory / f"{group}_{dataset}.json"
            path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            written.append(path)
    return written


def fetch_appearance_models(
    cache_dir: str | Path | None = None,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Download the pinned weights and write the model manifests."""
    directory = (
        Path(cache_dir).expanduser() if cache_dir else appearance_cache_dir()
    ).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    files: list[dict[str, object]] = []
    for filename, metadata in FILES.items():
        path = directory / filename
        if force and path.exists():
            path.unlink()
        downloaded = _download(_file_url(filename, metadata), path, metadata["sha256"])
        files.append(
            {
                "name": filename,
                "path": str(path),
                "downloaded": downloaded,
                "checksum_ok": True,
                "sha256": metadata["sha256"],
            }
        )
    manifests = _write_manifests(directory)
    return {
        "cache_dir": str(directory),
        "files": files,
        "manifests": [str(path) for path in manifests],
    }


def appearance_model_status(
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Report whether every pinned model file and manifest is present."""
    directory = (
        Path(cache_dir).expanduser() if cache_dir else appearance_cache_dir()
    ).resolve()
    files: list[dict[str, object]] = []
    for filename, metadata in FILES.items():
        path = directory / filename
        exists = path.is_file()
        actual = _sha256(path) if exists else None
        files.append(
            {
                "name": filename,
                "path": str(path),
                "exists": exists,
                "checksum_ok": bool(exists and actual == metadata["sha256"]),
                "sha256": actual,
                "expected_sha256": metadata["sha256"],
                "url": _file_url(filename, metadata),
            }
        )
    manifests = _manifest_paths(directory)
    ready = all(bool(item["checksum_ok"]) for item in files) and all(
        path.is_file() for path in manifests
    )
    return {
        "cache_dir": str(directory),
        "ready": ready,
        "files": files,
        "manifests": [str(path) for path in manifests if path.is_file()],
    }
