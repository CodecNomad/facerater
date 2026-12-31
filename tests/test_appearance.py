from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from helpers import synthetic_landmarks

from facerater.appearance import (
    AlignmentSpec,
    OnnxModelConfig,
    align_face,
)


def test_iris_alignment_maps_eyes_to_template_positions() -> None:
    rgb = np.zeros((1000, 1000, 3), dtype=np.uint8)
    landmarks = synthetic_landmarks()
    spec = AlignmentSpec(size=224)
    aligned = align_face(rgb, landmarks, spec=spec)
    assert aligned.image.shape == (224, 224, 3)

    def transform(point: tuple[float, float]) -> np.ndarray:
        return aligned.transform @ np.array([point[0], point[1], 1.0])

    left = transform((437.0, 330.0))
    right = transform((563.0, 330.0))
    assert left[0] == pytest.approx(spec.left_eye_x * 224, abs=1e-6)
    assert left[1] == pytest.approx(spec.eye_y * 224, abs=1e-6)
    assert right[0] == pytest.approx(spec.right_eye_x * 224, abs=1e-6)
    assert right[1] == pytest.approx(spec.eye_y * 224, abs=1e-6)


def test_alignment_rejects_degenerate_eye_centers() -> None:
    rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    landmarks = np.zeros((478, 3), dtype=np.float64)
    with pytest.raises(ValueError, match="degenerate"):
        align_face(rgb, landmarks)


def test_onnx_manifest_parsing(tmp_path: Path) -> None:
    manifest = {
        "model_id": "sample",
        "model_version": "0.1",
        "model_path": "weights/model.onnx",
        "raw_scale": [1, 5],
        "output_kind": "distribution",
        "normalization": "imagenet",
        "score_output_name": "score",
        "distribution_output_name": "probs",
        "flip_tta": True,
        "group": "pro",
        "dataset": "scut",
        "alignment": {"size": 256, "mode": "face_box"},
        "license_note": "MIT",
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    config = OnnxModelConfig.from_manifest(path)
    assert config.model_id == "sample"
    assert config.raw_scale == (1.0, 5.0)
    assert config.output_kind == "distribution"
    assert config.normalization == "imagenet"
    assert config.score_output_name == "score"
    assert config.distribution_output_name == "probs"
    assert config.flip_tta is True
    assert config.group == "pro"
    assert config.dataset == "scut"
    assert config.alignment.size == 256
    assert config.alignment.mode == "face_box"
    assert Path(config.model_path) == (tmp_path / "weights" / "model.onnx").resolve()
