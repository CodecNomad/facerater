from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image

from facerater.detector import FaceDetection, pose_degrees
from facerater.quality import (
    _check_expression,
    analyze_photo,
    expression_signals,
    load_rgb,
)


def _rotation_y(degrees: float) -> np.ndarray:
    a = math.radians(degrees)
    return np.array(
        [[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]
    )


def _rotation_x(degrees: float) -> np.ndarray:
    a = math.radians(degrees)
    return np.array(
        [[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]
    )


def _rotation_z(degrees: float) -> np.ndarray:
    a = math.radians(degrees)
    return np.array(
        [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]
    )


def _transform(rotation: np.ndarray) -> np.ndarray:
    transform = np.eye(4)
    transform[:3, :3] = rotation
    return transform


def test_pose_degrees_recovers_yaw_pitch_roll() -> None:
    assert pose_degrees(np.eye(4)) == {"yaw": 0.0, "pitch": 0.0, "roll": 0.0}
    yaw = pose_degrees(_transform(_rotation_y(12.0)))
    assert yaw["yaw"] == pytest.approx(12.0, abs=1e-4)
    assert yaw["pitch"] == pytest.approx(0.0, abs=1e-4)
    pitch = pose_degrees(_transform(_rotation_x(15.0)))
    assert pitch["pitch"] == pytest.approx(15.0, abs=1e-4)
    roll = pose_degrees(_transform(_rotation_z(-8.0)))
    assert roll["roll"] == pytest.approx(-8.0, abs=1e-4)


def test_expression_signals_combine_left_and_right() -> None:
    signals = expression_signals(
        {
            "mouthSmileLeft": 0.8,
            "mouthSmileRight": 0.6,
            "eyeBlinkLeft": 0.7,
            "eyeBlinkRight": 0.1,
            "browDownLeft": 0.2,
            "browDownRight": 0.4,
            "mouthPressLeft": 0.3,
            "mouthPressRight": 0.5,
            "jawOpen": 0.25,
        }
    )
    assert signals["smile"] == pytest.approx(0.7)
    assert signals["blink"] == pytest.approx(0.7)
    assert signals["brow_down"] == pytest.approx(0.3)
    assert signals["press"] == pytest.approx(0.4)
    assert signals["jaw_open"] == pytest.approx(0.25)
    assert signals["frown"] == 0.0


def test_expression_check_categories() -> None:
    label, details, issues = _check_expression({})
    assert label == "unknown"
    assert issues[0].severity == "warn"
    assert details["label"] == "unknown"

    label, _, issues = _check_expression(
        {
            "mouthSmileLeft": 0.95,
            "mouthSmileRight": 0.9,
            "browDownLeft": 0.7,
            "browDownRight": 0.6,
        }
    )
    assert label == "non_neutral"
    assert any(
        issue.code == "expression" and issue.severity == "fail" for issue in issues
    )
    assert any("smiling" in issue.message for issue in issues)

    label, _, issues = _check_expression(
        {"mouthSmileLeft": 0.5, "mouthSmileRight": 0.55}
    )
    assert label == "mildly_non_neutral"
    assert len(issues) == 1
    assert issues[0].code == "expression_mild"
    assert issues[0].severity == "warn"

    label, _, issues = _check_expression(
        {"mouthSmileLeft": 0.05, "mouthSmileRight": 0.05, "jawOpen": 0.02}
    )
    assert label == "neutral"
    assert issues == []


def test_analyze_photo_marks_expression_and_face_issues(tmp_path) -> None:
    image_path = tmp_path / "photo.png"
    Image.new("RGB", (200, 200), (120, 120, 120)).save(image_path)
    landmarks = np.full((478, 3), 0.5, dtype=np.float64)
    landmarks[468, :2] = (0.3, 0.5)
    landmarks[473, :2] = (0.7, 0.5)
    face = FaceDetection(
        landmarks=landmarks,
        transform=np.eye(4),
        blendshapes={"mouthSmileLeft": 0.95, "mouthSmileRight": 0.95},
    )

    class _FakeDetector:
        def detect(self, _rgb):
            return [face]

    analysis = analyze_photo(_FakeDetector(), image_path)
    assert analysis.face is face
    assert analysis.usable is False
    assert any(issue.code == "expression" for issue in analysis.issues)


def test_analyze_photo_without_face(tmp_path) -> None:
    image_path = tmp_path / "photo.png"
    Image.new("RGB", (200, 200), (120, 120, 120)).save(image_path)

    class _NoFaceDetector:
        def detect(self, _rgb):
            return []

    analysis = analyze_photo(_NoFaceDetector(), image_path)
    assert analysis.face is None
    assert analysis.details["face_count"] == 0
    assert any(issue.code == "no_face" for issue in analysis.issues)


def test_load_rgb_reads_exif_focal_length(tmp_path) -> None:
    path = tmp_path / "exif.jpg"
    exif = Image.Exif()
    exif[41989] = 50  # FocalLengthIn35mmFilm
    Image.new("RGB", (320, 240), (120, 130, 140)).save(path, exif=exif)
    loaded = load_rgb(path)
    assert loaded.exif.get("focal_35mm") == pytest.approx(50.0)
