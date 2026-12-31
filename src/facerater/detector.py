"""Thin wrapper around MediaPipe Face Landmarker."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class DetectorError(RuntimeError):
    """Raised when MediaPipe cannot be loaded or fails during inference."""


@dataclass
class FaceDetection:
    """One detected face in image space, ordered by bounding-box area."""

    landmarks: np.ndarray  # (478, 3), normalized x/y and relative z
    transform: np.ndarray  # (4, 4), canonical face -> camera
    blendshapes: dict[str, float]

    @property
    def area_normalized(self) -> float:
        x = self.landmarks[:, 0]
        y = self.landmarks[:, 1]
        return float(max(0.0, x.max() - x.min()) * max(0.0, y.max() - y.min()))


@contextlib.contextmanager
def _native_stderr(enabled: bool = True) -> Iterator[None]:
    """Silence LiteRT/MediaPipe C++ INFO chatter on fd 2.

    Python-level redirect_stderr does not catch these native writes. The real
    stderr is restored in a finally block, so failures still surface through
    exceptions and normal Python error handling.
    """
    if not enabled or os.name != "posix":
        yield
        return
    saved_fd = None
    null_fd = None
    try:
        saved_fd = os.dup(2)
        null_fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null_fd, 2)
        yield
    finally:
        if saved_fd is not None:
            try:
                os.dup2(saved_fd, 2)
            finally:
                os.close(saved_fd)
        if null_fd is not None:
            os.close(null_fd)


class FaceDetector:
    """Detect up to three faces and return landmarks, blendshapes and pose."""

    def __init__(self, model_path: Path, *, verbose: bool = False) -> None:
        self.model_path = Path(model_path)
        self.verbose = verbose
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core.base_options import BaseOptions
        except Exception as exc:  # pragma: no cover - depends on host libraries
            raise DetectorError(
                "MediaPipe could not be imported. On Linux, install the "
                "native runtime libraries listed in the README "
                "(libegl1, libgl1, libgles2, libxcb1)."
            ) from exc

        self._mp = mp
        self._vision = vision
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=3,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        try:
            with _native_stderr(not verbose):
                self._landmarker = vision.FaceLandmarker.create_from_options(options)
        except Exception as exc:  # pragma: no cover - depends on host libraries
            raise DetectorError(f"Could not initialize MediaPipe: {exc}") from exc

    def detect(self, rgb: np.ndarray) -> list[FaceDetection]:
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("rgb must have shape (height, width, 3)")
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        try:
            with _native_stderr(not self.verbose):
                result = self._landmarker.detect(mp_image)
        except Exception as exc:  # pragma: no cover - runtime inference errors
            raise DetectorError(f"Face detection failed: {exc}") from exc

        detections: list[FaceDetection] = []
        for index, landmarks in enumerate(result.face_landmarks):
            points = np.array(
                [(lm.x, lm.y, lm.z) for lm in landmarks], dtype=np.float64
            )
            if points.shape != (478, 3):
                continue
            shapes: dict[str, float] = {}
            if index < len(result.face_blendshapes):
                shapes = {
                    category.category_name: float(category.score)
                    for category in result.face_blendshapes[index]
                    if category.category_name is not None
                }
            if index < len(result.facial_transformation_matrixes):
                transform = np.asarray(
                    result.facial_transformation_matrixes[index], dtype=np.float64
                )
            else:
                transform = np.eye(4, dtype=np.float64)
            detections.append(
                FaceDetection(
                    landmarks=points,
                    transform=transform,
                    blendshapes=shapes,
                )
            )
        # Consistent selection: largest face first. Multiple faces are rejected
        # later by capture checks, so this only makes reports deterministic.
        detections.sort(key=lambda detection: detection.area_normalized, reverse=True)
        return detections

    def close(self) -> None:
        landmarker = getattr(self, "_landmarker", None)
        if landmarker is not None:
            with _native_stderr(not self.verbose):
                landmarker.close()
            self._landmarker = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


def pose_degrees(transform: np.ndarray) -> dict[str, float]:
    """Return yaw, pitch and roll in degrees from MediaPipe's pose matrix.

    The camera axes are x-right, y-down. Positive yaw turns the face toward
    image right; positive roll rotates clockwise on screen. Only magnitudes are
    used for capture gating, so the sign convention is not user-facing.
    """
    rotation = np.asarray(transform, dtype=np.float64)[:3, :3]
    yaw = np.degrees(np.arctan2(rotation[0, 2], rotation[2, 2]))
    pitch = np.degrees(np.arctan2(-rotation[1, 2], rotation[2, 2]))
    roll = np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))
    return {
        "yaw": float(round(yaw, 2)),
        "pitch": float(round(pitch, 2)),
        "roll": float(round(roll, 2)),
    }
