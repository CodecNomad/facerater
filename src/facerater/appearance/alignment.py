"""Similarity-transform face alignment for fixed-input attractiveness models."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class AlignmentSpec:
    size: int = 224
    left_eye_x: float = 0.30
    right_eye_x: float = 0.70
    eye_y: float = 0.38
    version: str = "iris-eye-v1"
    mode: str = "iris"  # iris | face_box
    face_box_multiplier: float = 2.05
    center_y_shift_fraction: float = -0.08


@dataclass
class AlignedFace:
    image: np.ndarray
    transform: np.ndarray
    spec: AlignmentSpec


def align_face(
    rgb: np.ndarray,
    landmarks: np.ndarray,
    *,
    spec: AlignmentSpec | None = None,
) -> AlignedFace:
    """Align a face using iris centers as the two-point similarity anchor.

    ``landmarks`` may be normalized MediaPipe landmarks or pixel coordinates.
    Normalized landmarks are expected in the shape (478, 3) with x/y in [0, 1].
    """
    spec = spec or AlignmentSpec()
    points = np.asarray(landmarks, dtype=np.float64)
    if points.shape[0] < 474:
        raise ValueError("at least 474 landmarks are required for iris alignment")
    if points.shape[1] < 2:
        raise ValueError("landmarks must have x and y coordinates")

    source = points[:, :2]
    if source[:, 0].max() <= 1.5 and source[:, 1].max() <= 1.5:
        source = source * np.array([rgb.shape[1], rgb.shape[0]], dtype=np.float64)

    if spec.mode == "face_box":
        face_points = source[:468]
        x0, y0 = face_points.min(axis=0)
        x1, y1 = face_points.max(axis=0)
        box_width = max(float(x1 - x0), 1.0)
        box_height = max(float(y1 - y0), 1.0)
        side = max(box_width, box_height) * spec.face_box_multiplier
        center_x = (float(x0) + float(x1)) / 2.0
        center_y = (
            float(y0) + float(y1)
        ) / 2.0 + spec.center_y_shift_fraction * box_height
        crop_x0 = center_x - side / 2.0
        crop_y0 = center_y - side / 2.0
        scale = spec.size / side
        transform = np.array(
            [[scale, 0.0, -crop_x0 * scale], [0.0, scale, -crop_y0 * scale]],
            dtype=np.float64,
        )
        image = cv2.warpAffine(
            np.asarray(rgb, dtype=np.uint8),
            transform,
            (spec.size, spec.size),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return AlignedFace(image=image, transform=transform, spec=spec)
    if spec.mode != "iris":
        raise ValueError(f"unsupported alignment mode: {spec.mode}")

    left = source[468]
    right = source[473]
    delta = right - left
    eye_distance = float(np.linalg.norm(delta))
    if not np.isfinite(eye_distance) or eye_distance < 2.0:
        raise ValueError("iris centers are degenerate; cannot align face")

    target_left = np.array(
        [spec.left_eye_x * spec.size, spec.eye_y * spec.size], dtype=np.float64
    )
    target_right = np.array(
        [spec.right_eye_x * spec.size, spec.eye_y * spec.size], dtype=np.float64
    )
    target_delta = target_right - target_left
    scale = float(np.linalg.norm(target_delta) / eye_distance)
    angle = -float(np.arctan2(delta[1], delta[0]))
    cosine, sine = np.cos(angle) * scale, np.sin(angle) * scale
    rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)
    translation = target_left - rotation @ left
    transform = np.column_stack((rotation, translation))

    image = cv2.warpAffine(
        np.asarray(rgb, dtype=np.uint8),
        transform,
        (spec.size, spec.size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return AlignedFace(image=image, transform=transform, spec=spec)
