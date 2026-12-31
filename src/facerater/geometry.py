"""Camera, perspective, and pose diagnostics for photo context."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .detector import pose_degrees

IRIS_DIAMETER_MM = 11.7
IPD_MM = 63.0
IRIS_DIAMETER_RANGE_MM = (11.2, 12.2)
ASSUMED_FOCAL_35MM = 26.0
ASSUMED_FOCAL_RANGE_35MM = (24.0, 30.0)
MIN_FOCAL_35MM = 10.0
MAX_FOCAL_35MM = 200.0
FULL_FRAME_DIAGONAL_MM = 43.2666
MIN_IRIS_PX = 3.0

CLOSE_PERSPECTIVE = 0.30
MODERATE_PERSPECTIVE = 0.14

_IRIS_RINGS = ((469, 470, 471, 472), (474, 475, 476, 477))


@dataclass(frozen=True)
class CameraGeometry:
    focal_px: float
    focal_35mm: float
    focal_source: str
    focal_range_35mm: tuple[float, float]
    ipd_px: float
    iris_px: float
    iris_source: str
    distance_m: float
    distance_range_m: tuple[float, float]
    perspective_index: float
    perspective_label: str
    pose: dict[str, float]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        f_low, f_high = self.focal_range_35mm
        d_low, d_high = self.distance_range_m
        return {
            "focal_35mm": round(self.focal_35mm, 2),
            "focal_35mm_range": [round(f_low, 2), round(f_high, 2)],
            "focal_px": round(self.focal_px, 2),
            "focal_source": self.focal_source,
            "interpupillary_px": round(self.ipd_px, 2),
            "iris_px": round(self.iris_px, 2),
            "iris_source": self.iris_source,
            "camera_distance_m": round(self.distance_m, 3),
            "camera_distance_range_m": [round(d_low, 3), round(d_high, 3)],
            "perspective_index": round(self.perspective_index, 4),
            "perspective_label": self.perspective_label,
            "pose": self.pose,
            "warnings": list(self.warnings),
        }


def _iris_diameter_px(points_px: np.ndarray) -> float | None:
    diameters: list[float] = []
    for ring in _IRIS_RINGS:
        points = points_px[list(ring)]
        if not np.all(np.isfinite(points)):
            continue
        diffs = points[:, None, :] - points[None, :, :]
        diameter = float(np.max(np.hypot(diffs[:, :, 0], diffs[:, :, 1])))
        if diameter >= MIN_IRIS_PX:
            diameters.append(diameter)
    if not diameters:
        return None
    return float(np.mean(diameters))


def _perspective_label(index: float) -> str:
    if index >= CLOSE_PERSPECTIVE:
        return "close"
    if index >= MODERATE_PERSPECTIVE:
        return "moderate"
    return "far"


def estimate_geometry(
    landmarks: np.ndarray,
    image_width: int,
    image_height: int,
    transform: np.ndarray,
    *,
    exif: dict[str, Any] | None = None,
) -> CameraGeometry:
    """Estimate camera distance, perspective, and pose from one face."""
    points = np.asarray(landmarks, dtype=np.float64)
    if points.shape != (478, 3):
        raise ValueError(f"Expected 478 landmarks, got {points.shape}")
    points_px = np.column_stack(
        (points[:, 0] * image_width, points[:, 1] * image_height)
    )
    exif = exif or {}
    warnings: list[str] = []

    ipd_px = max(float(np.hypot(*(points_px[468] - points_px[473]))), 1e-6)
    exif_focal = exif.get("focal_35mm")
    exif_value: float | None = None
    if exif_focal is not None:
        try:
            candidate = float(exif_focal)
        except (TypeError, ValueError):
            candidate = float("nan")
        if np.isfinite(candidate) and MIN_FOCAL_35MM <= candidate <= MAX_FOCAL_35MM:
            exif_value = candidate
        else:
            warnings.append(
                "EXIF focal length is outside the supported 10-200 mm range; "
                "ignoring it."
            )
    if exif_value is not None:
        focal_35mm = exif_value
        focal_source = "exif"
        focal_range = (focal_35mm * 0.95, focal_35mm * 1.05)
    else:
        focal_35mm = ASSUMED_FOCAL_35MM
        focal_source = "assumed"
        focal_range = ASSUMED_FOCAL_RANGE_35MM
        warnings.append(
            "No usable EXIF focal length; assuming a 26mm-equivalent phone lens."
        )

    diagonal_px = float(np.hypot(image_width, image_height))
    focal_px = focal_35mm * diagonal_px / FULL_FRAME_DIAGONAL_MM

    iris_px = _iris_diameter_px(points_px)
    if iris_px is None:
        iris_px = max(ipd_px * IRIS_DIAMETER_MM / IPD_MM, 1e-6)
        iris_source = "ipd_prior"
        warnings.append(
            "Iris diameter was unavailable; distance uses the population "
            "IPD-to-iris ratio instead."
        )
    else:
        iris_source = "landmarks"

    distance_m = focal_px * (IRIS_DIAMETER_MM / 1000.0) / iris_px
    scale_low = focal_range[0] / focal_35mm
    scale_high = focal_range[1] / focal_35mm
    iris_low = IRIS_DIAMETER_RANGE_MM[0] / IRIS_DIAMETER_MM
    iris_high = IRIS_DIAMETER_RANGE_MM[1] / IRIS_DIAMETER_MM
    distance_range = (
        distance_m * scale_low * iris_low * 0.95,
        distance_m * scale_high * iris_high * 1.05,
    )

    face_width_px = abs(float(points_px[454, 0] - points_px[234, 0]))
    if face_width_px <= 0:
        face_width_px = max(ipd_px * 2.0, 1e-6)
    perspective_index = face_width_px / max(focal_px, 1e-6)
    perspective_label = _perspective_label(perspective_index)
    if perspective_label == "close":
        warnings.append(
            "Photo appears to be a close-up; use a photo from about 1.5-2 m "
            "for a more reliable result."
        )

    pose = pose_degrees(transform)
    yaw = abs(pose["yaw"])
    pitch = abs(pose["pitch"])
    roll = abs(pose["roll"])
    if yaw > 12.0 or pitch > 12.0 or roll > 8.0:
        warnings.append(
            "Head pose is outside the recommended range for a rating photo."
        )

    return CameraGeometry(
        focal_px=focal_px,
        focal_35mm=focal_35mm,
        focal_source=focal_source,
        focal_range_35mm=(float(focal_range[0]), float(focal_range[1])),
        ipd_px=ipd_px,
        iris_px=iris_px,
        iris_source=iris_source,
        distance_m=distance_m,
        distance_range_m=distance_range,
        perspective_index=float(perspective_index),
        perspective_label=perspective_label,
        pose=pose,
        warnings=tuple(warnings),
    )
