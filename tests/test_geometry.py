from __future__ import annotations

import numpy as np
import pytest
from helpers import synthetic_landmarks

from facerater.geometry import estimate_geometry


def _rig() -> np.ndarray:
    points = synthetic_landmarks()
    for cx, ring in ((437.0, (469, 470, 471, 472)), (563.0, (474, 475, 476, 477))):
        offsets = ((11.5, 0.0), (0.0, 11.5), (-11.5, 0.0), (0.0, -11.5))
        for index, (dx, dy) in zip(ring, offsets):
            points[index, 0] = (cx + dx) / 1000.0
            points[index, 1] = (330.0 + dy) / 1000.0
    return points


def test_assumed_phone_lens_without_exif() -> None:
    geometry = estimate_geometry(_rig(), 1000, 1000, np.eye(4), exif={})
    assert geometry.focal_source == "assumed"
    assert geometry.focal_35mm == pytest.approx(26.0)
    assert geometry.iris_source == "landmarks"
    assert geometry.iris_px == pytest.approx(23.0, abs=0.1)
    assert geometry.distance_m == pytest.approx(
        geometry.focal_px * 0.0117 / geometry.iris_px, rel=1e-3
    )
    assert any("EXIF" in warning for warning in geometry.warnings)
    payload = geometry.to_dict()
    assert payload["focal_source"] == "assumed"
    assert payload["camera_distance_range_m"][0] < payload["camera_distance_m"]
    assert payload["camera_distance_range_m"][1] > payload["camera_distance_m"]


def test_exif_focal_length_changes_distance_estimate() -> None:
    assumed = estimate_geometry(_rig(), 1000, 1000, np.eye(4), exif={})
    exif = estimate_geometry(_rig(), 1000, 1000, np.eye(4), exif={"focal_35mm": 50.0})
    assert exif.focal_source == "exif"
    assert exif.focal_px > assumed.focal_px * 1.8
    assert exif.distance_m > assumed.distance_m * 1.8
    assert "No usable EXIF" not in " ".join(exif.warnings)


def test_implausible_exif_focal_length_is_ignored() -> None:
    geometry = estimate_geometry(
        _rig(), 1000, 1000, np.eye(4), exif={"focal_35mm": 500.0}
    )
    assert geometry.focal_source == "assumed"
    assert any("outside the supported" in warning for warning in geometry.warnings)


def test_pose_is_reported_and_extreme_pose_warns() -> None:
    assert estimate_geometry(
        _rig(), 1000, 1000, np.eye(4), exif={"focal_35mm": 50.0}
    ).pose["yaw"] == pytest.approx(0.0)
    angle = np.radians(30.0)
    rotation = np.array(
        [
            [np.cos(angle), 0, np.sin(angle)],
            [0, 1, 0],
            [-np.sin(angle), 0, np.cos(angle)],
        ]
    )
    transform = np.eye(4)
    transform[:3, :3] = rotation
    geometry = estimate_geometry(
        _rig(), 1000, 1000, transform, exif={"focal_35mm": 50.0}
    )
    assert abs(geometry.pose["yaw"]) > 12.0
    assert any("Head pose" in warning for warning in geometry.warnings)


def test_close_up_is_flagged() -> None:
    points = _rig()
    points[:, 0] = 0.5 + (points[:, 0] - 0.5) * 2.0
    points[:, 1] = 0.5 + (points[:, 1] - 0.5) * 2.0
    geometry = estimate_geometry(points, 1000, 1000, np.eye(4), exif={})
    assert geometry.perspective_label == "close"
    assert any("close-up" in warning for warning in geometry.warnings)
