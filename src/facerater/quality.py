"""Photo loading and capture-quality checks."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .detector import FaceDetection, FaceDetector, pose_degrees

Severity = Literal["fail", "warn"]

MAX_PIXELS = 40_000_000
MIN_IPD_PX = 56.0
SHARPNESS_FAIL = 20.0
SHARPNESS_WARN = 50.0


class InputImageError(RuntimeError):
    """Raised when an input path is missing or cannot be decoded."""


@dataclass
class RGBImage:
    rgb: np.ndarray
    width: int
    height: int
    path: str
    exif: dict[str, Any] = field(default_factory=dict)


@dataclass
class Issue:
    code: str
    severity: Severity
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "severity": self.severity, "message": self.message}


@dataclass
class PhotoAnalysis:
    path: str
    width: int
    height: int
    usable: bool
    issues: list[Issue] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)
    face: FaceDetection | None = field(default=None, repr=False)

    @property
    def failures(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.severity == "fail"]

    @property
    def warnings(self) -> list[Issue]:
        return [issue for issue in self.issues if issue.severity == "warn"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "width": self.width,
            "height": self.height,
            "usable": self.usable,
            "issues": [issue.to_dict() for issue in self.issues],
            "details": self.details,
        }


def load_rgb(path: str | Path) -> RGBImage:
    """Load, EXIF-orient, and convert an image to 8-bit RGB."""
    image_path = Path(path).expanduser()
    if not image_path.is_file():
        raise InputImageError(f"Image not found: {image_path}")
    try:
        with Image.open(image_path) as source:
            width, height = source.size
            if width <= 0 or height <= 0:
                raise InputImageError(f"Image has invalid dimensions: {image_path}")
            if width * height > MAX_PIXELS:
                raise InputImageError(
                    f"Image is too large ({width}x{height}); limit is "
                    f"{MAX_PIXELS // 1_000_000} megapixels."
                )
            exif: dict[str, Any] = {}
            try:
                raw_exif = source.getexif()
                focal_length = raw_exif.get(37386)  # FocalLength
                focal_35mm = raw_exif.get(41989)  # FocalLengthIn35mmFilm
                if focal_length is not None:
                    exif["focal_length_mm"] = float(focal_length)
                if focal_35mm is not None:
                    exif["focal_35mm"] = float(focal_35mm)
            except (AttributeError, TypeError, ValueError):
                exif = {}
            image = ImageOps.exif_transpose(source).convert("RGB")
            rgb = np.asarray(image, dtype=np.uint8)
    except InputImageError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InputImageError(f"Could not read image {image_path}: {exc}") from exc
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise InputImageError(f"Unsupported image data in {image_path}")
    return RGBImage(
        rgb=np.ascontiguousarray(rgb),
        width=int(rgb.shape[1]),
        height=int(rgb.shape[0]),
        path=str(image_path),
        exif=exif,
    )


def _add_issue(
    issues: list[Issue], code: str, severity: Severity, message: str
) -> None:
    issues.append(Issue(code=code, severity=severity, message=message))


def _check_pose(pose: dict[str, float]) -> list[Issue]:
    issues: list[Issue] = []
    yaw, pitch, roll = abs(pose["yaw"]), abs(pose["pitch"]), abs(pose["roll"])
    if yaw > 12 or pitch > 12 or roll > 8:
        _add_issue(
            issues,
            "pose",
            "fail",
            f"Front view needs a straighter head pose (yaw {yaw:.1f}°, "
            f"pitch {pitch:.1f}°, roll {roll:.1f}°; limits are 12°/12°/8°).",
        )
    elif yaw > 8 or pitch > 8 or roll > 5:
        _add_issue(
            issues,
            "pose_mild",
            "warn",
            f"Head pose is slightly off straight (yaw {yaw:.1f}°, "
            f"pitch {pitch:.1f}°, roll {roll:.1f}°; ideal is within 8°/8°/5°).",
        )
    return issues


def _check_sharpness(
    rgb: np.ndarray, bbox: tuple[float, float, float, float]
) -> tuple[float, list[Issue]]:
    height, width = rgb.shape[:2]
    x0, y0, x1, y1 = bbox
    pad_x = (x1 - x0) * 0.08
    pad_y = (y1 - y0) * 0.08
    left = max(0, math.floor(x0 - pad_x))
    top = max(0, math.floor(y0 - pad_y))
    right = min(width, math.ceil(x1 + pad_x))
    bottom = min(height, math.ceil(y1 + pad_y))
    if right - left < 8 or bottom - top < 8:
        return 0.0, [
            Issue("sharpness", "fail", "Face region is too small to assess detail.")
        ]

    crop = rgb[top:bottom, left:right]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    scale = 400.0 / gray.shape[1]
    resized = cv2.resize(
        gray,
        (400, max(2, round(gray.shape[0] * scale))),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
    )
    variance = float(cv2.Laplacian(resized, cv2.CV_64F).var())
    issues: list[Issue] = []
    if variance < SHARPNESS_FAIL:
        _add_issue(
            issues,
            "sharpness",
            "fail",
            f"Face detail looks too blurred for measurement "
            f"(sharpness {variance:.0f}; need at least {SHARPNESS_FAIL:.0f}).",
        )
    elif variance < SHARPNESS_WARN:
        _add_issue(
            issues,
            "sharpness_mild",
            "warn",
            f"Face detail is only moderately sharp (sharpness {variance:.0f}; "
            f"prefer at least {SHARPNESS_WARN:.0f}).",
        )
    return round(variance, 2), issues


def _check_exposure(
    rgb: np.ndarray, bbox: tuple[float, float, float, float]
) -> tuple[dict[str, float], list[Issue]]:
    height, width = rgb.shape[:2]
    x0, y0, x1, y1 = bbox
    left = max(0, math.floor(x0))
    top = max(0, math.floor(y0))
    right = min(width, math.ceil(x1))
    bottom = min(height, math.ceil(y1))
    crop = rgb[top:bottom, left:right]
    if crop.size == 0:
        return {}, [Issue("exposure", "fail", "Face region is empty.")]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    p5, median, p95 = (float(v) for v in np.percentile(gray, [5, 50, 95]))
    clipped = float(np.mean((gray < 5) | (gray > 250)))
    details = {
        "p5": round(p5, 2),
        "median": round(median, 2),
        "p95": round(p95, 2),
        "dynamic_range": round(p95 - p5, 2),
        "clipped_fraction": round(clipped, 4),
    }
    issues: list[Issue] = []
    if median < 30 or median > 228 or clipped > 0.22 or (p95 - p5) < 22:
        _add_issue(
            issues,
            "exposure",
            "fail",
            "Face lighting/exposure is too poor for reliable measurement "
            f"(median {median:.0f}/255, clipped {clipped:.0%}).",
        )
    elif median < 48 or median > 210 or clipped > 0.10 or (p95 - p5) < 38:
        _add_issue(
            issues,
            "exposure_mild",
            "warn",
            f"Lighting is less even than ideal (median {median:.0f}/255, "
            f"clipped {clipped:.0%}).",
        )
    return details, issues


_SIGNAL_LABELS = {
    "smile": "smiling",
    "jaw_open": "jaw open",
    "brow_down": "lowered/strained brows",
    "blink": "closed eyes",
    "squint": "squinting",
    "brow_up": "raised brows",
    "frown": "frowning mouth",
    "pucker": "puckered lips",
    "press": "pressed lips",
    "sneer": "nose sneer",
    "puff": "puffed cheeks",
    "stretch": "stretched mouth",
}

_EXPRESSION_STRONG = {
    "smile": 0.72,
    "jaw_open": 0.32,
    "brow_down": 0.62,
    "blink": 0.62,
    "brow_up": 0.50,
    "frown": 0.45,
    "pucker": 0.55,
    "press": 0.50,
    "sneer": 0.50,
    "puff": 0.40,
    "stretch": 0.55,
}
_EXPRESSION_WARN = {
    "smile": 0.45,
    "jaw_open": 0.18,
    "brow_down": 0.38,
    "blink": 0.40,
    "squint": 0.55,
    "brow_up": 0.28,
    "frown": 0.25,
    "pucker": 0.32,
    "press": 0.30,
    "sneer": 0.30,
    "puff": 0.20,
    "stretch": 0.30,
}


def expression_signals(blendshapes: dict[str, float]) -> dict[str, float]:
    """Condense the 52 blendshapes into a few interpretable strain signals."""
    get = blendshapes.get

    def mean(prefix: str) -> float:
        values = [get(f"{prefix}Left"), get(f"{prefix}Right")]
        values = [float(v) for v in values if v is not None]
        return sum(values) / len(values) if values else 0.0

    def maxv(*names: str) -> float:
        values = [float(get(name)) for name in names if get(name) is not None]
        return max(values) if values else 0.0

    return {
        "smile": round(mean("mouthSmile"), 4),
        "jaw_open": round(float(get("jawOpen", 0.0)), 4),
        "brow_down": round(mean("browDown"), 4),
        "blink": round(maxv("eyeBlinkLeft", "eyeBlinkRight"), 4),
        "squint": round(maxv("eyeSquintLeft", "eyeSquintRight"), 4),
        "brow_up": round(maxv("browInnerUp", "browOuterUpLeft", "browOuterUpRight"), 4),
        "frown": round(maxv("mouthFrownLeft", "mouthFrownRight"), 4),
        "pucker": round(maxv("mouthPucker"), 4),
        "press": round(mean("mouthPress"), 4),
        "sneer": round(maxv("noseSneerLeft", "noseSneerRight"), 4),
        "puff": round(float(get("cheekPuff", 0.0)), 4),
        "stretch": round(mean("mouthStretch"), 4),
    }


def _check_expression(
    blendshapes: dict[str, float],
) -> tuple[str, dict[str, Any], list[Issue]]:
    if not blendshapes:
        return (
            "unknown",
            {"label": "unknown", "signals": {}},
            [Issue("expression_unknown", "warn", "Expression could not be checked.")],
        )
    signals = expression_signals(blendshapes)
    strong = [
        (name, value)
        for name, value in signals.items()
        if name in _EXPRESSION_STRONG and value >= _EXPRESSION_STRONG[name]
    ]
    warns = [
        (name, value)
        for name, value in signals.items()
        if name in _EXPRESSION_WARN and value >= _EXPRESSION_WARN[name]
    ]
    strong.sort(key=lambda item: -item[1])
    warns.sort(key=lambda item: -item[1])
    issues: list[Issue] = []
    if strong:
        label = "non_neutral"
        top = ", ".join(
            f"{_SIGNAL_LABELS.get(name, name)} {value:.2f}"
            for name, value in strong[:3]
        )
        _add_issue(
            issues,
            "expression",
            "fail",
            "Expression appears non-neutral "
            f"({top}). Use a relaxed, closed-mouth, neutral expression.",
        )
    elif warns:
        label = "mildly_non_neutral"
        top = ", ".join(
            f"{_SIGNAL_LABELS.get(name, name)} {value:.2f}" for name, value in warns[:2]
        )
        _add_issue(
            issues,
            "expression_mild",
            "warn",
            f"Expression may not be fully neutral ({top}).",
        )
    else:
        label = "neutral"
    return label, {"label": label, "signals": signals}, issues


def analyze_photo(detector: FaceDetector, path: str | Path) -> PhotoAnalysis:
    """Analyze a photo and return capture checks and issues."""
    image = load_rgb(path)
    detections = detector.detect(image.rgb)
    analysis = PhotoAnalysis(
        path=image.path,
        width=image.width,
        height=image.height,
        usable=False,
        details={
            "face_count": len(detections),
        },
    )

    if not detections:
        _add_issue(analysis.issues, "no_face", "fail", "No face was detected.")
        return analysis

    if len(detections) > 1:
        _add_issue(
            analysis.issues,
            "multiple_faces",
            "fail",
            f"{len(detections)} faces were detected. Use a photo with exactly one person.",
        )

    face = detections[0]
    analysis.face = face
    normalized = face.landmarks[:, :2]
    points = normalized * np.array([image.width, image.height])
    x0, y0 = points.min(axis=0)
    x1, y1 = points.max(axis=0)
    bbox = (float(x0), float(y0), float(x1), float(y1))

    pose = pose_degrees(face.transform)
    ipd = float(np.hypot(*(points[468] - points[473])))
    analysis.details.update(
        {
            "bbox_px": [round(v, 1) for v in bbox],
            "pose": pose,
            "interpupillary_px": round(ipd, 2),
            "exif": dict(image.exif),
        }
    )

    if (
        normalized[:, 0].min() < 0.005
        or normalized[:, 1].min() < 0.005
        or normalized[:, 0].max() > 0.995
        or normalized[:, 1].max() > 0.995
    ):
        _add_issue(
            analysis.issues,
            "face_clipped",
            "fail",
            "Part of the face is at or beyond the image edge. Leave a small margin "
            "around the head.",
        )

    if ipd < MIN_IPD_PX:
        _add_issue(
            analysis.issues,
            "face_too_small",
            "fail",
            f"Face is too small for reliable measurement (iris spacing {ipd:.0f} px; "
            f"need at least {MIN_IPD_PX:.0f} px). Use a closer or higher-resolution photo.",
        )

    analysis.issues.extend(_check_pose(pose))

    sharpness, sharp_issues = _check_sharpness(image.rgb, bbox)
    analysis.issues.extend(sharp_issues)
    analysis.details["sharpness"] = {"laplacian_variance": sharpness}

    exposure, exposure_issues = _check_exposure(image.rgb, bbox)
    analysis.issues.extend(exposure_issues)
    analysis.details["exposure"] = exposure

    _, expression_details, expression_issues = _check_expression(face.blendshapes)
    analysis.details["expression"] = expression_details
    analysis.issues.extend(expression_issues)

    analysis.usable = not analysis.failures
    return analysis
