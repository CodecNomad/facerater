"""Build JSON reports and render plain-language command output."""

from __future__ import annotations

from typing import Any

from . import __version__
from .quality import PhotoAnalysis

SCHEMA_VERSION = "1.0"

_CHECK_TEXT = {
    "no_face": "No face was found.",
    "multiple_faces": "More than one face was found; use a photo with one person.",
    "face_clipped": "Part of the face is cut off at the edge of the photo.",
    "face_too_small": "The face is too small in the photo; move closer or use a higher-resolution image.",
    "pose": "The head is turned or tilted too far for a rating photo.",
    "pose_mild": "The head is slightly turned or tilted.",
    "sharpness": "The face is too blurred to measure reliably.",
    "sharpness_mild": "The photo is a little soft; a sharper photo may give a more reliable result.",
    "exposure": "The lighting is too dark, too bright, or too uneven.",
    "exposure_mild": "The lighting is a little uneven.",
    "expression": "The expression does not look relaxed and neutral (for example smiling, open mouth, or tense brows).",
    "expression_mild": "The expression may not be fully relaxed; this can slightly affect the result.",
    "expression_unknown": "The expression could not be checked.",
}


def build_check_report(photo: PhotoAnalysis) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "tool": {
            "name": "facerater",
            "version": __version__,
            "model": "MediaPipe Face Landmarker (float16/1)",
        },
        "mode": "check",
        "photo": photo.to_dict(),
    }


def build_rate_report(
    *,
    photo: PhotoAnalysis,
    geometry: dict[str, Any] | None = None,
    headline: dict[str, Any] | None = None,
    predictions: list[dict[str, Any]] | None = None,
    score_refusal: str | None = None,
    score_refusal_code: str | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "tool": {
            "name": "facerater",
            "version": __version__,
            "model": "MediaPipe Face Landmarker (float16/1)",
        },
        "mode": "rate",
        "photos": {"front": photo.to_dict()},
        "geometry": geometry,
        "headline": headline,
        "appearance_predictions": list(predictions or []),
        "score_refusal": score_refusal,
        "score_refusal_code": score_refusal_code,
    }


def _check_issue_lines(report: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for issue in report.get("photo", {}).get("issues", []):
        tag = "Problem" if issue.get("severity") == "fail" else "Note"
        text = _CHECK_TEXT.get(issue.get("code", ""), issue.get("message", ""))
        lines.append(f"  {tag}: {text}")
    return lines


def render_check_text(report: dict[str, Any]) -> str:
    """Short photo-quality report without capture logs."""
    photo = report.get("photo", {})
    issues = photo.get("issues", [])
    lines = ["FACERATER: PHOTO CHECK", f"Photo: {photo.get('path', '')}", ""]

    face_count = photo.get("details", {}).get("face_count", 0)
    if face_count == 0:
        lines.append("Result: no face found.")
        lines.append("Use a clear, front-facing photo where the whole face is visible.")
    elif not photo.get("usable"):
        lines.append("Result: this photo has some problems.")
        lines.append("")
        lines.extend(_check_issue_lines(report))
        lines.append("")
        lines.append("A clearer photo will give a more reliable rating.")
    else:
        lines.append("Result: ready to rate.")
        if issues:
            lines.append("")
            lines.extend(_check_issue_lines(report))
        else:
            lines.append("The face is clear and the expression looks neutral.")

    if report.get("annotated_image"):
        lines.extend(["", f"Annotated image saved: {report['annotated_image']}"])
    return "\n".join(lines)
