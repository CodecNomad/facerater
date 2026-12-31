from __future__ import annotations

import numpy as np

from facerater.detector import FaceDetection
from facerater.quality import Issue, PhotoAnalysis
from facerater.report import build_check_report, build_rate_report, render_check_text


def _photo(*, face: FaceDetection | None = None, usable: bool = False) -> PhotoAnalysis:
    return PhotoAnalysis(
        path="photo.jpg",
        width=786,
        height=602,
        usable=usable,
        issues=[
            Issue("sharpness", "fail", "Face detail looks too blurred."),
            Issue("expression", "fail", "Expression appears non-neutral."),
        ],
        details={
            "face_count": 1 if face is not None else 0,
            "pose": {"yaw": 4.8, "pitch": 7.0, "roll": 1.2},
        },
        face=face,
    )


def _face() -> FaceDetection:
    return FaceDetection(
        landmarks=np.zeros((478, 3)), transform=np.eye(4), blendshapes={}
    )


def test_check_report_no_face_is_plain() -> None:
    report = build_check_report(_photo(face=None))
    text = render_check_text(report)
    assert "Result: no face found." in text
    assert "VALIDITY" not in text
    assert "FAIL" not in text


def test_check_report_lists_problems() -> None:
    report = build_check_report(_photo(face=_face(), usable=False))
    text = render_check_text(report)
    assert "Result: this photo has some problems." in text
    assert "The face is too blurred to measure reliably." in text
    assert "A clearer photo will give a more reliable rating." in text


def test_check_report_usable_without_issues() -> None:
    photo = PhotoAnalysis(
        path="photo.jpg",
        width=786,
        height=602,
        usable=True,
        details={"face_count": 1},
    )
    text = render_check_text(build_check_report(photo))
    assert "Result: ready to rate." in text
    assert "The face is clear and the expression looks neutral." in text


def test_rate_report_contains_appearance_and_refusal_fields() -> None:
    photo = _photo(face=None, usable=False)
    headline = {
        "source": "appearance_composite",
        "score": 3,
        "percentile": 50,
    }
    report = build_rate_report(
        photo=photo,
        geometry={"perspective_label": "far"},
        headline=headline,
        predictions=[{"model_id": "sample"}],
        score_refusal="No face was found in the front photo.",
        score_refusal_code="no_face",
    )
    assert report["schema_version"] == "1.0"
    assert report["headline"] == headline
    assert report["appearance_predictions"] == [{"model_id": "sample"}]
    assert report["score_refusal_code"] == "no_face"
    assert report["photos"]["front"]["path"] == "photo.jpg"
    assert report["geometry"]["perspective_label"] == "far"
    assert "limits" not in report
    assert "disclaimer" not in report
    assert "face_quality" not in report


def test_check_report_has_no_limits_or_disclaimer() -> None:
    report = build_check_report(_photo(face=_face(), usable=True))
    assert report["schema_version"] == "1.0"
    assert "limits" not in report
    assert "disclaimer" not in report
