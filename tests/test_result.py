from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from facerater.appearance import AppearancePrediction, aggregate_appearance_predictions
from facerater.imaging import (
    OverlayError,
    annotate_appearance_poster,
    annotate_check_photo,
)
from facerater.result import build_rating_result
from facerater.terminal import render_result_text


def _headline() -> dict:
    predictions = [
        AppearancePrediction(
            model_id="fbp_medium_scut",
            model_version="1",
            raw_score=2.96974,
            raw_scale=(1.0, 5.0),
            group="medium",
            dataset="scut",
        ),
        AppearancePrediction(
            model_id="fbp_medium_meb",
            model_version="1",
            raw_score=4.7692,
            raw_scale=(1.0, 10.0),
            group="medium",
            dataset="meb",
        ),
        AppearancePrediction(
            model_id="fbp_pro_scut",
            model_version="1",
            raw_score=3.33506,
            raw_scale=(1.0, 5.0),
            group="pro",
            dataset="scut",
        ),
        AppearancePrediction(
            model_id="fbp_pro_meb",
            model_version="1",
            raw_score=5.21581,
            raw_scale=(1.0, 10.0),
            group="pro",
            dataset="meb",
        ),
    ]
    headline = aggregate_appearance_predictions(predictions)
    assert headline is not None
    return headline.to_dict()


def _report() -> dict:
    return {
        "schema_version": "1.0",
        "headline": _headline(),
        "geometry": {"perspective_label": "far"},
        "photos": {"front": {"issues": []}},
    }


def test_rating_result_is_single_verdict_with_model_components() -> None:
    result = build_rating_result(_report())
    assert result["status"] == "ok"
    score = result["headline"]["score"]
    assert result["headline"]["score_max"] == 10.0
    assert 0.0 <= score <= 10.0
    assert score == pytest.approx(result["headline"]["percentile"] / 10.0)
    assert "estimate" not in result["headline"]
    assert "confidence" not in result["headline"]
    assert "score_range" not in result["headline"]
    assert "calibration_status" not in result["headline"]
    assert "calibration_label" not in result
    assert "photo_quality" not in result
    assert not any(
        warning["code"] == "model_disagreement" for warning in result["warnings"]
    )
    assert len(result["components"]) == 2
    assert {component["id"] for component in result["components"]} == {"medium", "pro"}


def test_compact_terminal_view_has_no_geometry_wall() -> None:
    result = build_rating_result(_report())
    text = render_result_text(result, color=False, width=84)
    score_label = f"{result['headline']['score']:.2f}".rstrip("0").rstrip(".")
    assert "FACE RATING" in text
    assert "PROVISIONAL" not in text
    assert f"Score {score_label} out of 10" in text
    assert "/ 8" not in text
    assert "Confidence" not in text
    assert "MODELS" in text
    assert "medium" in text and "pro" in text
    assert "SCUT 2.97" in text
    assert "Geometry" not in text
    look_better = result["headline"]["people_who_look_better_percent"]
    look_worse = result["headline"]["people_who_look_worse_percent"]
    assert (
        f"You look better than {look_worse}% of people and "
        f"worse than {look_better}% of people"
    ) in text
    assert "ahead" not in text and "behind" not in text
    assert "■" in text and "□" in text
    bar_line = next(line.strip() for line in text.splitlines() if "■" in line)
    assert len(bar_line) == 10
    assert bar_line.count("■") == int(look_worse / 10.0 + 0.5)
    assert "█" not in text and "░" not in text


def test_no_face_result_uses_refusal_reason() -> None:
    report = {
        "schema_version": "1.0",
        "headline": None,
        "photos": {"front": {"issues": []}},
        "score_refusal": "No face was found in the front photo.",
        "score_refusal_code": "no_face",
    }
    result = build_rating_result(report)
    assert result["status"] == "no_rating"
    text = render_result_text(result, color=False, width=84)
    assert "No rating available for this photo." in text
    assert "No face was found in the front photo." in text


def test_close_up_warning_is_in_compact_result() -> None:
    report = _report()
    report["geometry"] = {"perspective_label": "close"}
    result = build_rating_result(report)
    warning_codes = [warning["code"] for warning in result["warnings"]]
    assert "close_up" in warning_codes
    text = render_result_text(result, color=False, width=84)
    assert "Close-up detected" in text
    hidden = render_result_text(result, color=False, width=84, show_notes=False)
    assert "Close-up detected" not in hidden
    assert "NOTES" not in hidden


def test_appearance_poster_is_written(tmp_path: Path) -> None:
    photo = tmp_path / "face.jpg"
    Image.new("RGB", (480, 720), (90, 110, 130)).save(photo)
    output = tmp_path / "poster.png"
    result = build_rating_result(_report())
    path = annotate_appearance_poster(photo, output, result)
    assert path == output
    assert output.is_file()
    with Image.open(output) as image:
        assert image.width == 1080
        assert image.height > 1300


def test_appearance_poster_accepts_fractional_score(tmp_path: Path) -> None:
    photo = tmp_path / "face.jpg"
    Image.new("RGB", (480, 720), (90, 110, 130)).save(photo)
    report = _report()
    report["headline"] = {
        "source": "appearance_composite",
        "score": 6.4,
        "score_max": 10.0,
        "percentile": 64,
        "people_who_look_better_percent": 36,
        "people_who_look_worse_percent": 64,
        "z_score": 0.36,
        "z_disagreement": 0.0,
        "reference": "FFHQ-relative attractiveness models (SCUT/MEBeauty)",
        "components": [],
    }
    result = build_rating_result(report)
    output = tmp_path / "poster.png"
    path = annotate_appearance_poster(photo, output, result)
    assert path == output
    assert output.is_file()


def test_check_poster_is_written(tmp_path: Path) -> None:
    photo = tmp_path / "face.jpg"
    Image.new("RGB", (480, 720), (90, 110, 130)).save(photo)
    output = tmp_path / "check.webp"
    path = annotate_check_photo(
        photo,
        output,
        headline="Photo has issues",
        detail="A clearer photo will give a better rating.",
        notes=["The face is a little soft."],
    )
    assert path == output
    assert output.is_file()
    with Image.open(output) as image:
        assert image.format == "WEBP"
        assert image.width == 1080


def test_annotate_rejects_mismatched_extension(tmp_path: Path) -> None:
    photo = tmp_path / "face.jpg"
    Image.new("RGB", (480, 720), (90, 110, 130)).save(photo)
    with pytest.raises(OverlayError, match="Unsupported output extension"):
        annotate_check_photo(
            photo,
            tmp_path / "out.bmp",
            headline="Photo looks usable",
            detail="Ready to rate.",
        )
