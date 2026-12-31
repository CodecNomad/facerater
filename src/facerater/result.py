"""Presentation-neutral rating result shared by terminal, poster, and JSON."""

from __future__ import annotations

from typing import Any

RESULT_STATUS_OK = "ok"
RESULT_STATUS_NO_RATING = "no_rating"


def _headline_view(headline: dict[str, Any] | None) -> dict[str, Any] | None:
    if not headline or headline.get("score") is None:
        return None
    return {
        "source": headline.get("source"),
        "score": headline.get("score"),
        "score_max": headline.get("score_max", 10.0),
        "percentile": headline.get("percentile"),
        "people_who_look_better_percent": headline.get(
            "people_who_look_better_percent"
        ),
        "people_who_look_worse_percent": headline.get(
            "people_who_look_worse_percent", headline.get("percentile")
        ),
        "reference": headline.get("reference"),
        "z_score": headline.get("z_score"),
        "z_disagreement": headline.get("z_disagreement"),
    }


def _components(headline: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not headline:
        return []
    components: list[dict[str, Any]] = []
    for item in headline.get("components", []):
        raw: dict[str, float] = {}
        if item.get("scut") is not None:
            raw["scut"] = float(item["scut"])
        if item.get("meb") is not None:
            raw["meb"] = float(item["meb"])
        component = {
            "id": item.get("group"),
            "label": item.get("group"),
            "percentile": item.get("percentile"),
            "z_score": item.get("z_score"),
            "raw": raw,
        }
        if item.get("models"):
            component["models"] = list(item["models"])
        components.append(component)
    return components


def _warnings(report: dict[str, Any]) -> list[dict[str, str]]:
    warnings: list[dict[str, str]] = []
    geometry = report.get("geometry") or {}
    if geometry.get("perspective_label") == "close":
        warnings.append(
            {
                "code": "close_up",
                "message": (
                    "Close-up detected; use a photo from 1.5-2 m for a more "
                    "reliable result."
                ),
            }
        )
    front = (report.get("photos") or {}).get("front") or {}
    refusal_code = report.get("score_refusal_code")
    for issue in front.get("issues", []):
        if issue.get("code") == "no_face" and refusal_code == "no_face":
            continue
        if issue.get("code") in {"pose_mild", "sharpness_mild", "exposure_mild"}:
            warnings.append(
                {
                    "code": str(issue.get("code") or "capture"),
                    "message": str(issue.get("message") or ""),
                }
            )
            continue
        if issue.get("severity") == "fail":
            warnings.append(
                {
                    "code": str(issue.get("code") or "capture"),
                    "message": str(issue.get("message") or "Capture check failed."),
                }
            )

    refusal = str(report.get("score_refusal") or "").strip()
    if refusal:
        warnings.insert(
            0,
            {
                "code": str(report.get("score_refusal_code") or "no_rating"),
                "message": refusal,
            },
        )
    return warnings


def build_rating_result(report: dict[str, Any]) -> dict[str, Any]:
    """Build the single result object used by CLI output and the poster."""
    headline_source = report.get("headline")
    headline = _headline_view(headline_source)
    status = RESULT_STATUS_OK if headline is not None else RESULT_STATUS_NO_RATING
    result = {
        "schema_version": report.get("schema_version"),
        "status": status,
        "headline": headline,
        "components": _components(headline_source),
        "warnings": _warnings(report),
    }
    return result
