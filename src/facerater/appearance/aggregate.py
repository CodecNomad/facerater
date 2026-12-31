"""Face rating composite from paired SCUT/MEBeauty predictors."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

from .base import AppearancePrediction

# FFHQ reference calibration constants published with the distilled model card.
FFHQ_SCUT_MEAN = 2.98
FFHQ_SCUT_STD = 0.38
FFHQ_MEB_MEAN = 5.24
FFHQ_MEB_STD = 0.84
FFHQ_MEB_WEIGHT = 0.65
FFHQ_SCUT_WEIGHT = 0.35


def _infer_dataset(prediction: AppearancePrediction) -> str | None:
    if prediction.dataset:
        return prediction.dataset.lower()
    low, high = prediction.raw_scale
    if abs(low - 1.0) < 1e-6 and abs(high - 5.0) < 1e-6:
        return "scut"
    if abs(low - 1.0) < 1e-6 and abs(high - 10.0) < 1e-6:
        return "meb"
    return None


def _group_for(prediction: AppearancePrediction) -> str:
    if prediction.group:
        return prediction.group
    for suffix in ("_scut", "_meb"):
        if prediction.model_id.endswith(suffix):
            return prediction.model_id[: -len(suffix)]
    return prediction.model_id


@dataclass(frozen=True)
class AppearanceHeadline:
    score: float
    score_max: float
    percentile: int
    z_score: float
    z_disagreement: float
    components: tuple[dict[str, Any], ...]
    reference: str = "FFHQ-relative attractiveness models (SCUT/MEBeauty)"

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": "appearance_composite",
            "reference": self.reference,
            "score": round(self.score, 4),
            "score_max": self.score_max,
            "percentile": self.percentile,
            "people_who_look_better_percent": 100 - self.percentile,
            "people_who_look_worse_percent": self.percentile,
            "z_score": round(self.z_score, 4),
            "z_disagreement": round(self.z_disagreement, 4),
            "components": list(self.components),
        }


def aggregate_appearance_predictions(
    predictions: list[AppearancePrediction],
) -> AppearanceHeadline | None:
    """Build a face rating while preserving model disagreement.

    SCUT and MEBeauty outputs from the same backbone form one group. Their
    z-scores are combined with the model-card blend weights, then the group
    scores are combined with a median. The 0–10 score is mapped linearly from
    the comparison percentile.
    """
    if not predictions:
        return None
    grouped: dict[str, dict[str, AppearancePrediction]] = {}
    for prediction in predictions:
        dataset = _infer_dataset(prediction)
        if dataset is None:
            continue
        grouped.setdefault(_group_for(prediction), {})[dataset] = prediction
    if not grouped:
        return None

    group_components: list[dict[str, Any]] = []
    group_z: list[float] = []
    for group in sorted(grouped):
        entries = grouped[group]
        weighted_sum = 0.0
        total_weight = 0.0
        component: dict[str, Any] = {"group": group}
        if "scut" in entries:
            scut = entries["scut"]
            z_scut = (scut.raw_score - FFHQ_SCUT_MEAN) / FFHQ_SCUT_STD
            weighted_sum += FFHQ_SCUT_WEIGHT * z_scut
            total_weight += FFHQ_SCUT_WEIGHT
            component["scut"] = round(scut.raw_score, 5)
            component["z_scut"] = round(z_scut, 4)
        if "meb" in entries:
            meb = entries["meb"]
            z_meb = (meb.raw_score - FFHQ_MEB_MEAN) / FFHQ_MEB_STD
            weighted_sum += FFHQ_MEB_WEIGHT * z_meb
            total_weight += FFHQ_MEB_WEIGHT
            component["meb"] = round(meb.raw_score, 5)
            component["z_meb"] = round(z_meb, 4)
        if total_weight <= 0:
            continue
        z_group = weighted_sum / total_weight
        component["z_score"] = round(z_group, 4)
        component["percentile"] = round(NormalDist().cdf(z_group) * 100.0, 1)
        component["models"] = sorted(
            prediction.model_id for prediction in entries.values()
        )
        group_components.append(component)
        group_z.append(z_group)

    if not group_z:
        return None
    ordered = sorted(group_z)
    count = len(ordered)
    if count % 2:
        median_z = ordered[count // 2]
    else:
        median_z = (ordered[count // 2 - 1] + ordered[count // 2]) / 2.0
    disagreement = max(group_z) - min(group_z)
    percentile = max(0, min(100, round(NormalDist().cdf(median_z) * 100.0)))
    score = percentile / 10.0

    return AppearanceHeadline(
        score=score,
        score_max=10.0,
        percentile=percentile,
        z_score=median_z,
        z_disagreement=disagreement,
        components=tuple(group_components),
    )
