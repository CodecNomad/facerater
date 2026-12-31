"""Shared attractiveness prediction data types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class AppearanceModelError(RuntimeError):
    """Raised when a model cannot be loaded or evaluated."""


@dataclass(frozen=True)
class AppearancePrediction:
    model_id: str
    model_version: str
    raw_score: float
    raw_scale: tuple[float, float]
    distribution: tuple[float, ...] | None = None
    prediction_interval: tuple[float, float] | None = None
    preprocessing_version: str = "v1"
    latency_ms: float | None = None
    group: str | None = None
    dataset: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model_id": self.model_id,
            "model_version": self.model_version,
            "raw_score": round(self.raw_score, 5),
            "raw_scale": [self.raw_scale[0], self.raw_scale[1]],
            "preprocessing_version": self.preprocessing_version,
        }
        if self.group is not None:
            payload["group"] = self.group
        if self.dataset is not None:
            payload["dataset"] = self.dataset
        if self.distribution is not None:
            payload["distribution"] = [round(value, 6) for value in self.distribution]
        if self.prediction_interval is not None:
            payload["prediction_interval"] = [
                round(self.prediction_interval[0], 5),
                round(self.prediction_interval[1], 5),
            ]
        if self.latency_ms is not None:
            payload["latency_ms"] = round(self.latency_ms, 3)
        return payload
