"""ONNX Runtime adapter for local attractiveness models."""

from __future__ import annotations

import importlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from .alignment import AlignmentSpec, align_face
from .base import AppearanceModelError, AppearancePrediction


@dataclass(frozen=True)
class OnnxModelConfig:
    model_id: str
    model_version: str
    model_path: str
    raw_scale: tuple[float, float] = (1.0, 5.0)
    output_kind: Literal["scalar", "distribution"] = "scalar"
    normalization: Literal["zero_one", "imagenet"] = "zero_one"
    input_name: str | None = None
    score_output_name: str | None = None
    distribution_output_name: str | None = None
    flip_tta: bool = False
    group: str | None = None
    dataset: str | None = None
    alignment: AlignmentSpec = field(default_factory=AlignmentSpec)
    license_note: str = ""

    @classmethod
    def from_manifest(cls, path: str | Path) -> OnnxModelConfig:
        manifest_path = Path(path)
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        model_path = Path(payload["model_path"])
        if not model_path.is_absolute():
            model_path = (manifest_path.parent / model_path).resolve()
        alignment_payload = payload.get("alignment", {})
        alignment = AlignmentSpec(
            size=int(alignment_payload.get("size", 224)),
            left_eye_x=float(alignment_payload.get("left_eye_x", 0.30)),
            right_eye_x=float(alignment_payload.get("right_eye_x", 0.70)),
            eye_y=float(alignment_payload.get("eye_y", 0.38)),
            version=str(alignment_payload.get("version", "iris-eye-v1")),
            mode=str(alignment_payload.get("mode", "iris")),
            face_box_multiplier=float(
                alignment_payload.get("face_box_multiplier", 2.05)
            ),
            center_y_shift_fraction=float(
                alignment_payload.get("center_y_shift_fraction", -0.08)
            ),
        )
        scale = payload.get("raw_scale", [1.0, 5.0])
        return cls(
            model_id=str(payload["model_id"]),
            model_version=str(payload["model_version"]),
            model_path=str(model_path),
            raw_scale=(float(scale[0]), float(scale[1])),
            output_kind=payload.get("output_kind", "scalar"),
            normalization=payload.get("normalization", "zero_one"),
            input_name=payload.get("input_name"),
            score_output_name=payload.get("score_output_name"),
            distribution_output_name=payload.get("distribution_output_name"),
            flip_tta=bool(payload.get("flip_tta", False)),
            group=str(payload["group"]) if payload.get("group") is not None else None,
            dataset=str(payload["dataset"])
            if payload.get("dataset") is not None
            else None,
            alignment=alignment,
            license_note=str(payload.get("license_note", "")),
        )


class OnnxAppearanceModel:
    """Run a local ONNX model producing a score or score-bin distribution."""

    def __init__(self, config: OnnxModelConfig) -> None:
        try:
            onnxruntime = importlib.import_module("onnxruntime")
        except ImportError as exc:  # pragma: no cover - required dependency
            raise AppearanceModelError(
                "ONNX models require the 'onnxruntime' package."
            ) from exc
        model_path = Path(config.model_path)
        if not model_path.is_file():
            raise AppearanceModelError(f"Model file not found: {model_path}")
        if config.raw_scale[0] >= config.raw_scale[1]:
            raise AppearanceModelError("Model raw_scale is invalid")
        self.config = config
        self.model_id = config.model_id
        self.model_version = config.model_version
        try:
            self._session = onnxruntime.InferenceSession(
                str(model_path), providers=["CPUExecutionProvider"]
            )
        except Exception as exc:  # pragma: no cover - runtime dependent
            raise AppearanceModelError(f"Could not load ONNX model: {exc}") from exc
        inputs = self._session.get_inputs()
        if not inputs:
            raise AppearanceModelError("ONNX model has no inputs")
        self._input_name = config.input_name or inputs[0].name
        self._output_names = [output.name for output in self._session.get_outputs()]

    def _preprocess(self, aligned: np.ndarray) -> np.ndarray:
        image = aligned.astype(np.float32) / 255.0
        if self.config.normalization == "imagenet":
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            image = (image - mean) / std
        return np.transpose(image, (2, 0, 1))[None, ...]

    def _select_outputs(self) -> tuple[str | None, str | None]:
        score_name = self.config.score_output_name
        distribution_name = self.config.distribution_output_name
        if score_name is None and distribution_name is None:
            if self.config.output_kind == "distribution":
                distribution_name = self._output_names[0]
            else:
                score_name = self._output_names[0]
        elif self.config.output_kind == "distribution" and distribution_name is None:
            distribution_name = score_name
            score_name = None
        for name in (score_name, distribution_name):
            if name is not None and name not in self._output_names:
                raise AppearanceModelError(f"ONNX model has no output named {name!r}")
        return score_name, distribution_name

    @staticmethod
    def _select_row(values: np.ndarray, batch_size: int) -> np.ndarray:
        array = np.asarray(values, dtype=np.float64)
        if array.ndim == 0:
            return array.reshape(1)
        if array.shape[0] == batch_size:
            return array.mean(axis=0) if batch_size > 1 else array[0]
        return array.reshape(-1)

    @staticmethod
    def _probabilities(values: np.ndarray) -> np.ndarray:
        flat = np.asarray(values, dtype=np.float64).reshape(-1)
        if flat.size < 2:
            raise AppearanceModelError("Distribution output needs at least two bins")
        if not np.all(np.isfinite(flat)):
            raise AppearanceModelError("Model returned invalid values")
        if np.any(flat < 0) or not np.isclose(flat.sum(), 1.0, atol=1e-3):
            shifted = flat - np.max(flat)
            exp = np.exp(shifted)
            return exp / exp.sum()
        return flat / flat.sum()

    def predict(self, rgb: np.ndarray, landmarks: np.ndarray) -> AppearancePrediction:
        aligned = align_face(rgb, landmarks, spec=self.config.alignment)
        tensor = self._preprocess(aligned.image)
        batch_size = 1
        if self.config.flip_tta:
            tensor = np.concatenate((tensor, tensor[..., ::-1]), axis=0)
            batch_size = 2
        score_name, distribution_name = self._select_outputs()
        requested = [name for name in (score_name, distribution_name) if name]
        started = time.perf_counter()
        try:
            outputs = self._session.run(requested, {self._input_name: tensor})
        except Exception as exc:  # pragma: no cover - runtime dependent
            raise AppearanceModelError(f"Model inference failed: {exc}") from exc
        latency_ms = (time.perf_counter() - started) * 1000.0
        output_map = dict(zip(requested, outputs))

        low, high = self.config.raw_scale
        probabilities: np.ndarray | None = None
        distribution_score: float | None = None
        interval: tuple[float, float] | None = None
        if distribution_name is not None:
            probabilities = self._probabilities(
                self._select_row(output_map[distribution_name], batch_size)
            )
            centers = np.linspace(low, high, probabilities.size)
            distribution_score = float(np.dot(probabilities, centers))
            cdf = np.cumsum(probabilities)
            interval = (
                float(np.interp(0.10, cdf, centers)),
                float(np.interp(0.90, cdf, centers)),
            )

        raw_score: float
        if score_name is not None:
            score_values = np.asarray(
                self._select_row(output_map[score_name], batch_size), dtype=np.float64
            ).reshape(-1)
            if score_values.size == 0 or not np.all(np.isfinite(score_values)):
                raise AppearanceModelError("Model returned invalid values")
            raw_score = float(score_values[0])
        elif distribution_score is not None:
            raw_score = distribution_score
        else:
            raise AppearanceModelError("Model returned no score or distribution")

        preprocessing_version = (
            f"{self.config.alignment.version}/{self.config.normalization}"
            + ("/flip-tta" if self.config.flip_tta else "")
        )
        return AppearancePrediction(
            model_id=self.model_id,
            model_version=self.model_version,
            raw_score=raw_score,
            raw_scale=(low, high),
            distribution=tuple(float(value) for value in probabilities)
            if probabilities is not None
            else None,
            prediction_interval=interval,
            preprocessing_version=preprocessing_version,
            latency_ms=latency_ms,
            group=self.config.group,
            dataset=self.config.dataset,
        )
