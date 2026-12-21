"""Small fixed-point learned predictors used by Ponyo bitstreams."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

MODEL_VERSION = "ponyo-causal-mlp-q8.8-v2"
LEGACY_FOUR_NEIGHBOR_MODEL_VERSION = "ponyo-single-image-4n-mlp-q8.8-v1"
FOUR_NEIGHBOR_MODEL_VERSION = "ponyo-single-image-4n-mlp-q8.8-v2"


def _round_div(numerator: int, denominator: int) -> int:
    if numerator >= 0:
        return (numerator + denominator // 2) // denominator
    return -((-numerator + denominator // 2) // denominator)


def _round_div_array(values: np.ndarray, denominator: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.int64)
    half = denominator // 2
    return np.where(values >= 0, (values + half) // denominator,
                    -((-values + half) // denominator))


def _normalise_context(left: np.ndarray, up: np.ndarray, upper_left: np.ndarray) -> np.ndarray:
    values = np.concatenate((left[:3], up[:3], upper_left[:3])).astype(np.int64)
    out = np.empty(9, dtype=np.int64)
    for index, value in enumerate(values):
        channel = index % 3
        out[index] = (
            _round_div((int(value) - 128) * 256, 127)
            if channel == 0 else _round_div(int(value) * 256, 255)
        )
    return out


def _normalise_four_contexts(contexts: np.ndarray) -> np.ndarray:
    values = np.asarray(contexts, dtype=np.int64)
    if values.shape != (4, 3):
        raise ValueError("four-neighbour context must have shape (4, 3)")
    flattened = values.reshape(12)
    out = np.empty(12, dtype=np.int64)
    for index, value in enumerate(flattened):
        channel = index % 3
        out[index] = (
            _round_div((int(value) - 128) * 256, 127)
            if channel == 0 else _round_div(int(value) * 256, 255)
        )
    return out


def _normalise_four_contexts_batch(contexts: np.ndarray) -> np.ndarray:
    values = np.asarray(contexts, dtype=np.int64)
    if values.ndim != 3 or values.shape[1:] != (4, 3):
        raise ValueError("four-neighbour batch must have shape (N, 4, 3)")
    flattened = values.reshape(len(values), 12)
    channel_index = np.arange(12) % 3
    normalised = np.empty_like(flattened, dtype=np.int64)
    luma = channel_index == 0
    normalised[:, luma] = _round_div_array(
        (flattened[:, luma] - 128) * 256, 127
    )
    normalised[:, ~luma] = _round_div_array(flattened[:, ~luma] * 256, 255)
    return normalised


def _run_integer_mlp(
    features: np.ndarray,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
) -> tuple[int, int, int]:
    x = features.astype(np.int64, copy=False)
    h1 = (x @ w1.astype(np.int64)) >> 8
    h1 = np.clip(h1 + b1, 0, 8192)
    output = (h1 @ w2.astype(np.int64)) >> 8
    output = np.clip(output + b2, -2048, 2048)
    y = 128 + _round_div(int(output[0]) * 127, 256)
    co = _round_div(int(output[1]) * 255, 256)
    cg = _round_div(int(output[2]) * 255, 256)
    return min(255, max(0, y)), min(255, max(-255, co)), min(255, max(-255, cg))


class LearnedPredictor:
    """Legacy deterministic integer-only 9-input / 32 / 3 predictor."""

    def __init__(self, w1, b1, w2, b2) -> None:
        self.w1 = np.asarray(w1, dtype=np.int16)
        self.b1 = np.asarray(b1, dtype=np.int32)
        self.w2 = np.asarray(w2, dtype=np.int16)
        self.b2 = np.asarray(b2, dtype=np.int32)
        if self.w1.shape != (9, 32) or self.b1.shape != (32,):
            raise ValueError("invalid first layer shape")
        if self.w2.shape != (32, 3) or self.b2.shape != (3,):
            raise ValueError("invalid output layer shape")

    @classmethod
    def from_json(cls, path: str | Path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, data: dict[str, Any]):
        if not isinstance(data, dict) or data.get("format") != MODEL_VERSION:
            raise ValueError("unsupported Ponyo model format")
        return cls(data["w1_q8_8"], data["b1_q8_8"], data["w2_q8_8"], data["b2_q8_8"])

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": MODEL_VERSION, "w1_q8_8": self.w1.tolist(),
            "b1_q8_8": self.b1.tolist(), "w2_q8_8": self.w2.tolist(),
            "b2_q8_8": self.b2.tolist(),
        }

    def predict_triplet(self, left, up, upper_left) -> tuple[int, int, int]:
        return _run_integer_mlp(
            _normalise_context(left, up, upper_left),
            self.w1, self.b1, self.w2, self.b2,
        )


class FourNeighborPredictor:
    """Image-adaptive fixed-point predictor; v2 supports vectorized causal seed rows."""

    def __init__(
        self, w1, b1, w2, b2, training_image_sha256: str = "",
        training_pixels: int = 0, model_format: str = FOUR_NEIGHBOR_MODEL_VERSION,
    ) -> None:
        self.w1 = np.asarray(w1, dtype=np.int16)
        self.b1 = np.asarray(b1, dtype=np.int32)
        self.w2 = np.asarray(w2, dtype=np.int16)
        self.b2 = np.asarray(b2, dtype=np.int32)
        self.training_image_sha256 = str(training_image_sha256)
        self.training_pixels = int(training_pixels)
        self.model_format = str(model_format)
        if self.model_format not in {
            LEGACY_FOUR_NEIGHBOR_MODEL_VERSION, FOUR_NEIGHBOR_MODEL_VERSION
        }:
            raise ValueError("unsupported Ponyo single-image model format")
        if self.w1.shape != (12, 32) or self.b1.shape != (32,):
            raise ValueError("invalid four-neighbour first layer shape")
        if self.w2.shape != (32, 3) or self.b2.shape != (3,):
            raise ValueError("invalid four-neighbour output layer shape")
        if self.training_pixels < 0:
            raise ValueError("training_pixels cannot be negative")

    @property
    def batchable(self) -> bool:
        return self.model_format == FOUR_NEIGHBOR_MODEL_VERSION

    @classmethod
    def from_json(cls, path: str | Path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, data: dict[str, Any]):
        if not isinstance(data, dict):
            raise ValueError("invalid Ponyo single-image model")
        model_format = data.get("format")
        return cls(
            data["w1_q8_8"], data["b1_q8_8"], data["w2_q8_8"], data["b2_q8_8"],
            training_image_sha256=data.get("training_image_sha256", ""),
            training_pixels=data.get("training_pixels", 0),
            model_format=model_format,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": self.model_format, "w1_q8_8": self.w1.tolist(),
            "b1_q8_8": self.b1.tolist(), "w2_q8_8": self.w2.tolist(),
            "b2_q8_8": self.b2.tolist(),
            "training_method": "single-image-all-pixels-checkerboard-four-neighbour",
            "training_image_sha256": self.training_image_sha256,
            "training_pixels": self.training_pixels,
        }

    def predict_four_batch(self, contexts: np.ndarray) -> np.ndarray:
        features = _normalise_four_contexts_batch(contexts)
        w1 = self.w1.astype(np.int64)
        b1 = self.b1.astype(np.int64)
        w2 = self.w2.astype(np.int64)
        b2 = self.b2.astype(np.int64)
        hidden = (features @ w1) >> 8
        hidden = np.clip(hidden + b1, 0, 8192)
        output = (hidden @ w2) >> 8
        output = np.clip(output + b2, -2048, 2048)
        values = np.empty((len(output), 3), dtype=np.int32)
        values[:, 0] = np.clip(
            128 + _round_div_array(output[:, 0] * 127, 256), 0, 255
        )
        values[:, 1] = np.clip(
            _round_div_array(output[:, 1] * 255, 256), -255, 255
        )
        values[:, 2] = np.clip(
            _round_div_array(output[:, 2] * 255, 256), -255, 255
        )
        return values

    def predict_four(self, contexts: np.ndarray) -> tuple[int, int, int]:
        result = self.predict_four_batch(np.asarray(contexts)[None, ...])[0]
        return tuple(int(value) for value in result)


def load_model(path: str | Path) -> LearnedPredictor | FourNeighborPredictor:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    model_format = data.get("format") if isinstance(data, dict) else None
    if model_format == MODEL_VERSION:
        return LearnedPredictor.from_dict(data)
    if model_format in {
        LEGACY_FOUR_NEIGHBOR_MODEL_VERSION, FOUR_NEIGHBOR_MODEL_VERSION
    }:
        return FourNeighborPredictor.from_dict(data)
    raise ValueError("unsupported Ponyo model format")


def load_default_model() -> LearnedPredictor | FourNeighborPredictor | None:
    path = Path.home() / ".ponyo" / "model.json"
    if not path.is_file():
        return None
    return load_model(path)
