"""Small fixed-point learned predictors used by Ponyo bitstreams.

The legacy 9-input predictor remains available for decoding version 1-3 files.
New image-adaptive training exports a 12-input four-neighbour predictor. Both
are quantized to Q8.8 and run with deterministic integer arithmetic.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

MODEL_VERSION = "ponyo-causal-mlp-q8.8-v2"
FOUR_NEIGHBOR_MODEL_VERSION = "ponyo-single-image-4n-mlp-q8.8-v1"


def _round_div(numerator: int, denominator: int) -> int:
    if numerator >= 0:
        return (numerator + denominator // 2) // denominator
    return -((-numerator + denominator // 2) // denominator)


def _normalise_context(left: np.ndarray, up: np.ndarray, upper_left: np.ndarray) -> np.ndarray:
    values = np.concatenate((left[:3], up[:3], upper_left[:3])).astype(np.int64)
    out = np.empty(9, dtype=np.int64)
    for index, value in enumerate(values):
        channel = index % 3
        if channel == 0:
            out[index] = _round_div((int(value) - 128) * 256, 127)
        else:
            out[index] = _round_div(int(value) * 256, 255)
    return out


def _normalise_four_contexts(contexts: np.ndarray) -> np.ndarray:
    values = np.asarray(contexts, dtype=np.int64)
    if values.shape != (4, 3):
        raise ValueError("four-neighbour context must have shape (4, 3)")
    flattened = values.reshape(12)
    out = np.empty(12, dtype=np.int64)
    for index, value in enumerate(flattened):
        channel = index % 3
        if channel == 0:
            out[index] = _round_div((int(value) - 128) * 256, 127)
        else:
            out[index] = _round_div(int(value) * 256, 255)
    return out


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
    return (
        min(255, max(0, y)),
        min(255, max(-255, co)),
        min(255, max(-255, cg)),
    )


class LearnedPredictor:
    """Legacy deterministic integer-only 9-input / 32 / 3 predictor."""

    def __init__(
        self,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
    ) -> None:
        self.w1 = np.asarray(w1, dtype=np.int16)
        self.b1 = np.asarray(b1, dtype=np.int32)
        self.w2 = np.asarray(w2, dtype=np.int16)
        self.b2 = np.asarray(b2, dtype=np.int32)
        if self.w1.shape != (9, 32) or self.b1.shape != (32,):
            raise ValueError("invalid first layer shape")
        if self.w2.shape != (32, 3) or self.b2.shape != (3,):
            raise ValueError("invalid output layer shape")

    @classmethod
    def from_json(cls, path: str | Path) -> LearnedPredictor:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LearnedPredictor:
        if not isinstance(data, dict) or data.get("format") != MODEL_VERSION:
            raise ValueError("unsupported Ponyo model format")
        return cls(data["w1_q8_8"], data["b1_q8_8"], data["w2_q8_8"], data["b2_q8_8"])

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": MODEL_VERSION,
            "w1_q8_8": self.w1.tolist(),
            "b1_q8_8": self.b1.tolist(),
            "w2_q8_8": self.w2.tolist(),
            "b2_q8_8": self.b2.tolist(),
        }

    def predict_triplet(
        self, left: np.ndarray, up: np.ndarray, upper_left: np.ndarray
    ) -> tuple[int, int, int]:
        return _run_integer_mlp(
            _normalise_context(left, up, upper_left),
            self.w1,
            self.b1,
            self.w2,
            self.b2,
        )


class FourNeighborPredictor:
    """Image-adaptive 12-input / 32 / 3 predictor using four available neighbours.

    The first checkerboard parity uses four causal same-parity context positions.
    The second parity uses the actual up, down, left and right reconstructed pixels.
    """

    def __init__(
        self,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        training_image_sha256: str = "",
        training_pixels: int = 0,
    ) -> None:
        self.w1 = np.asarray(w1, dtype=np.int16)
        self.b1 = np.asarray(b1, dtype=np.int32)
        self.w2 = np.asarray(w2, dtype=np.int16)
        self.b2 = np.asarray(b2, dtype=np.int32)
        self.training_image_sha256 = str(training_image_sha256)
        self.training_pixels = int(training_pixels)
        if self.w1.shape != (12, 32) or self.b1.shape != (32,):
            raise ValueError("invalid four-neighbour first layer shape")
        if self.w2.shape != (32, 3) or self.b2.shape != (3,):
            raise ValueError("invalid four-neighbour output layer shape")
        if self.training_pixels < 0:
            raise ValueError("training_pixels cannot be negative")

    @classmethod
    def from_json(cls, path: str | Path) -> FourNeighborPredictor:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FourNeighborPredictor:
        if not isinstance(data, dict) or data.get("format") != FOUR_NEIGHBOR_MODEL_VERSION:
            raise ValueError("unsupported Ponyo single-image model format")
        return cls(
            data["w1_q8_8"],
            data["b1_q8_8"],
            data["w2_q8_8"],
            data["b2_q8_8"],
            training_image_sha256=data.get("training_image_sha256", ""),
            training_pixels=data.get("training_pixels", 0),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": FOUR_NEIGHBOR_MODEL_VERSION,
            "w1_q8_8": self.w1.tolist(),
            "b1_q8_8": self.b1.tolist(),
            "w2_q8_8": self.w2.tolist(),
            "b2_q8_8": self.b2.tolist(),
            "training_method": "single-image-all-pixels-checkerboard-four-neighbour",
            "training_image_sha256": self.training_image_sha256,
            "training_pixels": self.training_pixels,
        }

    def predict_four(self, contexts: np.ndarray) -> tuple[int, int, int]:
        return _run_integer_mlp(
            _normalise_four_contexts(contexts),
            self.w1,
            self.b1,
            self.w2,
            self.b2,
        )


def load_model(path: str | Path) -> LearnedPredictor | FourNeighborPredictor:
    """Load either the legacy causal model or the image-adaptive four-neighbour model."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    model_format = data.get("format") if isinstance(data, dict) else None
    if model_format == MODEL_VERSION:
        return LearnedPredictor.from_dict(data)
    if model_format == FOUR_NEIGHBOR_MODEL_VERSION:
        return FourNeighborPredictor.from_dict(data)
    raise ValueError("unsupported Ponyo model format")


def load_default_model() -> LearnedPredictor | FourNeighborPredictor | None:
    """Load ~/.ponyo/model.json when a trained model has been installed."""
    path = Path.home() / ".ponyo" / "model.json"
    if not path.is_file():
        return None
    return load_model(path)
