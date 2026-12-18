"""Small fixed-point learned predictor used by the lossless bitstream.

The model is trained in PyTorch, quantized to Q8.8, and evaluated with integer
arithmetic only. Quantized weights are embedded in each Ponyo file, so decoding
does not depend on an external checkpoint or floating-point backend.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

MODEL_VERSION = "ponyo-causal-mlp-q8.8-v1"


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


class LearnedPredictor:
    """Deterministic, integer-only 9-input / 64 / 64 / 3 predictor."""

    def __init__(
        self,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        w3: np.ndarray,
        b3: np.ndarray,
    ) -> None:
        self.w1 = np.asarray(w1, dtype=np.int16)
        self.b1 = np.asarray(b1, dtype=np.int32)
        self.w2 = np.asarray(w2, dtype=np.int16)
        self.b2 = np.asarray(b2, dtype=np.int32)
        self.w3 = np.asarray(w3, dtype=np.int16)
        self.b3 = np.asarray(b3, dtype=np.int32)
        if self.w1.shape != (9, 64) or self.b1.shape != (64,):
            raise ValueError("invalid first layer shape")
        if self.w2.shape != (64, 64) or self.b2.shape != (64,):
            raise ValueError("invalid second layer shape")
        if self.w3.shape != (64, 3) or self.b3.shape != (3,):
            raise ValueError("invalid output layer shape")

    @classmethod
    def from_json(cls, path: str | Path) -> "LearnedPredictor":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LearnedPredictor":
        if not isinstance(data, dict) or data.get("format") != MODEL_VERSION:
            raise ValueError("unsupported Ponyo model format")
        return cls(
            data["w1_q8_8"], data["b1_q8_8"], data["w2_q8_8"],
            data["b2_q8_8"], data["w3_q8_8"], data["b3_q8_8"],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": MODEL_VERSION,
            "w1_q8_8": self.w1.tolist(),
            "b1_q8_8": self.b1.tolist(),
            "w2_q8_8": self.w2.tolist(),
            "b2_q8_8": self.b2.tolist(),
            "w3_q8_8": self.w3.tolist(),
            "b3_q8_8": self.b3.tolist(),
        }

    def predict_triplet(
        self, left: np.ndarray, up: np.ndarray, upper_left: np.ndarray
    ) -> tuple[int, int, int]:
        x = _normalise_context(left, up, upper_left)
        h1 = (x @ self.w1.astype(np.int64)) >> 8
        h1 = np.clip(h1 + self.b1, 0, 8192)
        h2 = (h1 @ self.w2.astype(np.int64)) >> 8
        h2 = np.clip(h2 + self.b2, 0, 8192)
        output = (h2 @ self.w3.astype(np.int64)) >> 8
        output = np.clip(output + self.b3, -2048, 2048)
        y = 128 + _round_div(int(output[0]) * 127, 256)
        co = _round_div(int(output[1]) * 255, 256)
        cg = _round_div(int(output[2]) * 255, 256)
        return (
            min(255, max(0, y)),
            min(255, max(-255, co)),
            min(255, max(-255, cg)),
        )


def load_default_model() -> LearnedPredictor | None:
    """Load ~/.ponyo/model.json when the user has trained and installed a model."""
    path = Path.home() / ".ponyo" / "model.json"
    if not path.is_file():
        return None
    return LearnedPredictor.from_json(path)
